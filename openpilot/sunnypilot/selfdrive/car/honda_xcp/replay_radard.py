#!/usr/bin/env python3
"""Open-loop replay of radard on recorded drives, for comparing the Honda Bosch radar settings and tuning constants.

Feeds the logged modelV2, carState, radarTracks, hondaRadarPointStatus and xcpRadar back through RadarD, one update
per logged modelV2 in log order, built by radard.honda_radard() exactly as on the car. Each configuration is one set
of the settings:

  stock             no lead policy, no XCP (plain radard on the object bank tracks)
  refiner           stock + HondaXcpRadarRefine (track_refiner.py)
  policy            HondaBoschLeadPolicy
  policy_xcp        + HondaXcpRadar and HondaXcpRadarRefine
  policy_xcp_rules  + HondaXcpLeadRules

Open loop: it shows which lead radard would have published from what was recorded, not how the car would then have
driven. A drive must have been recorded with HondaBoschRadarTracks on, and with HondaXcpRadar on for the XCP
configurations to differ from the others.

usage:
  replay_radard.py ROUTE_DIR_OR_SEGMENT_DIRS... [--config NAME ...] [--set MODULE.CONSTANT=VALUE ...]
                   [--rows OUT.json] [--events]

  ROUTE_DIR_OR_SEGMENT_DIRS: segment directories holding rlog.zst (or rlog), or a directory of them. Segments of one
    route are replayed in order; state is reset between routes and across a missing segment.
  --set: override a module constant before replaying, e.g. --set lead_policy.KEEP_Y_MAX=1.0
    Modules: lead_policy, xcp_lead_rules, radar_camera_witness, radar_camera_slow_bound, track_refiner.
  --rows: also write every replayed frame (all configurations) as JSON, for plotting.
  --events: list the moments where the configurations disagree most about the lead.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter

import numpy as np

from openpilot.cereal import log
from openpilot.sunnypilot.selfdrive.car.honda_xcp import (gate, lead_policy, radar_camera_slow_bound, radar_camera_witness,
                                                          track_refiner, xcp_lead_rules)
import itertools

RADAR_TO_CAMERA = 1.52
MODULES = {m.__name__.rsplit('.', 1)[-1]: m for m in (lead_policy, xcp_lead_rules, radar_camera_witness, radar_camera_slow_bound,
                                                       track_refiner)}
CONFIGS: dict[str, tuple[str, ...]] = {
  'stock': (),
  'refiner': (gate.KEY, gate.REFINE_KEY),
  'policy': (gate.LEAD_POLICY_KEY,),
  'policy_xcp': (gate.LEAD_POLICY_KEY, gate.KEY, gate.REFINE_KEY),
  'policy_xcp_rules': (gate.LEAD_POLICY_KEY, gate.KEY, gate.REFINE_KEY, gate.XCP_LEAD_RULES_KEY),
  'policy_xcp_anchor': (gate.LEAD_POLICY_KEY, gate.KEY, gate.REFINE_KEY, gate.XCP_LEAD_RULES_KEY, gate.ANCHOR_ONLY_KEY),
}
INPUTS = ('modelV2', 'carState', 'radarTracks', 'hondaRadarPointStatus', 'xcpRadar')


class ReplayParams:
  def __init__(self, on):
    self.on = set(on)

  def get_bool(self, key):
    return key in self.on


class _Zero(dict):
  def __missing__(self, key):
    return 0


class ReplaySM:
  """The part of SubMaster radard, the lead policy and the track refiner read, fed from a log."""
  def __init__(self):
    self.msgs: dict = {}
    self.logMonoTime = _Zero()
    self.recv_frame = _Zero()
    self.recv_time = _Zero()
    self.seen = _Zero()
    self.frame = 0
    self.now = 0.0
    self._empty: dict = {}

  def __getitem__(self, service):
    if service in self.msgs:
      return self.msgs[service]
    if service not in self._empty:
      event = log.Event.new_message()
      event.init(service)
      self._empty[service] = getattr(event.as_reader(), service)
    return self._empty[service]

  def all_checks(self, services=None):
    return True

  def set(self, service, event):
    self.frame += 1
    self.msgs[service] = getattr(event, service)
    self.logMonoTime[service] = event.logMonoTime
    self.recv_frame[service] = self.frame
    self.recv_time[service] = event.logMonoTime * 1e-9
    self.seen[service] = True
    self.now = event.logMonoTime * 1e-9


def read_events(path: str):
  with open(path, 'rb') as f:
    data = f.read()
  if path.endswith('.zst'):
    try:
      import zstandard
      data = zstandard.ZstdDecompressor().stream_reader(data).read()
    except ImportError:
      data = subprocess.run(['zstd', '-dc', path], check=True, capture_output=True).stdout
  return log.Event.read_multiple_bytes(data)


def find_routes(paths: list[str]) -> dict[str, list[tuple[int, str]]]:
  """{route name: [(segment number, rlog path)] in order} from segment directories or directories of them."""
  routes: dict[str, list[tuple[int, str]]] = {}
  candidates = []
  for p in paths:
    p = p.rstrip('/')
    if os.path.isfile(p):
      candidates.append(os.path.dirname(p))
    elif any(os.path.exists(os.path.join(p, n)) for n in ('rlog.zst', 'rlog')):
      candidates.append(p)
    elif os.path.isdir(p):
      candidates.extend(os.path.join(p, d) for d in sorted(os.listdir(p)))
  for d in candidates:
    m = re.match(r'(.+)--(\d+)$', os.path.basename(d))
    rlog = next((os.path.join(d, n) for n in ('rlog.zst', 'rlog') if os.path.exists(os.path.join(d, n))), None)
    if m and rlog:
      routes.setdefault(m.group(1), []).append((int(m.group(2)), rlog))
  return {name: sorted(segs) for name, segs in sorted(routes.items())}


def lead_row(lead) -> dict:
  return {'present': bool(lead.present), 'radar': bool(lead.radar), 'tid': int(lead.radarTrackId), 'd': float(lead.dRel),
          'y': float(lead.yRel), 'v': float(lead.vRel), 'vLead': float(lead.vLead), 'a': float(lead.aLeadK), 'tau': float(lead.aLeadTau)}


def replay_route(segments: list[tuple[int, str]], config: str) -> list[dict]:
  """Replay one route under one configuration. Returns one row per radard update."""
  from openpilot.selfdrive.controls import radard

  rows: list[dict] = []
  sm = ReplaySM()
  rd = None
  CP = CP_SP = None
  pending: dict[int, dict] = {}
  v_ego = 0.0
  long_active = False
  last_seg = None

  def replay_now() -> float:
    return sm.now  # the current ReplaySM: it is replaced across a missing segment

  for seg, path in segments:
    if last_seg is not None and seg != last_seg + 1:
      rd = None  # a missing segment: radard state does not carry across
      sm = ReplaySM()
    last_seg = seg
    for event in read_events(path):
      which = event.which()
      if which == 'carParams' and CP is None:
        CP = event.carParams
      elif which == 'carParamsSP' and CP_SP is None:
        CP_SP = event.carParamsSP
      elif which == 'carControl':
        long_active = bool(event.carControl.longActive)
      elif which == 'radarState':
        row = pending.pop(int(event.radarState.mdMonoTime), None)
        if row is not None:
          row['logged'] = lead_row(event.radarState.leadOne)
      if which not in INPUTS:
        continue
      if which == 'carState':
        v_ego = float(event.carState.vEgo)
      sm.set(which, event)
      if which != 'modelV2' or CP is None or CP_SP is None or 'carState' not in sm.msgs or 'radarTracks' not in sm.msgs:
        continue
      if rd is None:
        rd = radard.honda_radard(ReplayParams(CONFIGS[config]), CP, CP_SP)
        if rd.xcp_refiner is not None:
          rd.xcp_refiner._monotonic = replay_now
      rr = sm['radarTracks']
      if rd.xcp_refiner is not None:
        rr = rd.xcp_refiner.update(sm, rr)
      rd.update(sm, rr)
      leads = event.modelV2.leadsV3
      vision = None
      if len(leads):
        model_v_ego = float(event.modelV2.velocity.x[0]) if len(event.modelV2.velocity.x) else v_ego
        vision = {'d': float(leads[0].x[0]) - RADAR_TO_CAMERA, 'vLead': float(leads[0].v[0]), 'prob': float(leads[0].prob),
                  'vRel': float(leads[0].v[0]) - model_v_ego}
      row = {'t': event.logMonoTime * 1e-9, 'seg': seg, 'vEgo': v_ego, 'longActive': long_active, 'vision': vision,
             'lead': lead_row(rd.radar_state.leadOne), 'logged': None}
      rows.append(row)
      pending[int(event.logMonoTime)] = row
      if len(pending) > 200:
        for key in sorted(pending)[:100]:
          del pending[key]
  return rows


def _pct(values, qs):
  return [round(float(x), 2) for x in np.percentile(np.asarray(values, float), qs)] if len(values) else None


def source(lead: dict) -> str:
  return 'none' if not lead['present'] else ('radar' if lead['radar'] else 'vision')


def metrics(rows: list[dict]) -> dict:
  """Summary numbers for one configuration. Lower switching and aLeadK noise are better; the vision comparison is a sanity bound."""
  if not rows:
    return {}
  leads = [r['lead'] for r in rows]
  minutes = max(sum(b['t'] - a['t'] for a, b in itertools.pairwise(rows) if 0 < b['t'] - a['t'] < 1.0) / 60.0, 1e-9)
  moving = [r for r in rows if r['vEgo'] > 5.0]
  present = [r for r in rows if r['lead']['present']]
  radar = [r for r in present if r['lead']['radar']]
  switches: Counter = Counter()
  for a, b in itertools.pairwise(leads):
    sa, sb = source(a), source(b)
    if sa != sb:
      switches[f'{sa}>{sb}'] += 1
    elif sa == 'radar' and a['tid'] != b['tid']:
      switches['track_change'] += 1
  same = [(a, b) for a, b in itertools.pairwise(leads) if source(a) == source(b) == 'radar' and a['tid'] == b['tid']]
  with_vision = [r for r in radar if r['vision'] and r['vision']['prob'] > 0.5]
  a_radar = np.asarray([r['lead']['a'] for r in radar], float)
  out = {
    'frames': len(rows),
    'minutes': round(minutes, 1),
    'lead_present': round(len(present) / len(rows), 3),
    'radar_of_present': round(len(radar) / max(len(present), 1), 3),
    'radar_of_present_moving': round(sum(1 for r in moving if r['lead']['present'] and r['lead']['radar']) /
                                     max(sum(1 for r in moving if r['lead']['present']), 1), 3),
    'switches_per_min': {k: round(v / minutes, 2) for k, v in sorted(switches.items())},
    'source_switches_per_min': round(sum(v for k, v in switches.items() if k != 'track_change') / minutes, 2),
    'aLeadK_radar_p1_p5_p50_p95_p99': _pct(a_radar, [1, 5, 50, 95, 99]),
    'aLeadK_radar_frac_below_-2': round(float(np.mean(a_radar < -2.0)), 4) if len(a_radar) else None,
    'aLeadK_radar_abs_step_p99': _pct([abs(b['a'] - a['a']) for a, b in same], [99]),
    'vRel_abs_step_p99_p999': _pct([abs(b['v'] - a['v']) for a, b in same], [99, 99.9]),
    'dRel_abs_step_p99_p999': _pct([abs(b['d'] - a['d']) for a, b in same], [99, 99.9]),
    'radar_minus_vision_d_p5_p50_p95': _pct([r['lead']['d'] - r['vision']['d'] for r in with_vision], [5, 50, 95]),
    'radar_minus_vision_vLead_p5_p50_p95': _pct([r['lead']['vLead'] - r['vision']['vLead'] for r in with_vision], [5, 50, 95]),
  }
  logged = [r for r in rows if r['logged'] is not None]
  if logged:
    same_source = [r for r in logged if source(r['lead']) == source(r['logged'])]
    both_radar = [r for r in same_source if r['lead']['radar'] and r['lead']['present']]
    out['vs_logged'] = {
      'frames': len(logged),
      'same_source': round(len(same_source) / len(logged), 4),
      'same_track_when_radar': round(sum(1 for r in both_radar if r['lead']['tid'] == r['logged']['tid']) / max(len(both_radar), 1), 4),
      'abs_dRel_diff_p50_p99': _pct([abs(r['lead']['d'] - r['logged']['d']) for r in both_radar], [50, 99]),
      'abs_vRel_diff_p50_p99': _pct([abs(r['lead']['v'] - r['logged']['v']) for r in both_radar], [50, 99]),
      'abs_aLeadK_diff_p50_p99': _pct([abs(r['lead']['a'] - r['logged']['a']) for r in both_radar], [50, 99]),
    }
  return out


def disagreements(results: dict[str, list[dict]], limit: int = 15) -> list[dict]:
  """Stretches where the configurations publish different leads, longest first."""
  names = list(results)
  n = min(len(results[name]) for name in names)
  spans: list[dict] = []
  cur = None
  for i in range(n):
    leads = {name: results[name][i]['lead'] for name in names}
    keys = {name: (source(ld), ld['tid'] if ld['radar'] and ld['present'] else -1) for name, ld in leads.items()}
    speeds = [ld['v'] for ld in leads.values() if ld['present']]
    differ = len(set(keys.values())) > 1 or (len(speeds) > 1 and max(speeds) - min(speeds) > 2.0)
    row = results[names[0]][i]
    if differ:
      if cur is None or row['t'] - cur['end'] > 1.0:
        cur = {'start': row['t'], 'end': row['t'], 'seg': row['seg'], 'vEgo': round(row['vEgo'], 1), 'first': {
          name: (f"{keys[name][0]}{'' if keys[name][1] < 0 else '#' + str(keys[name][1])} " +
                 f"d={leads[name]['d']:.1f} v={leads[name]['v']:.1f} a={leads[name]['a']:.2f}")
          if leads[name]['present'] else 'none' for name in names}}
        spans.append(cur)
      cur['end'] = row['t']
  t0 = results[names[0]][0]['t'] if n else 0.0
  for s in spans:
    s['duration_s'] = round(s['end'] - s['start'], 2)
    s['at_s'] = round(s['start'] - t0, 1)
  spans.sort(key=lambda s: -s['duration_s'])
  return [{k: s[k] for k in ('at_s', 'seg', 'duration_s', 'vEgo', 'first')} for s in spans[:limit]]


def apply_overrides(overrides: list[str]) -> list[tuple[str, object, object]]:
  applied = []
  for item in overrides:
    name, _, raw = item.partition('=')
    module_name, _, constant = name.partition('.')
    module = MODULES.get(module_name)
    if module is None or not constant or not hasattr(module, constant):
      raise SystemExit(f"--set {item}: unknown constant (modules: {', '.join(MODULES)})")
    try:
      value = ast.literal_eval(raw)
    except (ValueError, SyntaxError) as e:
      raise SystemExit(f"--set {item}: value must be a Python literal") from e
    old = getattr(module, constant)
    if type(old) is not type(value) and not (isinstance(old, (int, float)) and isinstance(value, (int, float)) and not isinstance(old, bool)):
      raise SystemExit(f"--set {item}: {constant} is {type(old).__name__} ({old!r}), got {type(value).__name__}")
    setattr(module, constant, value)
    applied.append((name, old, value))
  return applied


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('paths', nargs='+')
  ap.add_argument('--config', action='append', choices=list(CONFIGS))
  ap.add_argument('--set', action='append', default=[], dest='overrides', metavar='MODULE.CONSTANT=VALUE')
  ap.add_argument('--rows')
  ap.add_argument('--events', action='store_true')
  args = ap.parse_args(argv)

  routes = find_routes(args.paths)
  if not routes:
    print('no segments with an rlog found', file=sys.stderr)
    return 1
  for name, old, value in apply_overrides(args.overrides):
    print(f'override {name}: {old!r} -> {value!r}')
  configs = args.config or list(CONFIGS)
  all_rows: dict[str, dict[str, list[dict]]] = {}
  for route, segments in routes.items():
    results = {config: replay_route(segments, config) for config in configs}
    all_rows[route] = results
    if not any(results.values()):
      print(f'\n== {route}: nothing to replay (no CarParamsSP, modelV2 or radarTracks) ==')
      continue
    print(f'\n== {route}: {len(segments)} segments ==')
    for config in configs:
      print(f'-- {config}')
      for key, value in metrics(results[config]).items():
        print(f'   {key}: {json.dumps(value)}')
    if args.events and len(configs) > 1:
      print('-- longest disagreements between configurations (at_s is seconds from the first replayed frame)')
      for span in disagreements(results):
        print('   ' + json.dumps(span))
  if args.rows:
    with open(args.rows, 'w') as f:
      json.dump(all_rows, f, allow_nan=False, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else o)
    print(f'\nrows written to {args.rows}')
  return 0


if __name__ == '__main__':
  sys.exit(main())

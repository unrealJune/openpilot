"""Offline radard replay (replay_radard.py) on a small synthetic drive."""
import pytest

from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.cereal import messaging
from openpilot.sunnypilot.selfdrive.car.honda_xcp import lead_policy, replay_radard
from openpilot.sunnypilot.selfdrive.car.honda_xcp.tests.bl_compat import honda_cp

DT_NS = 50_000_000


def _event(service, stamp):
  event = messaging.new_message(service, valid=True)
  event.logMonoTime = stamp
  return event


def _write_segment(directory, ticks, start_tick=0, d_rel=30.0, with_params=True, logged=True):
  """One segment: a steady in-lane radar track 30 m ahead that the camera also sees, ego at 15 m/s."""
  events = []
  if with_params:
    cp = _event('carParams', 1)
    cp.carParams = honda_cp()
    events.append(cp)
    cp_sp = _event('carParamsSP', 2)
    cp_sp.carParamsSP.flags = int(HondaFlagsSP.BOSCH_RADAR_TRACKS)
    events.append(cp_sp)
  for tick in range(start_tick, start_tick + ticks):
    stamp = 1_000_000_000 + tick * DT_NS
    car_state = _event('carState', stamp - 3)
    car_state.carState.vEgo = 15.0
    tracks = _event('radarTracks', stamp - 2)
    point = tracks.radarTracks.init('points', 1)[0]
    point.trackId, point.dRel, point.yRel, point.vRel = 7, d_rel, 0.0, 0.0
    point.deprecated.measured = True
    model = _event('modelV2', stamp)
    model.modelV2.velocity.x = [15.0]
    for lead in model.modelV2.init('leadsV3', 2):
      lead.x, lead.y, lead.v, lead.a = [d_rel + replay_radard.RADAR_TO_CAMERA], [0.0], [15.0], [0.0]
      lead.xStd = lead.yStd = lead.vStd = [1.0]
      lead.prob = 0.99
    events += [car_state, tracks, model]
    if logged:
      state = _event('radarState', stamp + 1)
      state.radarState.mdMonoTime = stamp
      state.radarState.leadOne = {'present': True, 'radar': True, 'radarTrackId': 7, 'dRel': d_rel}
      events.append(state)
  directory.mkdir(parents=True)
  (directory / 'rlog').write_bytes(b''.join(e.to_bytes() for e in events))


def test_find_routes_orders_segments_numerically_and_groups_by_route(tmp_path):
  for name in ('a--10', 'a--2', 'a--0', 'b--0'):
    (tmp_path / name).mkdir()
    (tmp_path / name / 'rlog').write_bytes(b'')
  (tmp_path / 'boot').mkdir()
  routes = replay_radard.find_routes([str(tmp_path)])
  assert list(routes) == ['a', 'b']
  assert [seg for seg, _ in routes['a']] == [0, 2, 10]
  assert replay_radard.find_routes([str(tmp_path / 'a--2')])['a'][0][0] == 2


@pytest.mark.parametrize('config', list(replay_radard.CONFIGS))
def test_every_configuration_replays_and_finds_the_radar_lead(tmp_path, config, monkeypatch):
  monkeypatch.setattr(lead_policy, 'XCP_LEAD_POLICY', False)
  monkeypatch.setattr(lead_policy, 'XCP_ANCHOR_ONLY', False)  # honda_radard arms both; restored after the test
  _write_segment(tmp_path / 'r--0', 40)
  rows = replay_radard.replay_route(replay_radard.find_routes([str(tmp_path)])['r'], config)
  assert len(rows) == 40
  last = rows[-1]
  if config == 'policy_xcp_anchor':
    # the segment has no XCP targets: anchor only never publishes the unpaired bank track, the lead is the camera's
    assert last['lead']['present'] and not last['lead']['radar']
    return
  assert last['lead']['present'] and last['lead']['radar'] and last['lead']['tid'] == 7
  assert last['lead']['d'] == pytest.approx(30.0, abs=0.5)
  assert last['logged'] == {**last['logged'], 'present': True, 'radar': True, 'tid': 7}
  m = replay_radard.metrics(rows)
  assert m['frames'] == 40 and m['vs_logged']['frames'] == 40
  assert m['vs_logged']['same_track_when_radar'] == 1.0


def test_state_carries_across_consecutive_segments_and_resets_across_a_gap(tmp_path, monkeypatch):
  from openpilot.selfdrive.controls import radard
  monkeypatch.setattr(lead_policy, 'XCP_LEAD_POLICY', False)
  built = []
  real = radard.honda_radard
  monkeypatch.setattr(radard, 'honda_radard', lambda *a: built.append(real(*a)) or built[-1])
  _write_segment(tmp_path / 'r--0', 20)
  _write_segment(tmp_path / 'r--1', 20, start_tick=20, with_params=False)
  _write_segment(tmp_path / 'r--3', 20, start_tick=60, with_params=False)
  rows = replay_radard.replay_route(replay_radard.find_routes([str(tmp_path)])['r'], 'policy')
  assert [r['seg'] for r in rows] == [0] * 20 + [1] * 20 + [3] * 20
  assert len(built) == 2                          # one radard for segments 0-1, a new one after the missing segment
  assert built[0].tracks[7].cnt == 40 and built[1].tracks[7].cnt == 20


def test_overrides_are_checked_and_applied(monkeypatch):
  monkeypatch.setattr(lead_policy, 'KEEP_Y_MAX', lead_policy.KEEP_Y_MAX)
  assert replay_radard.apply_overrides(['lead_policy.KEEP_Y_MAX=1.0']) == [('lead_policy.KEEP_Y_MAX', 1.2, 1.0)]
  assert lead_policy.KEEP_Y_MAX == 1.0
  for bad in ('lead_policy.NOT_A_CONSTANT=1', 'nomodule.X=1', 'lead_policy.KEEP_Y_MAX=abc', 'lead_policy.KEEP_Y_MAX="1"',
              'lead_policy.XCP_RANGE_AUTHORITY=1'):
    with pytest.raises(SystemExit):
      replay_radard.apply_overrides([bad])


def test_disagreements_reports_the_stretch_where_configurations_differ():
  def row(t, radar):
    return {'t': t, 'seg': 0, 'vEgo': 10.0, 'lead': {'present': True, 'radar': radar, 'tid': 3 if radar else -1, 'd': 20.0, 'y': 0.0,
                                                     'v': 0.0, 'vLead': 10.0, 'a': 0.0, 'tau': 1.5}}
  a = [row(i * 0.05, True) for i in range(100)]
  b = [row(i * 0.05, not (40 <= i < 60)) for i in range(100)]
  spans = replay_radard.disagreements({'a': a, 'b': b})
  assert len(spans) == 1 and spans[0]['at_s'] == pytest.approx(2.0) and spans[0]['duration_s'] == pytest.approx(0.95)

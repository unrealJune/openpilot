"""The Bosch-A tuning hooked into this fork's planner: off means untouched, on runs every part at its place."""
from unittest.mock import patch

import numpy as np
import pytest

from openpilot.cereal import custom, log, messaging
from opendbc.car.structs import car
from opendbc.car.honda.values import CAR, HondaFlags
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib import longitudinal_planner
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import long_mpc
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate as radar_gate
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a import gate, human_acceleration, planner_hook
from openpilot.sunnypilot.selfdrive.controls.lib.honda_bosch_a.model_leads import LEAD_T_IDXS_MODEL

SERVICES = ('carControl', 'carState', 'controlsState', 'vehicleParameters', 'radarState', 'modelV2', 'selfdriveState',
            'liveMapDataSP', 'carStateSP', 'selfdriveStateSP', 'gpsLocation', 'gpsLocationExternal', 'radarTracks')
KEYS = (gate.LONG_TUNING_KEY, radar_gate.TRACKS_KEY, radar_gate.LEAD_POLICY_KEY)


def honda_cp(fingerprint=CAR.ACURA_TLX_2G, long=True):
  CP = car.CarParams.new_message()
  CP.brand, CP.carFingerprint, CP.openpilotLongitudinalControl, CP.radarUnavailable = 'honda', str(fingerprint), long, True
  CP.flags = int(HondaFlags.BOSCH)
  CP.longitudinalActuatorDelay, CP.steerRatio, CP.wheelbase = 0.5, 15.0, 2.87
  return CP.as_reader()


def cp_sp(tracks=True):
  CP_SP = custom.CarParamsSP.new_message()
  CP_SP.flags = int(HondaFlagsSP.BOSCH_RADAR_TRACKS) if tracks else 0
  return CP_SP.as_reader()


class RecordingSolver:
  """Deterministic stand-in for the acados solver: x follows the stage parameters, so anything the planner hands the MPC
  shows up in the planner's output and in `p`."""
  def __init__(self, *_):
    self.p, self.x0 = {}, np.zeros(3)

  def reset(self): pass
  def cost_set(self, *_): pass
  def solve(self): return 0
  def get_stats(self, _): return [0.001]

  def set(self, stage, key, value):
    if key == 'p':
      self.p[stage] = np.copy(value)

  def constraints_set(self, stage, key, value):
    self.x0 = np.copy(value)

  def get(self, stage, key):
    if key == 'u':
      return np.array([0.0])
    p = self.p.get(stage, np.zeros(8))
    a = 0.5 * float(p[1]) - 0.02 * max(0.0, 60.0 - float(p[2]))
    return np.array([self.x0[0] + stage, self.x0[1] + 0.1 * stage * a, a])


class FakeSM(dict):
  def __init__(self, msgs):
    super().__init__({name: getattr(msg, name) for name, msg in msgs.items()})
    self.updated = dict.fromkeys(msgs, True)
    self.valid = dict.fromkeys(msgs, True)
    self.alive = dict.fromkeys(msgs, True)
    self.freq_ok = dict.fromkeys(msgs, True)
    self.logMonoTime = dict.fromkeys(msgs, 1)
    self.recv_time = dict.fromkeys(msgs, 0.0)
    self.frame = 0

  def all_checks(self, services=None):
    return True


def submaster(frame, *, d0=32.0, v_ego=22.0, v_cruise=100.0, personality=log.LongitudinalPersonality.standard):
  msgs = {name: messaging.new_message(name) for name in SERVICES}
  cs = msgs['carState'].carState
  cs.vEgo, cs.aEgo, cs.vCruise, cs.canValid = v_ego - 0.05 * frame, -0.2, v_cruise, True
  # frame 0 is the engage frame: 'off' resets the planner state to vEgo, as on the car
  msgs['controlsState'].controlsState.longControlState = 'off' if frame == 0 else 'pid'
  ss = msgs['selfdriveState'].selfdriveState
  ss.enabled, ss.personality = True, personality
  rs = msgs['radarState'].radarState
  d_rels = (d0 - 0.3 * frame, 60.0)
  for track, (lead, d_rel) in enumerate(zip((rs.leadOne, rs.leadTwo), d_rels, strict=True)):
    lead.present, lead.dRel, lead.vLead, lead.vLeadK, lead.aLeadK, lead.aLeadTau, lead.modelProb, lead.radar = \
      True, d_rel, 18.0, 18.0, -0.8, 1.5, 0.9, True
    lead.vRel, lead.radarTrackId = 18.0 - cs.vEgo, track + 1
  model = msgs['modelV2'].modelV2
  model.velocity.x = [22.0] * 33
  model.init('leadsV3', 3)
  for i, model_lead in enumerate(model.leadsV3):
    # matches leadOne/leadTwo, but brakes harder than the radar aLeadK extrapolation
    d_rel = d_rels[min(i, 1)]
    model_lead.prob = 0.9
    model_lead.t = LEAD_T_IDXS_MODEL.tolist()
    model_lead.x = [d_rel + RADAR_TO_CAMERA + 18.0 * t - 0.75 * t * t for t in model_lead.t]
    model_lead.y = [0.0] * len(model_lead.t)
    model_lead.v = [max(0.0, 18.0 - 1.5 * t) for t in model_lead.t]
    model_lead.a = [-1.5] * len(model_lead.t)
  return FakeSM(msgs)


def planner(CP=None, CP_SP=None, **settings):
  params = Params()
  for key in KEYS:
    params.put_bool(key, bool(settings.get(key, False)))
  with patch.object(long_mpc, 'AcadosOcpSolverCython', RecordingSolver):
    return longitudinal_planner.LongitudinalPlanner(CP or honda_cp(), CP_SP or cp_sp())


def run(p, frames=8, **kwargs):
  out = []
  for frame in range(frames):
    p.update(submaster(frame, **kwargs))
    out.append((float(p.output_a_target), bool(p.output_should_stop), p.a_desired_trajectory.tolist(),
                [p.mpc.solver.p[i].tolist() for i in sorted(p.mpc.solver.p)]))
  return out


ALL_ON = dict.fromkeys(KEYS, True)


@pytest.fixture(autouse=True)
def clear_settings():
  yield
  for key in KEYS:
    Params().put_bool(key, False)


def test_off_by_default_leaves_the_planner_and_its_mpc_untouched():
  p = planner()
  assert p.bosch_a.active is False
  assert 'process_lead' not in vars(p.mpc) and 'run' not in vars(p.mpc)
  # every hook in the planner is behind `active`: the tuning objects do not even exist
  assert not hasattr(p.bosch_a, 'long') and not hasattr(p.bosch_a, 'release')
  run(p)


@pytest.mark.parametrize("CP", [honda_cp(CAR.HONDA_CIVIC_2022), honda_cp(long=False)])
def test_the_setting_does_nothing_on_an_unsupported_car(CP):
  on, off = planner(CP, **ALL_ON), planner(CP)
  assert on.bosch_a.active is False
  assert run(on) == run(off)


def test_the_setting_alone_runs_the_parts_that_do_not_need_the_radar():
  p = planner(**{gate.LONG_TUNING_KEY: True})
  assert p.bosch_a.active and p.bosch_a.human_driving
  assert p.bosch_a.long.stock_feel is False and p.bosch_a.stop_gap.enabled is False
  assert p.bosch_a.release.enabled is True and p.bosch_a.release.coast_enabled is False
  assert 'process_lead' in vars(p.mpc) and 'run' in vars(p.mpc)
  run(p)


@pytest.mark.parametrize("missing", [radar_gate.TRACKS_KEY, radar_gate.LEAD_POLICY_KEY])
def test_the_radar_parts_need_the_tracks_and_the_lead_policy(missing):
  p = planner(None, cp_sp(tracks=missing != radar_gate.TRACKS_KEY), **{**ALL_ON, missing: False})
  assert p.bosch_a.active and p.bosch_a.long.stock_feel is False and p.bosch_a.stop_gap.enabled is False


def test_all_on_builds_every_part_and_changes_the_plan():
  on, off = planner(**ALL_ON), planner()
  assert on.bosch_a.long.stock_feel and on.bosch_a.long.coast_enabled and on.bosch_a.release.coast_enabled
  assert on.bosch_a.stop_gap.enabled
  assert on.bosch_a.long.drop_bound is not None
  assert run(on) != run(off)


def test_human_acceleration_caps_the_solver_and_the_final_target():
  # set speed 10 m/s at 9.5 m/s, no lead in the way: the cap is far under the planner's own maximum
  kwargs = {'d0': 200.0, 'v_ego': 9.5, 'v_cruise': 36.0}
  on, off = planner(**ALL_ON), planner()
  run(off, **kwargs)
  assert off.mpc.solver.p[0][1] == long_mpc.ACCEL_MAX
  run(on, **kwargs)
  cap = human_acceleration.cap(longitudinal_planner.get_max_accel(on.v_desired_filter.x), 10.0, 9.5)
  assert 0.0 <= on.mpc.solver.p[0][1] < 0.5
  assert on.bosch_a.accel_cap == pytest.approx(on.mpc.solver.p[0][1])
  assert on.output_a_target <= on.bosch_a.accel_cap + 1e-6
  assert cap < 0.5

  aggressive = planner(**ALL_ON)  # aggressive keeps the planner's own maximum
  run(aggressive, personality=log.LongitudinalPersonality.aggressive, **kwargs)
  assert aggressive.mpc.solver.p[0][1] == long_mpc.ACCEL_MAX


def test_no_qualified_model_frame_means_the_raw_lead_extrapolation():
  # here the model frame never qualifies as fresh (a plain test bus), so both leads take the raw aLeadK extrapolation
  seen = []
  base = long_mpc.LongitudinalMpc.process_lead

  def record(self, model_lead, radar_lead):
    seen.append(model_lead)
    return base(self, model_lead, radar_lead)

  with patch.object(long_mpc.LongitudinalMpc, 'process_lead', record):
    run(planner(**ALL_ON), frames=3)
  assert len(seen) == 6 and all(model_lead is None for model_lead in seen)


def test_a_qualified_model_frame_gives_the_mpc_the_human_following_path(monkeypatch):
  monkeypatch.setattr(planner_hook, 'qualified_model_leads', lambda sm, now_ns, history: sm['modelV2'])
  following, raw = planner(**ALL_ON), planner(**ALL_ON)
  monkeypatch.setattr(raw.bosch_a, 'human_driving', True)
  out_following = run(following)
  assert following.bosch_a._paths[0] is not None and following.bosch_a._paths[0].shape == (long_mpc.N + 1, 2)
  monkeypatch.setattr(planner_hook, 'qualified_model_leads', lambda sm, now_ns, history: None)
  assert out_following != run(raw)  # the model's harder-braking lead reaches the solver's obstacle


def test_the_lead_law_shapes_only_the_lead_candidate(monkeypatch):
  p = planner(**ALL_ON)
  calls = []
  real_lead, real_finish = p.bosch_a.long.lead, p.bosch_a.long.step
  monkeypatch.setattr(p.bosch_a.long, 'lead', lambda **kw: calls.append(('lead', kw)) or real_lead(**kw))
  monkeypatch.setattr(p.bosch_a.long, 'step', lambda **kw: calls.append(('step', kw)) or real_finish(**kw))
  run(p, frames=2)
  assert [name for name, _ in calls] == ['lead', 'step', 'lead', 'step']
  lead_kw, step_kw = calls[2][1], calls[3][1]
  assert lead_kw['lead_one'].radarTrackId == 1 and lead_kw['driver_override'] is False and lead_kw['reset_state'] is False
  assert step_kw['follow_s'] == pytest.approx(long_mpc.get_T_FOLLOW(log.LongitudinalPersonality.standard))
  assert step_kw['prev'] == pytest.approx(calls[1][1]['target'], abs=5.0)  # last cycle's published target, a float
  assert calls[0][1]['reset_state'] is True  # the engage frame


def test_the_shorter_plan_read_ahead():
  assert planner(**ALL_ON).bosch_a.action_t(0.5) == pytest.approx(0.30)
  assert planner(**ALL_ON).bosch_a.action_t(0.1) == pytest.approx(0.1 + 0.05)


def test_plannerd_subscribes_to_the_raw_tracks_only_as_optional():
  assert planner_hook.OPTIONAL_SERVICES == ('radarTracks',)
  src = open(longitudinal_planner.__file__.replace('lib/longitudinal_planner.py', 'plannerd.py')).read()
  assert 'ignore_services += list(BOSCH_A_OPTIONAL_SERVICES)' in src


@pytest.mark.parametrize('settings', [{}, {gate.LONG_TUNING_KEY: True}, ALL_ON])
def test_should_stop_clears_once_the_car_is_moving(settings):
  """Drive 00000006--aae40485f8 (tuning on): shouldStop was set on every frame of a 12 min drive, so longcontrol never
  left 'stopping'. The planner fed its own debounced output_should_stop back in, which restarted the debounce."""
  p = planner(**settings)
  for frame in range(4):  # stopped: the frame-0 engage reset, then should-stop frames
    p.update(submaster(frame, v_ego=0.05 * frame, d0=60.0))
  assert p.output_should_stop
  stops = []
  for frame in range(1, 9):
    p.update(submaster(frame, v_ego=10.0 + 0.05 * frame, d0=60.0))
    stops.append(bool(p.output_should_stop))
  assert stops[2:] == [False] * 6, stops  # released once the 0.1 s debounce has run out

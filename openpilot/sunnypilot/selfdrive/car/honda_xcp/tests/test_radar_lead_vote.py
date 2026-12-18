"""Tests for the 2026-12-13 lead vote in radar.py (XCP_LEAD_VOTE): the 2-of-3 vote on the list speed
MEASUREMENT of an UNPAIRED track (bounded KF seed, track.update vRel/vLead, base_kf update, published
camera fallback cam_vrel), the unpaired-shadow aLeadK clamp at BOSCH_A_LEAD_ACCEL_MIN, and the
once-per-track re-seed at the bounded speed with zero acceleration for tracks younger than
XCP_VOTE_RESEED_S. XCP_LEAD_VOTE False = the pre-vote policy (bit-identical to 592de84b41).

Scenario: ego 20 m/s; a list track at 30 m reads vRel -12.0 (10 m/s slower than the truth); the vision
lead (prob 0.95, x = dRel + 1.52, v = 18.0, i.e. refA -2.0 m/s) and the nearest measured in-path XCP row
(vRel -2.5, refB) agree within 3.0 m/s, so the vote bounds the measurement to
min(refA, refB) - XCP_VOTE_MARGIN_MPS = -5.5 m/s. The XCP row is 9.5 m/s away from the list point, so
the dv gate (3.0 m/s) keeps the track unpaired and the bounded value is what the R4 shadow publishes."""
from __future__ import annotations

import pytest

import os
import sys
import types
from collections import deque
from pathlib import Path
from types import SimpleNamespace


def _bootstrap() -> None:
  """Put the repo on sys.path and stub the Linux-only imports the modules under test pull in (offline/Windows)."""
  root = Path(__file__).resolve().parents[5]
  for p in (str(root), str(root / "opendbc_repo")):
    if p not in sys.path:
      sys.path.insert(0, p)
  if "fcntl" not in sys.modules:
    try:
      import fcntl  # noqa: F401
    except ImportError:
      m = types.ModuleType("fcntl")
      m.flock = lambda *a, **k: None
      m.LOCK_EX, m.LOCK_NB, m.LOCK_UN = 2, 4, 0
      sys.modules["fcntl"] = m
  if not hasattr(os, "O_NONBLOCK"):
    os.O_NONBLOCK = 0  # Windows: os.open ignores it
  try:
    import setproctitle  # noqa: F401
  except ImportError:
    m = types.ModuleType("setproctitle")
    m.setproctitle = lambda *a, **k: None
    m.getproctitle = lambda: "pytest"
    sys.modules["setproctitle"] = m
  try:
    import msgq  # noqa: F401
  except ImportError:
    m = types.ModuleType("msgq")
    for name in ("fake_event_handle", "drain_sock_raw", "MultiplePublishersError", "IpcError", "Poller",
                 "SubSocket", "PubSocket", "SocketEventHandle", "toggle_fake_events", "set_fake_prefix",
                 "get_fake_prefix", "delete_fake_prefix", "wait_for_one_event"):
      setattr(m, name, type(name, (), {}))
    sys.modules["msgq"] = m
  if "openpilot.common.params" not in sys.modules:
    try:
      import openpilot.common.params  # noqa: F401
    except Exception:
      m = types.ModuleType("openpilot.common.params")

      class Params:
        def __init__(self, d: str = ""):
          self.d = d

        def get_bool(self, key: str) -> bool:
          return False

      m.Params = Params
      sys.modules["openpilot.common.params"] = m
  import socket
  if not hasattr(socket, "AF_UNIX"):
    import openpilot.common.swaglog as swaglog
    swaglog.UnixDomainSocketHandler.connect = lambda self: None
    swaglog.UnixDomainSocketHandler.emit = lambda self, record: None


_bootstrap()

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy import BOSCH_A_LEAD_ACCEL_MIN, BoschALeadPolicy
import openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy as radar_mod

T0 = 10_000_000_000
STEP = 50_000_000  # one radard cycle (DT_MDL)


@pytest.fixture(autouse=True)
def _stock_rules(monkeypatch):
  # the 2026-12-12 lead tweaks are off: these tests pin the pre-tweaks policy plus the lead vote;
  # the vote itself is on unless a test switches it off
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", False)
  monkeypatch.setattr(radar_mod, "XCP_LEAD_VOTE", True)


def _dummy_radar():
  from opendbc.car.honda.bosch_a_radar import BOSCH_A_FREQ_HZ
  from openpilot.selfdrive.controls.radard import KalmanParams
  return SimpleNamespace(
    ready=True,
    v_ego=20.0,
    v_ego_hist=deque([20.0], maxlen=4),
    tracks={},
    kalman_params=KalmanParams(1.0 / BOSCH_A_FREQ_HZ),
    lead_prob_filters=[FirstOrderFilter(0.0, 0.2, DT_MDL), FirstOrderFilter(0.0, 0.2, DT_MDL)],
  )


def _make_sm(mono_ns: int, *, speed: float = 20.0, lead_prob: float = 0.95, lead_x: float = 31.52,
             lead_v: float = 18.0, frame: int = 1):
  def _lead(x: float, v: float, prob: float) -> SimpleNamespace:
    return SimpleNamespace(x=[x], y=[0.0], v=[v], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=prob)
  mv = SimpleNamespace(leadsV3=[_lead(lead_x, lead_v, lead_prob), _lead(300.0, 20.0, 0.0)],
                       velocity=SimpleNamespace(x=[speed]))

  class _SM(dict):
    def __init__(self):
      super().__init__({"carState": SimpleNamespace(vEgo=speed, standstill=False), "modelV2": mv})
      self.recv_frame = {"radarTracks": frame, "carState": 1, "modelV2": 1}
      self.logMonoTime = {"radarTracks": mono_ns, "modelV2": mono_ns}

  return _SM()


def _make_point(track_id: int = 22, d_rel: float = 30.0, y_rel: float = 0.1, v_rel: float = -12.0, measured: bool = True):
  return SimpleNamespace(
    trackId=track_id,
    dRel=d_rel,
    yRel=y_rel,
    vRel=v_rel,
    deprecated=SimpleNamespace(measured=measured),
  )


def _xcp_row(ts: int, v_rel: float, *, d_rel: float = 30.0, y_rel: float = 0.1) -> dict:
  # a fresh measured in-path row with no op_track_id: the trailer-fallback dv gate (3.0 m/s) decides pairing
  return {"slot": 5, "rtid": 10, "stage": "measured", "kin_age_ms": 20.0,
          "kin_updated_ns": ts, "kin_changed_ns": ts, "lat_valid": True, "ghost": False,
          "flags": 0xE0C0, "age": 40, "dRel_m": d_rel, "yRel_m": y_rel,
          "vRel_mps": v_rel, "ax_mps2": -2.0, "trust_accel": True}


def _cycle(pol: BoschALeadPolicy, rad, t: int, *, point_vrel: float, lead_v: float = 18.0, lead_prob: float = 0.95,
           lead_x: float = 31.52, row: dict | None = None) -> list:
  sm = _make_sm(t, lead_prob=lead_prob, lead_x=lead_x, lead_v=lead_v, frame=t // STEP)
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, point_vrel, measured=True)])
  pol.set_xcp_snapshot({"mono_ns": t, "tracks_by_op_id": {}, "targets": [row]} if row is not None else None)
  rad.lead_prob_filters[0].x = 0.95  # a confident model lead (the replay harness primes this before leads())
  pol.update_tracks(sm, rr, rad)
  return pol.leads(sm, rad, 20.0)



@pytest.fixture(autouse=True)
def _armed_lead_policy(monkeypatch):
  """These tests cover the Alpha lead policy, which radard arms only when the XCP Lead Policy (Alpha) setting is on."""
  from openpilot.sunnypilot.selfdrive.car.honda_xcp import lead_policy as _radar
  monkeypatch.setattr(_radar, "XCP_LEAD_POLICY", True)


def _cycle_sm_xcp(pol: BoschALeadPolicy, rad, t: int, *, point_vrel: float, row: dict) -> list:
  """One cycle the way radard drives it on the car: the XCP row arrives as the cereal xcpRadar message on sm
  (no set_xcp_snapshot, no /dev/shm file: xcp_path=None)."""
  sm = _make_sm(t, frame=t // STEP)
  tgt = SimpleNamespace(stage="measured", ghost=False, latUpdatedNs=t, opTrackId=-1, slot=row["slot"], radarTrackId=row["rtid"],
                        age=row["age"], flags=row["flags"], dRelM=row["dRel_m"], yRelM=row["yRel_m"], vRelMps=row["vRel_mps"],
                        axMps2=row["ax_mps2"], kinAgeMs=row["kin_age_ms"], kinUpdatedNs=t, kinChangedNs=t, kinValueChanges=1,
                        trustAccel=True)
  sm["xcpRadar"] = SimpleNamespace(monoNs=t, targets=[tgt])
  sm.recv_frame["xcpRadar"] = t // STEP
  sm.logMonoTime["xcpRadar"] = t
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, point_vrel, measured=True)])
  rad.lead_prob_filters[0].x = 0.95
  pol.update_tracks(sm, rr, rad)
  return pol.leads(sm, rad, 20.0)


def test_vote_reads_the_cycle_snapshot_from_sm_not_the_shm_file():
  # on the car the snapshot is the xcpRadar message; the vote used to re-read /dev/shm (None here) and never fired
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  for step in range(2):
    t = T0 + step * STEP
    _cycle_sm_xcp(pol, rad, t, point_vrel=-12.0, row=_xcp_row(t, -2.5))
  assert pol._xcp_snapshot_now is not None
  assert rad.tracks[22].cam_vrel == -5.5  # bounded by the vote (min(refs) - margin), not the raw -12.0


def test_vote_raises_slow_unpaired_list_measurement_to_min_refs_minus_margin(monkeypatch):
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # the vision lead (refA -2.0) and the XCP row (refB -2.5) agree; the list point reads -12.0
  row = _xcp_row(T0, -2.5)
  for step in range(2):
    out = _cycle(pol, rad, T0 + step * STEP, point_vrel=-12.0, row=row)
  tr = rad.tracks[22]
  assert not tr.xcp_speed_applied  # the 9.5 m/s dv keeps the track unpaired
  assert tr.xcp_publishing_fallback
  # the fed measurement and the KF seed are the bounded value (min(refs) - margin = -5.5, vLead 14.5)
  assert tr.cam_vrel == -5.5
  assert tr.kf.x[0][0] == pytest.approx(14.5, abs=1e-9)
  assert tr.base_kf.x[0][0] == pytest.approx(14.5, abs=1e-9)
  # the published leadOne is the R4 shadow's bounded value, raised from the raw -12.0
  assert out[0]["radar"] and out[0]["radarTrackId"] == 22
  shadow = pol._shadow_published[0]
  assert shadow is not None
  assert out[0]["vRel"] == shadow["vRel"]
  assert out[0]["vRel"] == pytest.approx(-5.5, abs=1e-9)
  assert out[0]["aLeadK"] >= BOSCH_A_LEAD_ACCEL_MIN
  # with the vote off the same cycles feed and publish the raw -12.0
  monkeypatch.setattr(radar_mod, "XCP_LEAD_VOTE", False)
  pol_off = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad_off = _dummy_radar()
  out_off = _cycle(pol_off, rad_off, T0, point_vrel=-12.0, row=row)
  out_off = _cycle(pol_off, rad_off, T0 + STEP, point_vrel=-12.0, row=_xcp_row(T0 + STEP, -2.5))
  assert rad_off.tracks[22].cam_vrel == -12.0
  assert out_off[0]["vRel"] < -11.0


def test_vote_unchanged_when_references_disagree_more_than_margin():
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # refA -2.0 vs refB -6.0: a 4.0 m/s disagreement, above XCP_VOTE_AGREE_MPS
  out = _cycle(pol, rad, T0, point_vrel=-12.0, row=_xcp_row(T0, -6.0))
  tr = rad.tracks[22]
  assert tr.cam_vrel == -12.0
  assert tr.kf.x[0][0] == 8.0  # the raw vLead seed
  assert out[0]["vRel"] < -11.0


def test_vote_unchanged_when_vision_reference_missing():
  # (i) low vision prob: below XCP_VOTE_VISION_PROB
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  _cycle(pol, rad, T0, point_vrel=-12.0, lead_prob=0.5, row=_xcp_row(T0, -2.5))
  assert rad.tracks[22].cam_vrel == -12.0
  # (ii) range gate fails: the vision lead is 15 m from the track (gate max(10, 0.2*30) = 10 m)
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  _cycle(pol2, rad2, T0, point_vrel=-12.0, lead_x=45.0, row=_xcp_row(T0, -2.5))
  assert rad2.tracks[22].cam_vrel == -12.0


def test_vote_unchanged_without_measured_inpath_xcp_row():
  # (i) no XCP row at all
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  _cycle(pol, rad, T0, point_vrel=-12.0, row=None)
  assert rad.tracks[22].cam_vrel == -12.0
  # (ii) the row is 25 m from the track (gate XCP_VOTE_XCP_RANGE_M = 3 m + 10%)
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  _cycle(pol2, rad2, T0, point_vrel=-12.0, row=_xcp_row(T0, -2.5, d_rel=55.0))
  assert rad2.tracks[22].cam_vrel == -12.0
  # (iii) the row is off path (|yRel| 2.0 m > XCP_VOTE_INPATH_Y_M = 1.2 m)
  pol3 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad3 = _dummy_radar()
  _cycle(pol3, rad3, T0, point_vrel=-12.0, row=_xcp_row(T0, -2.5, y_rel=2.0))
  assert rad3.tracks[22].cam_vrel == -12.0


def test_vote_never_lowers_a_faster_list_measurement():
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # the list reads -2.0, faster than both refs (refA -12.0, refB -12.5, bound -15.5): the vote never lowers
  out = _cycle(pol, rad, T0, point_vrel=-2.0, lead_v=8.0, row=_xcp_row(T0, -12.5))
  tr = rad.tracks[22]
  assert tr.cam_vrel == -2.0
  assert tr.kf.x[0][0] == 18.0  # the raw vLead seed
  assert out[0]["vRel"] == pytest.approx(-2.0, abs=1e-9)


def test_vote_leaves_a_paired_track_to_the_radar():
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # the list reads -4.0, within 1.5 m/s of the XCP row: the track pairs and the radar dictates the speed.
  # The vote would bound the list measurement to -5.5 (refA -2.0, refB -2.5), but a paired track does not take it.
  for step in range(2):
    out = _cycle(pol, rad, T0 + step * STEP, point_vrel=-4.0, row=_xcp_row(T0 + step * STEP, -2.5))
  tr = rad.tracks[22]
  assert tr.xcp_speed_applied
  assert tr.vRel == -2.5  # the radar value, not the bounded -5.5
  assert out[0]["vRel"] > -4.0


def test_reseed_fires_once_for_a_young_track_and_zeroes_acceleration():
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  kp = rad.kalman_params
  row = _xcp_row(T0, -2.5)
  # cycle 0: the track is created with the bounded seed (vLead 14.5, zero accel)
  _cycle(pol, rad, T0, point_vrel=-12.0, row=row)
  tr = rad.tracks[22]
  assert tr.first_seen_ns == T0
  assert not tr.vote_reseeded
  # cycle 1 (age 0.05 s < XCP_VOTE_RESEED_S): the vote bounds again -> the re-seed fires, once
  _cycle(pol, rad, T0 + STEP, point_vrel=-12.0, row=_xcp_row(T0 + STEP, -2.5))
  assert tr.vote_reseeded
  assert tr.kf.x[0][0] == pytest.approx(14.5, abs=1e-9)
  assert tr.kf.x[1][0] == pytest.approx(0.0, abs=1e-9)
  assert tr.base_kf.x[0][0] == pytest.approx(14.5, abs=1e-9)
  assert tr.base_kf.x[1][0] == pytest.approx(0.0, abs=1e-9)
  # cycle 2: the refs now bound to vLead 15.5 (refA -1.0, refB -1.5): no second re-seed, the KF evolves
  out = _cycle(pol, rad, T0 + 2 * STEP, point_vrel=-12.0, lead_v=19.0, row=_xcp_row(T0 + 2 * STEP, -1.5))
  assert tr.vote_reseeded
  assert tr.kf.x[0][0] == pytest.approx(14.5 + kp.K[0][0] * 1.0, abs=1e-9)
  assert tr.kf.x[1][0] == pytest.approx(kp.K[1][0] * 1.0, abs=1e-9)
  assert tr.kf.x != [[15.5], [0.0]]
  assert out[0]["aLeadK"] >= BOSCH_A_LEAD_ACCEL_MIN


def test_reseed_needs_a_track_younger_than_one_second():
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  kp = rad.kalman_params
  # 1.5 s with disagreeing refs (refA -2.0, refB -6.0): the track warms up on the raw list speed, unbounded
  for step in range(31):
    _cycle(pol, rad, T0 + step * STEP, point_vrel=-12.0, row=_xcp_row(T0 + step * STEP, -6.0))
  tr = rad.tracks[22]
  assert not tr.vote_reseeded
  assert tr.kf.x[0][0] == pytest.approx(8.0, abs=1e-9)  # flat raw list speed: the KF stays at vLead 8.0, zero accel
  assert tr.kf.x[1][0] == pytest.approx(0.0, abs=1e-9)
  # the refs now agree: the vote bounds the measurement, but the track is 1.55 s old (>= XCP_VOTE_RESEED_S): no re-seed
  _cycle(pol, rad, T0 + 31 * STEP, point_vrel=-12.0, row=_xcp_row(T0 + 31 * STEP, -2.5))
  assert not tr.vote_reseeded
  assert tr.cam_vrel == -5.5  # the measurement is still bounded ...
  assert tr.kf.x[0][0] == pytest.approx(8.0 + kp.K[0][0] * 6.5, abs=1e-9)  # ... but the KF evolves raw, not re-seeded
  assert tr.kf.x != [[14.5], [0.0]]


def test_flag_off_is_the_unmodified_policy_over_a_multi_cycle_sequence(monkeypatch):
  # with XCP_LEAD_VOTE off, every published leadOne field over a multi-cycle sequence in which the vote
  # would fire (refs agreeing, list 10 m/s slow) equals a run with the vote mechanism made a no-op
  def _run() -> list:
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    published = []
    for step in range(12):
      t = T0 + step * STEP
      out = _cycle(pol, rad, t, point_vrel=-12.0, row=_xcp_row(t, -2.5))
      lead = out[0]
      published.append({k: lead.get(k, None) for k in
                        ("present", "radar", "dRel", "yRel", "vRel", "vLead", "vLeadK", "aLeadK",
                         "radarTrackId", "modelProb")})
    return published

  monkeypatch.setattr(radar_mod, "XCP_LEAD_VOTE", False)
  off = _run()
  monkeypatch.setattr(radar_mod, "XCP_LEAD_VOTE", True)
  monkeypatch.setattr(radar_mod.BoschALeadPolicy, "_xcp_lead_vote_vrel",
                      lambda self, d_rel, v_rel, vlead, now_ns, track_id=None: v_rel)  # the vote made a no-op: the unmodified logic
  on = _run()
  assert len(off) == len(on) == 12
  for i, (a, b) in enumerate(zip(off, on, strict=True)):
    assert a == b, f"cycle {i} differs with the flag off: {a} vs {b}"


def test_vote_reference_row_must_be_the_same_object():
  # refA -2.0 (vision) would agree with an off-object row at -2.5, but that row is 8 m from the 30 m track
  # (gate 3 m + 10% * 30 = 6 m): no vote
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  _cycle(pol, rad, T0, point_vrel=-12.0, row=_xcp_row(T0, -2.5, d_rel=38.0))
  assert rad.tracks[22].cam_vrel == -12.0
  # the same row 5 m away is the same object: the vote bounds it
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  _cycle(pol2, rad2, T0, point_vrel=-12.0, row=_xcp_row(T0, -2.5, d_rel=35.0))
  assert rad2.tracks[22].cam_vrel == pytest.approx(-5.5)
  # a row linked to ANOTHER camera track (op_track_id 99) is never this object's reference, even when close
  pol3 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad3 = _dummy_radar()
  _cycle(pol3, rad3, T0, point_vrel=-12.0, row=dict(_xcp_row(T0, -2.5, d_rel=31.0), op_track_id=99))
  assert rad3.tracks[22].cam_vrel == -12.0

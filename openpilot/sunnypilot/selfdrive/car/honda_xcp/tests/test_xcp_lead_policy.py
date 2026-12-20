"""Tests for the Alpha XCP lead policy (radar.py XCP_LEAD_POLICY, setting HondaXcpLeadPolicy), XcpRadarLogger shm export,
and BoschALeadPolicy fusion with the policy armed. Grown from the maintainer's XCP assist test (commit 86bac14fef).
"""
from __future__ import annotations

import pytest

import json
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

from opendbc.car.honda.bosch_a_radar import BOSCH_A_FREQ_HZ
from opendbc.car.honda.values import HondaFlags
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy import BoschALeadPolicy
import openpilot.sunnypilot.selfdrive.car.honda_xcp.lead_policy as radar_mod
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import XcpRadarLogger


@pytest.fixture(autouse=True)
def _stock_rules(monkeypatch):
  # every test here pins the rules as of b750b3e761; the 2026-12-12 lead tweaks are switched on by their own tests at the end of the file
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", False)


class _DummyKalman:
  def __init__(self, dt: float):
    from openpilot.selfdrive.controls.radard import KalmanParams
    kp = KalmanParams(dt)
    self.A = kp.A
    self.C = kp.C
    self.K = kp.K


def _civic_cp(*, radar_unavailable: bool = False):
  from openpilot.sunnypilot.selfdrive.car.honda_xcp.tests.bl_compat import honda_cp
  return honda_cp(radar_unavailable=radar_unavailable)


def _dummy_radar():
  return SimpleNamespace(
    ready=True,
    v_ego=20.0,
    v_ego_hist=deque([20.0], maxlen=4),
    tracks={},
    kalman_params=_DummyKalman(1.0 / BOSCH_A_FREQ_HZ),
    lead_prob_filters=[FirstOrderFilter(0.0, 0.2, DT_MDL), FirstOrderFilter(0.0, 0.2, DT_MDL)],
  )


def _make_sm(mono_ns: int, *, a_ego: float = 0.0, standstill: bool = False, frame: int = 1):
  class _SM(dict):
    def __init__(self):
      super().__init__({
        "carState": SimpleNamespace(aEgo=a_ego, standstill=standstill),
        "modelV2": SimpleNamespace(leadsV3=[]),
      })
      self.recv_frame = {"radarTracks": frame}
      self.logMonoTime = {"radarTracks": mono_ns, "modelV2": mono_ns}
  return _SM()


def _make_point(track_id: int = 22, d_rel: float = 28.0, y_rel: float = 0.2, v_rel: float = -2.0, measured: bool = True):
  return SimpleNamespace(
    trackId=track_id,
    dRel=d_rel,
    yRel=y_rel,
    vRel=v_rel,
    deprecated=SimpleNamespace(measured=measured),
  )



@pytest.fixture(autouse=True)
def _armed_lead_policy(monkeypatch):
  """These tests cover the Alpha lead policy, which radard arms only when the XCP Lead Policy (Alpha) setting is on."""
  from openpilot.sunnypilot.selfdrive.car.honda_xcp import lead_policy as _radar
  monkeypatch.setattr(_radar, "XCP_LEAD_POLICY", True)


def test_policy_xcp_off_is_strictly_stock_and_on_removes_lag(tmp_path):
  t0 = 10_000_000_000
  shm_path = tmp_path / "xcp_radar_points.json"

  def _make_target(ts: int, v_rel: float) -> dict:
    return {
      "slot": 33,
      "rtid": 403,
      "age": 40,
      "stage": "measured",
      "ghost": False,
      "flags": 0xE0C0,
      "dRel_m": 31.39,
      "yRel_m": 0.2,
      "vRel_mps": v_rel,
      "ax_mps2": -3.2,
      "kin_age_ms": 20.0,
      "kin_updated_ns": ts,
      "lat_valid": True,
      "trust_accel": True,
    }

  # Run baseline stock policy (xcp_assist=False, no file) vs xcp_assist=False with live file: must be identical.
  pol_stock = BoschALeadPolicy(xcp_assist=False, xcp_path=None)
  pol_off = BoschALeadPolicy(xcp_assist=False, xcp_path=shm_path)
  pol_on = BoschALeadPolicy(xcp_assist=True, xcp_path=shm_path)

  rad_stock, rad_off, rad_on = _dummy_radar(), _dummy_radar(), _dummy_radar()
  # Simulate 0x2C8 U11 railed at -12.0 m/s & unmeasured coast while actual XCP target ramps faster.
  rr = SimpleNamespace(points=[_make_point(22, 28.0, 0.2, -12.0, measured=False)])
  v_seq = tuple(round(-17.5 - 0.35 * i, 2) for i in range(8))
  for step, xv in enumerate(v_seq):
    ts = t0 + step * 50_000_000
    t_entry = _make_target(ts, xv)
    xcp_payload = {
      "mono_ns": ts,
      "boot_offset_ns": 0,
      "tracks_by_op_id": {"22": t_entry},
      "targets": [t_entry],
    }
    tmp_shm = shm_path.with_suffix(".tmp")
    tmp_shm.write_bytes(json.dumps(xcp_payload).encode("utf-8"))
    os.replace(tmp_shm, shm_path)
    sm = _make_sm(ts, a_ego=0.2, frame=step + 1)
    pol_stock.update_tracks(sm, rr, rad_stock)
    pol_off.update_tracks(sm, rr, rad_off)
    pol_on.update_tracks(sm, rr, rad_on)

  t_stock, t_off, t_on = rad_stock.tracks[22], rad_off.tracks[22], rad_on.tracks[22]
  assert (t_off.vRel, t_off.vLeadK, t_off.aLeadK, t_off.cnt, t_off.direct) == (
    t_stock.vRel, t_stock.vLeadK, t_stock.aLeadK, t_stock.cnt, t_stock.direct
  )
  assert t_on.vRel == v_seq[-1]
  # S6: direct/measured remain faithful to the underlying 0x280 point.
  assert t_on.direct is False and t_on.measured is False
  assert t_on.vLead < t_off.vLead - 5.0
  assert t_on.vLeadK < t_off.vLeadK - 5.0
  # S7/S8: aLeadK comes from KF velocity evolution, not raw ax_mps2 injection.
  assert -2.0 < t_on.aLeadK < -0.5


def test_policy_gates_reject_stale_coasting_ghost_lowconf_and_clutter():
  t0 = 20_000_000_000
  cases = [
    ("stale_snapshot", t0 - 250_000_000, {"stage": "measured", "kin_age_ms": 20.0, "ghost": False, "flags": 0xE0C0, "age": 30, "dRel_m": 28.0,
                                          "yRel_m": 0.1, "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": True}, -2.0),
    ("stale_kin", t0, {"stage": "measured", "kin_age_ms": 250.0, "ghost": False, "flags": 0xE0C0, "age": 30, "dRel_m": 28.0, "yRel_m": 0.1,
                       "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": True}, -2.0),
    ("coasting", t0, {"stage": "coasting", "kin_age_ms": 20.0, "ghost": False, "flags": 0xA0C0, "age": 30, "dRel_m": 28.0, "yRel_m": 0.1,
                      "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": False}, -2.0),
    ("ghost", t0, {"stage": "measured", "kin_age_ms": 20.0, "ghost": True, "flags": 0xE0E0, "age": 30, "dRel_m": 28.0, "yRel_m": 0.1,
                   "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": False}, -2.0),
    ("low_conf", t0, {"stage": "measured", "kin_age_ms": 20.0, "ghost": False, "flags": 0xF040, "age": 30, "dRel_m": 28.0, "yRel_m": 0.1,
                      "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": False}, -2.0),
    ("immature_age", t0, {"stage": "measured", "kin_age_ms": 20.0, "ghost": False, "flags": 0xE0C0, "age": 4, "dRel_m": 28.0, "yRel_m": 0.1,
                          "lat_valid": True, "vRel_mps": -4.0, "ax_mps2": -2.0, "trust_accel": False}, -2.0),
    ("stationary_clutter", t0, {"stage": "measured", "kin_age_ms": 20.0, "ghost": False, "flags": 0xE0C0, "age": 30, "dRel_m": 28.0, "yRel_m": 0.1,
                                "lat_valid": True, "vRel_mps": -19.8, "ax_mps2": 0.0, "trust_accel": True}, -1.5),
  ]
  for name, snap_mono, target, op_vrel in cases:
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    pol.set_xcp_snapshot({"mono_ns": snap_mono, "tracks_by_op_id": {"22": target}, "targets": [target]})
    rr = SimpleNamespace(points=[_make_point(22, 28.0, 0.1, op_vrel, measured=True)])
    pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
    assert rad.tracks[22].vRel == op_vrel, f"{name} should have been rejected"


def test_xcp_logger_shm_export_and_trailer_fallback_replay(tmp_path):
  t0 = 30_000_000_000
  ui_path = tmp_path / "xcp_radar_points.json"
  assist_path = tmp_path / "xcp_radar_assist.json"
  # carFw lists the A150 radar part so this branch's layout table enables the logger (offline stand-in for CarParams).
  cp = SimpleNamespace(brand="honda", flags=int(HondaFlags.BOSCH), passive=False,
                       carFw=[SimpleNamespace(fwVersion=b"36802-TBA-A150")])
  logger = XcpRadarLogger(cp, shm_path=ui_path, assist_shm_path=assist_path)
  logger.state = "READY"
  logger.last_v_ego = 18.0
  logger.slot_cache[33].update({
    "X_raw": int(round(31.59 * 128)),
    "Vx_raw": int(round(-6.4 * 256)),
    "Ax_raw": int(round(-2.6 * 2048)),
    "Y_raw": int(round(0.25 * 128)),
    "Vy_raw": 0,
    "age": 45,
    "flags": 0xE0C0,
    "subflags": 0x0400,
    "qual": 25,
    "cls_conf": 85,
    "radar_track_id": 403,
    "kin_updated_ns": t0 - 20_000_000,
    "lat_updated_ns": t0 - 20_000_000,
    "age_updated_ns": t0 - 20_000_000,
    "flags_updated_ns": t0 - 20_000_000,
    "updated_ns": t0 - 20_000_000,
    "last_rtt_ns": 10_000_000,
  })
  # S2: Slot with uninitialized lateral read (lat_updated_ns == 0) must be excluded from assist export.
  logger.slot_cache[11].update({
    "X_raw": int(round(20.0 * 128)),
    "Vx_raw": int(round(-5.0 * 256)),
    "Ax_raw": 0,
    "Y_raw": 0,
    "Vy_raw": 0,
    "age": 30,
    "flags": 0xE0C0,
    "subflags": 0x0400,
    "qual": 25,
    "cls_conf": 80,
    "radar_track_id": 404,
    "kin_updated_ns": t0 - 20_000_000,
    "lat_updated_ns": 0,
    "age_updated_ns": t0 - 20_000_000,
    "flags_updated_ns": t0 - 20_000_000,
    "updated_ns": t0 - 20_000_000,
    "last_rtt_ns": 10_000_000,
  })
  logger.active_slots[33] = logger.slot_cache[33]
  logger.active_slots[11] = logger.slot_cache[11]
  # dv = 2.2 < 3.5 with 3.39 m trailer offset populates tracks_by_op_id["22"] cleanly.
  logger.observe_radar_tracks(SimpleNamespace(points=[SimpleNamespace(trackId=22, dRel=28.20, yRel=0.20, vRel=-4.20)]), t0)
  logger._maybe_log_20hz(t0)

  ui_data = json.loads(ui_path.read_text())
  assert set(ui_data) == {"mono_ns", "points"}
  data = json.loads(assist_path.read_text())
  assert "boot_offset_ns" in data
  assert "22" in data["tracks_by_op_id"]
  assert len(data["targets"]) == 1
  assert data["targets"][0]["lat_valid"] is True

  # radard slightly earlier (t0 - 15 ms within future skew tolerance) reads assist shm file cleanly.
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=assist_path)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 28.20, 0.20, -4.20, measured=True)])
  pol.update_tracks(_make_sm(t0 - 15_000_000, a_ego=-0.1, frame=1), rr, rad)
  expected_vrel = round(int(round(-6.4 * 256)) / 256.0, 4)
  assert rad.tracks[22].vRel == expected_vrel
  assert rad.tracks[22].vLeadK == expected_vrel + rad.v_ego_hist[0]

  # close() unlinks both shm files cleanly.
  logger.close()
  assert not ui_path.exists()
  assert not assist_path.exists()

  # S3: Non-railed fallback accepts dv <= 3.0 (dv = 2.6) and rejects dv = 4.6 (> 3.0).
  pol_fb = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad_fb = _dummy_radar()
  targets_no_id = [{k: v for k, v in data["targets"][0].items() if k != "op_track_id"}]
  pol_fb.set_xcp_snapshot({"mono_ns": t0, "targets": targets_no_id})
  rr_ok = SimpleNamespace(points=[_make_point(22, 28.20, 0.20, -3.80, measured=True)])
  pol_fb.update_tracks(_make_sm(t0, a_ego=-0.1, frame=1), rr_ok, rad_fb)
  assert rad_fb.tracks[22].vRel == expected_vrel

  pol_rej = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad_rej = _dummy_radar()
  pol_rej.set_xcp_snapshot({"mono_ns": t0, "targets": targets_no_id})
  rr_wide_dv = SimpleNamespace(points=[_make_point(22, 28.20, 0.20, -1.80, measured=True)])
  pol_rej.update_tracks(_make_sm(t0, a_ego=-0.1, frame=1), rr_wide_dv, rad_rej)
  assert rad_rej.tracks[22].vRel == -1.80


def test_handoff_guard_avoids_aleadk_step_spike_and_no_hold(monkeypatch):
  # the S5 section below expects the pre-R3 drop (immediate revert to the camera speed); C2's R3 hold
  # would keep the last radar speed for 0.5 s, so this test pins the old R3 default off
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", False)
  t0 = 40_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # Frames 1..3: lagged 0x280 at vRel = -1.0 m/s
  rr = SimpleNamespace(points=[_make_point(22, 35.0, 0.2, -1.0, measured=True)])
  for step in range(3):
    pol.update_tracks(_make_sm(t0 + step * 50_000_000, a_ego=0.0, frame=step + 1), rr, rad)
  assert abs(rad.tracks[22].aLeadK) < 0.2

  # Frame 4: XCP activates at vRel = -3.5 m/s -> must NOT spike KF accel on handoff (S10)!
  t_on = t0 + 3 * 50_000_000
  target = {"slot": 33, "rtid": 10, "stage": "measured", "kin_age_ms": 20.0, "kin_updated_ns": t_on,
            "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 30,
            "dRel_m": 35.0, "yRel_m": 0.2, "vRel_mps": -3.5, "ax_mps2": -3.5, "trust_accel": True}
  pol.set_xcp_snapshot({"mono_ns": t_on, "tracks_by_op_id": {"22": target}, "targets": [target]})
  pol.update_tracks(_make_sm(t_on, a_ego=0.0, frame=4), rr, rad)
  assert rad.tracks[22].vRel == -3.5
  assert abs(rad.tracks[22].aLeadK) < 0.2

  # S5: XCP_ASSIST_HOLD_FRAMES == 0 -> immediately on next frame without snapshot, revert cleanly to base_kf without spike.
  pol.set_xcp_snapshot(None)
  for extra in range(1, 3):
    ts = t_on + extra * 50_000_000
    pol.update_tracks(_make_sm(ts, a_ego=0.0, frame=4 + extra), rr, rad)
    assert rad.tracks[22].vRel == -1.0
    assert abs(rad.tracks[22].aLeadK) < 0.2


def test_bob_audit_s1_to_s10_guards(tmp_path):
  t0 = 50_000_000_000
  # S1 + S2: eb s8 adjacent-lane slot (21.9 m, y=1.82 vs point 16.4 m, y=0.3) and zero/uninitialized yRel rejected.
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  eb_s8_adj = {"slot": 24, "stage": "measured", "kin_age_ms": 10.0, "kin_updated_ns": t0,
               "lat_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE240, "age": 54,
               "dRel_m": 21.95, "yRel_m": 1.82, "vRel_mps": -2.62, "ax_mps2": -3.1}
  uninit_y = {"slot": 14, "stage": "measured", "kin_age_ms": 10.0, "kin_updated_ns": t0,
              "lat_updated_ns": 0, "ghost": False, "flags": 0xE0C0, "age": 30,
              "dRel_m": 16.5, "yRel_m": 0.0, "vRel_mps": -5.0, "ax_mps2": -2.0}
  legacy_zero_y = {"slot": 15, "stage": "measured", "kin_age_ms": 10.0,
                   "ghost": False, "flags": 0xE0C0, "age": 30,
                   "dRel_m": 16.5, "yRel_m": 0.0, "vRel_mps": -5.0, "ax_mps2": -2.0}
  pol.set_xcp_snapshot({"mono_ns": t0, "targets": [eb_s8_adj, uninit_y, legacy_zero_y]})
  rr = SimpleNamespace(points=[_make_point(35, 16.4, 0.3, -1.31, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  assert rad.tracks[35].vRel == -1.31 and not rad.tracks[35].xcp_active

  # S3: e6 s22 moving-vs-moving dv=6.76 m/s > 3.0 m/s rejected.
  e6_s22_adj = {"slot": 19, "op_track_id": 99, "stage": "measured", "kin_age_ms": 10.0,
                "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
                "dRel_m": 28.0, "yRel_m": 0.2, "vRel_mps": -8.26, "ax_mps2": -1.5}
  pol.set_xcp_snapshot({"mono_ns": t0 + 50_000_000, "targets": [e6_s22_adj]})
  pol.update_tracks(_make_sm(t0 + 50_000_000, frame=2), SimpleNamespace(points=[_make_point(34, 27.5, 0.2, -1.50, measured=True)]), rad)
  assert rad.tracks[34].vRel == -1.50

  # S4: Global 1-to-1 assignment prevents one XCP slot from feeding two 0x280 tracks.
  shared_slot = {"slot": 5, "rtid": 77, "stage": "measured", "kin_age_ms": 10.0, "kin_updated_ns": t0,
                 "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
                 "dRel_m": 30.0, "yRel_m": 0.1, "vRel_mps": -4.0, "ax_mps2": 0.0}
  pol.set_xcp_snapshot({"mono_ns": t0 + 100_000_000, "targets": [shared_slot]})
  rr_two = SimpleNamespace(points=[
    _make_point(10, 30.1, 0.1, -2.5, measured=True),
    _make_point(11, 31.2, 0.3, -2.5, measured=True),
  ])
  pol.update_tracks(_make_sm(t0 + 100_000_000, frame=3), rr_two, rad)
  assert rad.tracks[10].vRel == -4.0 and rad.tracks[10].xcp_active
  assert rad.tracks[11].vRel == -2.5 and not rad.tracks[11].xcp_active

  # S5 inter-read hold + S10 latch guard + S9 boot_offset_ns alignment.
  def _write_shm(path, payload):
    tmp_p = path.with_suffix(".tmp")
    tmp_p.write_bytes(json.dumps(payload).encode("utf-8"))
    os.replace(tmp_p, path)

  shm_path = tmp_path / "xcp_assist_boot.json"
  pol_s9 = BoschALeadPolicy(xcp_assist=True, xcp_path=shm_path)
  rad_s9 = _dummy_radar()
  snap_mono = t0 - 1_000_000_000  # CLOCK_MONOTONIC 1s behind CLOCK_BOOTTIME
  t_s9 = {"slot": 8, "rtid": 51, "op_track_id": 22, "stage": "measured", "kin_age_ms": 15.0,
          "kin_updated_ns": snap_mono, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
          "dRel_m": 35.0, "yRel_m": 0.1, "vRel_mps": -3.0, "ax_mps2": 0.0}
  _write_shm(shm_path, {
    "mono_ns": snap_mono,
    "boot_offset_ns": 1_000_000_000,
    "tracks_by_op_id": {"22": t_s9},
    "targets": [t_s9],
  })
  rr_22 = SimpleNamespace(points=[_make_point(22, 35.0, 0.1, -2.5, measured=True)])
  pol_s9.update_tracks(_make_sm(t0, frame=1), rr_22, rad_s9)
  assert rad_s9.tracks[22].xcp_active and rad_s9.tracks[22].vRel == -3.0

  # Same kin_updated_ns while ego brakes (v_ego 20 -> 18.5 m/s) preserves absolute v_lead (17.0 m/s), not vRel!
  rad_s9.v_ego = 18.5
  rad_s9.v_ego_hist.appendleft(18.5)
  _write_shm(shm_path, {
    "mono_ns": snap_mono + 50_000_000,
    "boot_offset_ns": 1_000_000_000,
    "tracks_by_op_id": {"22": t_s9},
    "targets": [t_s9],
  })
  pol_s9.update_tracks(_make_sm(t0 + 50_000_000, frame=2), rr_22, rad_s9)
  assert abs(rad_s9.tracks[22].vLead - 17.0) < 1e-6

  # S10: Large negative XCP step while base 0x280 is steady does not cross aLeadK <= -2.0 latch threshold.
  rad_s9.v_ego = 20.0
  rad_s9.v_ego_hist.appendleft(20.0)
  for step in range(3, 10):
    ts = t0 + step * 50_000_000
    t_step = dict(t_s9, kin_updated_ns=snap_mono + step * 50_000_000, vRel_mps=round(-3.0 - 0.5 * (step - 2), 2))
    _write_shm(shm_path, {
      "mono_ns": snap_mono + step * 50_000_000,
      "boot_offset_ns": 1_000_000_000,
      "tracks_by_op_id": {"22": t_step},
      "targets": [t_step],
    })
    pol_s9.update_tracks(_make_sm(ts, frame=step + 1), rr_22, rad_s9)
    assert rad_s9.tracks[22].aLeadK > -2.0


def test_xcp_updates_kf_on_non_fresh_radar_ticks_and_holds_without_damping():
  t0 = 60_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()

  # Seed base track on frame 1
  rr = SimpleNamespace(points=[_make_point(22, 35.0, 0.1, 0.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)

  # Drive 20 Hz XCP -3.0 m/s^2 ramp while radarTracks stays on frame=1 (fresh == False for 11 consecutive ticks!).
  # Variable-dt XCP KF must NOT drop those readings or lag behind true -3.0 m/s^2.
  for step in range(1, 13):
    ts = t0 + step * 50_000_000
    v_rel = round(-0.15 * (step - 1), 3)
    target = {
      "slot": 32,
      "rtid": 28,
      "op_track_id": 22,
      "stage": "measured",
      "kin_age_ms": 15.0,
      "kin_updated_ns": ts,
      "lat_valid": True,
      "ghost": False,
      "flags": 0xE0C0,
      "age": 40,
      "dRel_m": 34.0,
      "yRel_m": 0.1,
      "vRel_mps": v_rel,
      "ax_mps2": -3.0,
    }
    pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": target}, "targets": [target]})
    pol.update_tracks(_make_sm(ts, frame=1), rr, rad)

  tr = rad.tracks[22]
  # Unclamped internal KF tracks true -3.0 m/s^2 (within 0.6s) even when 0x280 radarTracks had fresh == False;
  # published aLeadK respects S10 -1.95 guard while base_kf is flat.
  assert tr.kf.x[1][0] <= -2.4
  assert tr.aLeadK == -1.95

  # Inter-read hold tick when radarTracks advances (fresh == True) with repeated kin_updated_ns
  # must NOT damp kf.x[1][0] toward zero.
  kf_accel_before_hold = tr.kf.x[1][0]
  kf_v_before_hold = tr.kf.x[0][0]
  for hold_step in range(1, 4):
    ts_hold = t0 + (12 + hold_step) * 50_000_000
    pol.set_xcp_snapshot({"mono_ns": ts_hold, "tracks_by_op_id": {"22": target}, "targets": [target]})
    pol.update_tracks(_make_sm(ts_hold, frame=1 + hold_step), rr, rad)
    assert tr.kf.x[1][0] == kf_accel_before_hold
    assert tr.kf.x[0][0] == kf_v_before_hold


def test_xcp_locked_closing_continuation_prevents_mid_brake_drop(monkeypatch):
  # LEAD_STAB_XCP_LINK_KEEP (always on) would keep a locked match past the exit gates this test exercises; isolate the gates
  monkeypatch.setattr(radar_mod, "LEAD_STAB_XCP_LINK_KEEP", False)
  # the locked-closing DV relaxation (pv - xv up to 8.0 m/s) only exists on the pre-R2 range path;
  # C2's cluster gate drops a 5.0 m/s mid-brake dv, so this test pins the old R2 default off;
  # step 5 expects the pre-R3 immediate drop on the upward jump, so R3 is pinned off as well
  monkeypatch.setattr(radar_mod, "XCP_R2_CLUSTER_GATE", False)
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", False)
  t0 = 70_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 12.0
  rad.v_ego_hist.appendleft(12.0)

  # Step 1 (unlocked): initial dv = 4.5 m/s (> 3.0) must be rejected; stationary clutter too.
  t_init_bad = {
    "slot": 11, "rtid": 781, "op_track_id": 34, "stage": "measured", "kin_age_ms": 15.0,
    "kin_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
    "dRel_m": 44.0, "yRel_m": -0.1, "vRel_mps": -2.0, "ax_mps2": -2.0,
  }
  rr_init = SimpleNamespace(points=[_make_point(34, 44.0, -0.1, 2.5, measured=True)])
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"34": t_init_bad}, "targets": [t_init_bad]})
  pol.update_tracks(_make_sm(t0, frame=1), rr_init, rad)
  assert not rad.tracks[34].xcp_active

  # Step 2 (acquire within dv <= 3.0)
  t_lock = dict(t_init_bad, kin_updated_ns=t0 + 50_000_000, vRel_mps=0.5)
  pol.set_xcp_snapshot({"mono_ns": t0 + 50_000_000, "tracks_by_op_id": {"34": t_lock}, "targets": [t_lock]})
  pol.update_tracks(_make_sm(t0 + 50_000_000, frame=2), rr_init, rad)
  assert rad.tracks[34].xcp_active and rad.tracks[34].vRel == 0.5

  # Step 3: mid-brake dv = 5.0 m/s closing (pv=+2.5, xv=-2.5) stays locked on same (slot, rtid)
  t_brake = dict(t_lock, kin_updated_ns=t0 + 100_000_000, dRel_m=42.5, vRel_mps=-2.5)
  pol.set_xcp_snapshot({"mono_ns": t0 + 100_000_000, "tracks_by_op_id": {"34": t_brake}, "targets": [t_brake]})
  pol.update_tracks(_make_sm(t0 + 100_000_000, frame=3), rr_init, rad)
  assert rad.tracks[34].xcp_active and rad.tracks[34].vRel == -2.5

  # Step 4: locked closing range lead xd < pd (pd=42.1, xd=38.4, dd=3.7 < 0.12*42.1) stays locked
  rr_close = SimpleNamespace(points=[_make_point(34, 42.1, -0.1, -1.5, measured=True)])
  t_close = dict(t_brake, kin_updated_ns=t0 + 150_000_000, dRel_m=38.4, vRel_mps=-5.5)
  pol.set_xcp_snapshot({"mono_ns": t0 + 150_000_000, "tracks_by_op_id": {"34": t_close}, "targets": [t_close]})
  pol.update_tracks(_make_sm(t0 + 150_000_000, frame=4), rr_close, rad)
  assert rad.tracks[34].xcp_active and rad.tracks[34].vRel == -5.5

  # Step 5: upward velocity jump (xv > pv + 3.0) while locked must still be rejected
  rr_slow = SimpleNamespace(points=[_make_point(34, 38.0, -0.1, -4.0, measured=True)])
  t_up = dict(t_close, kin_updated_ns=t0 + 200_000_000, dRel_m=38.0, vRel_mps=1.0)
  pol.set_xcp_snapshot({"mono_ns": t0 + 200_000_000, "tracks_by_op_id": {"34": t_up}, "targets": [t_up]})
  pol.update_tracks(_make_sm(t0 + 200_000_000, frame=5), rr_slow, rad)
  assert not rad.tracks[34].xcp_active and rad.tracks[34].vRel == -4.0


def test_xcp_active_track_skips_held_vrel_slope_bound():
  t0 = 80_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 18.0
  rad.v_ego_hist.appendleft(18.0)

  # Even when 0x280 point satisfies HELD_VREL_* (dRel >= 50 m, vRel <= -4.0 m/s, measured=False, flat range slope),
  # an active XCP Doppler track must NOT accumulate held_vrel_cycles or get lifted by held_vrel_bound.
  rr = SimpleNamespace(points=[_make_point(22, 80.0, 0.1, -9.5, measured=False)])
  for step in range(20):
    ts = t0 + step * 50_000_000
    target = {
      "slot": 11, "rtid": 100, "op_track_id": 22, "stage": "measured", "kin_age_ms": 15.0,
      "kin_updated_ns": ts, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 30,
      "dRel_m": 80.0, "yRel_m": 0.1, "vRel_mps": -10.0, "ax_mps2": -1.0,
    }
    pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": target}, "targets": [target]})
    pol.update_tracks(_make_sm(ts, frame=step + 1), rr, rad)

  assert rad.tracks[22].xcp_active is True
  assert rad.tracks[22].direct is False
  assert rad.tracks[22].held_vrel_cycles == 0
  # Compare against same track with XCP off -> held_vrel_cycles builds cleanly
  pol_off = BoschALeadPolicy(xcp_assist=False, xcp_path=None)
  rad_off = _dummy_radar()
  rad_off.v_ego = 18.0
  rad_off.v_ego_hist.appendleft(18.0)
  for step in range(20):
    pol_off.update_tracks(_make_sm(t0 + step * 50_000_000, frame=step + 1), rr, rad_off)
  assert rad_off.tracks[22].held_vrel_cycles > 0


def test_xcp_locked_closing_requires_nonzero_yrel_and_inlane_py(monkeypatch):
  # LEAD_STAB_XCP_LINK_KEEP (always on) would keep a locked match past the exit gates this test exercises; isolate the gates
  monkeypatch.setattr(radar_mod, "LEAD_STAB_XCP_LINK_KEEP", False)
  t0 = 90_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 14.0
  rad.v_ego_hist.appendleft(14.0)

  # Case A: Lock onto valid target, then send yRel_m == 0.0 (even with lat_valid=True and py == 0.0).
  # Relaxed dv > 3.0 and relaxed closing dd > 0.08*pd must be rejected, while normal dv <= 3.0 still qualifies.
  t_lock = {
    "slot": 11, "rtid": 781, "op_track_id": 34, "stage": "measured", "kin_age_ms": 15.0,
    "kin_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
    "dRel_m": 40.0, "yRel_m": 0.1, "vRel_mps": -1.0, "ax_mps2": -1.0,
  }
  rr_a = SimpleNamespace(points=[_make_point(34, 40.0, 0.0, -1.0, measured=True)])
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"34": t_lock}, "targets": [t_lock]})
  pol.update_tracks(_make_sm(t0, frame=1), rr_a, rad)
  assert rad.tracks[34].xcp_active

  t_y0_dv = dict(t_lock, kin_updated_ns=t0 + 50_000_000, yRel_m=0.0, vRel_mps=-6.0)
  pol.set_xcp_snapshot({"mono_ns": t0 + 50_000_000, "tracks_by_op_id": {"34": t_y0_dv}, "targets": [t_y0_dv]})
  pol.update_tracks(_make_sm(t0 + 50_000_000, frame=2), rr_a, rad)
  assert not rad.tracks[34].xcp_active

  # Re-lock, then send yRel_m == 0.0 with closing dd = 3.8 (> 0.08*40 = 3.2) and dv = 1.0 (<= 3.0).
  pol.set_xcp_snapshot({
    "mono_ns": t0 + 100_000_000,
    "tracks_by_op_id": {"34": dict(t_lock, kin_updated_ns=t0 + 100_000_000)},
    "targets": [dict(t_lock, kin_updated_ns=t0 + 100_000_000)],
  })
  pol.update_tracks(_make_sm(t0 + 100_000_000, frame=3), rr_a, rad)
  assert rad.tracks[34].xcp_active
  t_y0_dd = dict(t_lock, kin_updated_ns=t0 + 150_000_000, yRel_m=0.0, dRel_m=36.2, vRel_mps=-2.0)
  pol.set_xcp_snapshot({"mono_ns": t0 + 150_000_000, "tracks_by_op_id": {"34": t_y0_dd}, "targets": [t_y0_dd]})
  pol.update_tracks(_make_sm(t0 + 150_000_000, frame=4), rr_a, rad)
  # R2's narrow bound (-2.0 for yRel 0.0) rejects this row, and a rejected R2 falls back to exactly the policy-off gate. On atmv3 that gate
  # gives no exit widening without a real XCP lateral (stab_exit needs yRel != 0), so it rejects too: parity with policy off
  assert not rad.tracks[34].xcp_active

  # Normal dv <= 3.0 and dd <= 2.5 with yRel_m == 0.0 + lat_valid=True still qualifies cleanly.
  t_y0_ok = dict(t_lock, kin_updated_ns=t0 + 200_000_000, yRel_m=0.0, dRel_m=39.5, vRel_mps=-2.0)
  pol.set_xcp_snapshot({"mono_ns": t0 + 200_000_000, "tracks_by_op_id": {"34": t_y0_ok}, "targets": [t_y0_ok]})
  pol.update_tracks(_make_sm(t0 + 200_000_000, frame=5), rr_a, rad)
  assert rad.tracks[34].xcp_active and rad.tracks[34].vRel == -2.0

  # Case B: Out-of-lane py (abs(py) = 1.7 > 1.5, with matching xy = 1.7) must block relaxed dv/dd branches.
  pol_b = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad_b = _dummy_radar()
  rad_b.v_ego = 14.0
  rad_b.v_ego_hist.appendleft(14.0)
  rr_b = SimpleNamespace(points=[_make_point(35, 40.0, 1.7, -1.0, measured=True)])
  t_b_lock = {
    "slot": 12, "rtid": 782, "op_track_id": 35, "stage": "measured", "kin_age_ms": 15.0,
    "kin_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
    "dRel_m": 40.0, "yRel_m": 1.7, "vRel_mps": -1.0, "ax_mps2": -1.0,
  }
  pol_b.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"35": t_b_lock}, "targets": [t_b_lock]})
  pol_b.update_tracks(_make_sm(t0, frame=1), rr_b, rad_b)
  assert rad_b.tracks[35].xcp_active

  t_b_dv = dict(t_b_lock, kin_updated_ns=t0 + 50_000_000, vRel_mps=-6.0)
  pol_b.set_xcp_snapshot({"mono_ns": t0 + 50_000_000, "tracks_by_op_id": {"35": t_b_dv}, "targets": [t_b_dv]})
  pol_b.update_tracks(_make_sm(t0 + 50_000_000, frame=2), rr_b, rad_b)
  assert not rad_b.tracks[35].xcp_active


def test_xcp_20ms_kf_step_cap_scales_to_0_15_mps():
  t0 = 100_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 20.0
  rad.v_ego_hist.appendleft(20.0)

  t_init = {
    "slot": 15, "rtid": 501, "op_track_id": 22, "stage": "measured", "kin_age_ms": 10.0,
    "kin_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
    "dRel_m": 35.0, "yRel_m": 0.1, "vRel_mps": 0.0, "ax_mps2": 0.0,
  }
  rr = SimpleNamespace(points=[_make_point(22, 35.0, 0.1, 0.0, measured=True)])
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": t_init}, "targets": [t_init]})
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  assert rad.tracks[22].xcp_active

  # 20 ms later with a -2.0 m/s jump: max_neg_step must cap at 0.15 m/s (7.5 m/s^2), not 0.35 m/s.
  t_20ms = dict(t_init, kin_updated_ns=t0 + 20_000_000, vRel_mps=-2.0)
  pol.set_xcp_snapshot({"mono_ns": t0 + 20_000_000, "tracks_by_op_id": {"22": t_20ms}, "targets": [t_20ms]})
  pol.update_tracks(_make_sm(t0 + 20_000_000, frame=2), rr, rad)
  tr = rad.tracks[22]
  assert -0.10 < tr.kf.x[1][0] < 0.0
  assert tr.kf.x[0][0] > 19.95


def test_xcp_kf_skips_duplicate_poll_values_and_decays_on_200ms_flat_heartbeat():
  t0 = 110_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 20.0
  rad.v_ego_hist.appendleft(20.0)
  rr = SimpleNamespace(points=[_make_point(22, 35.0, 0.1, 0.0, measured=True)])

  # Part A (kin_changed_ns present): duplicate polls advance kin_updated_ns without stepping KF;
  # actual value change uses dt spanning the last kin_changed_ns.
  base_t = {
    "slot": 15, "rtid": 502, "op_track_id": 22, "stage": "measured", "kin_age_ms": 10.0,
    "kin_updated_ns": t0, "kin_changed_ns": t0, "lat_valid": True, "ghost": False,
    "flags": 0xE0C0, "age": 40, "dRel_m": 35.0, "yRel_m": 0.1, "vRel_mps": 0.0, "ax_mps2": 0.0,
  }
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": base_t}, "targets": [base_t]})
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)

  t_chg1 = t0 + 25_000_000
  chg1 = dict(base_t, kin_updated_ns=t_chg1, kin_changed_ns=t_chg1, vRel_mps=-0.15, ax_mps2=-3.0)
  pol.set_xcp_snapshot({"mono_ns": t_chg1, "tracks_by_op_id": {"22": chg1}, "targets": [chg1]})
  pol.update_tracks(_make_sm(t_chg1, frame=2), rr, rad)
  tr = rad.tracks[22]
  v_after_chg1, a_after_chg1 = tr.kf.x[0][0], tr.kf.x[1][0]
  assert a_after_chg1 < 0.0

  # +25 ms duplicate poll: kin_updated_ns advances, kin_changed_ns unchanged -> KF must hold exact state.
  t_dup = t0 + 50_000_000
  dup1 = dict(chg1, kin_updated_ns=t_dup)
  pol.set_xcp_snapshot({"mono_ns": t_dup, "tracks_by_op_id": {"22": dup1}, "targets": [dup1]})
  pol.update_tracks(_make_sm(t_dup, frame=3), rr, rad)
  assert tr.kf.x[0][0] == v_after_chg1
  assert tr.kf.x[1][0] == a_after_chg1

  # Next value change at +75 ms spans dt = 50 ms (from t_chg1) cleanly.
  t_chg2 = t0 + 75_000_000
  chg2 = dict(chg1, kin_updated_ns=t_chg2, kin_changed_ns=t_chg2, vRel_mps=-0.30, ax_mps2=-3.0)
  pol.set_xcp_snapshot({"mono_ns": t_chg2, "tracks_by_op_id": {"22": chg2}, "targets": [chg2]})
  pol.update_tracks(_make_sm(t_chg2, frame=4), rr, rad)
  assert tr.kf.x[1][0] < a_after_chg1

  # Part B (legacy payload without kin_changed_ns): build real -3.0 m/s^2 decel over 12 steps,
  # verify duplicate (dRel, vRel, ax) holds over < 200 ms, then flat heartbeat at >= 200 ms decays toward 0.
  pol_b = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad_b = _dummy_radar()
  rad_b.v_ego = 20.0
  rad_b.v_ego_hist.appendleft(20.0)
  leg0 = {
    "slot": 16, "rtid": 503, "op_track_id": 23, "stage": "measured", "kin_age_ms": 10.0,
    "kin_updated_ns": t0, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
    "dRel_m": 35.0, "yRel_m": 0.1, "vRel_mps": 0.0, "ax_mps2": 0.0,
  }
  rr_b = SimpleNamespace(points=[_make_point(23, 35.0, 0.1, 0.0, measured=True)])
  for step in range(13):
    ts_s = t0 + step * 50_000_000
    leg_s = dict(leg0, kin_updated_ns=ts_s, vRel_mps=round(-0.15 * step, 3), ax_mps2=-3.0)
    pol_b.set_xcp_snapshot({"mono_ns": ts_s, "tracks_by_op_id": {"23": leg_s}, "targets": [leg_s]})
    pol_b.update_tracks(_make_sm(ts_s, frame=step + 1), rr_b, rad_b)

  tr_b = rad_b.tracks[23]
  v_brake, a_brake = tr_b.kf.x[0][0], tr_b.kf.x[1][0]
  assert a_brake <= -2.0

  leg_dup = dict(leg_s, kin_updated_ns=ts_s + 50_000_000)
  pol_b.set_xcp_snapshot({"mono_ns": ts_s + 50_000_000, "tracks_by_op_id": {"23": leg_dup}, "targets": [leg_dup]})
  pol_b.update_tracks(_make_sm(ts_s + 50_000_000, frame=14), rr_b, rad_b)
  assert tr_b.kf.x[0][0] == v_brake
  assert tr_b.kf.x[1][0] == a_brake

  leg_flat = dict(leg_s, kin_updated_ns=ts_s + 200_000_000)
  pol_b.set_xcp_snapshot({"mono_ns": ts_s + 200_000_000, "tracks_by_op_id": {"23": leg_flat}, "targets": [leg_flat]})
  pol_b.update_tracks(_make_sm(ts_s + 200_000_000, frame=15), rr_b, rad_b)
  assert tr_b.kf.x[1][0] > a_brake


def test_xcp_handoff_onto_flat_slot_does_not_heartbeat_next_cycle(monkeypatch):
  # Handoff onto a slot whose kin_changed_ns is 500 ms old: the next poll (+50 ms, same values) must hold, not step.
  # C2's R1 freshness gate would unpair the 500 ms-old velocity read; this test pins the old R1 default off
  monkeypatch.setattr(radar_mod, "XCP_R1_FRESH_ONLY", False)
  t0 = 120_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 20.0
  rad.v_ego_hist.appendleft(20.0)
  rr = SimpleNamespace(points=[_make_point(24, 30.0, 0.1, -1.0, measured=True)])
  m = {
    "slot": 17, "rtid": 504, "op_track_id": 24, "stage": "measured", "kin_age_ms": 10.0,
    "kin_updated_ns": t0, "kin_changed_ns": t0 - 500_000_000, "lat_valid": True, "ghost": False,
    "flags": 0xE0C0, "age": 40, "dRel_m": 30.0, "yRel_m": 0.1, "vRel_mps": -1.0, "ax_mps2": -2.0,
  }
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"24": m}, "targets": [m]})
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  tr = rad.tracks[24]
  assert tr.xcp_last_kin_ts_ns == t0
  state = (tr.kf.x[0][0], tr.kf.x[1][0])

  m2 = dict(m, kin_updated_ns=t0 + 50_000_000)
  pol.set_xcp_snapshot({"mono_ns": t0 + 50_000_000, "tracks_by_op_id": {"24": m2}, "targets": [m2]})
  pol.update_tracks(_make_sm(t0 + 50_000_000, frame=2), rr, rad)
  assert (tr.kf.x[0][0], tr.kf.x[1][0]) == state
  assert tr.xcp_last_kin_ts_ns == t0


# ================= revised-assist prototype rules (R1-R6), each behind its own variant flag =================

def test_c2_defaults_are_live():
  # C2 is the behavior of the assist switch: pin the live defaults (flag-for-flag equal to replay
  # variant C2, proto/replay_variants.py:40) so a future edit cannot silently turn a rule back off
  assert radar_mod.XCP_R1_FRESH_ONLY is True
  assert radar_mod.XCP_R2_CLUSTER_GATE is True
  assert radar_mod.XCP_R2_FAR_CLUSTER is True
  assert radar_mod.XCP_R3_HOLD is True
  assert radar_mod.XCP_R3_CAP_OFF is True
  assert radar_mod.XCP_R4_OFF_FALLBACK is True


def _target(slot=5, rtid=10, op=22, x=30.0, y=0.1, vx=-5.0, ax=-2.0, kin_age=20.0, kin_upd=0, kin_chg=0,
            stage="measured", ghost=False, age=40):
  return {"slot": slot, "rtid": rtid, "op_track_id": op, "stage": stage, "kin_age_ms": kin_age,
          "kin_updated_ns": kin_upd, "kin_changed_ns": kin_chg, "lat_valid": True, "ghost": ghost,
          "flags": 0xE0C0, "age": age, "dRel_m": x, "yRel_m": y, "vRel_mps": vx, "ax_mps2": ax,
          "trust_accel": True}


def test_r1_fresh_velocity_dictates_speed(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R1_FRESH_ONLY", True)
  t0 = 200_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -2.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  # a fresh velocity read (kin_changed_ns == now) dictates the speed
  now = t0 + 50_000_000
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": _target(vx=-5.0, kin_upd=now, kin_chg=now)},
                        "targets": [_target(vx=-5.0, kin_upd=now, kin_chg=now)]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  assert rad.tracks[22].vRel == -5.0


def test_r1_stale_velocity_does_not_dictate_speed(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R1_FRESH_ONLY", True)
  t0 = 210_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -2.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  # the poll is fresh (kin_age 20 ms) but the velocity read is 500 ms old (coasting): no speed dictation
  now = t0 + 500_000_000
  tgt = _target(vx=-5.0, kin_upd=now, kin_chg=now - 500_000_000)
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  assert rad.tracks[22].vRel == -2.0  # camera value kept
  assert not rad.tracks[22].xcp_speed_applied


def test_r1_one_missed_kin_tick_keeps_the_pairing(monkeypatch):
  # kin_changed_ns ticks ~10 Hz; one missed tick reads ~0.21 s. That must not unpair the lead (R1 limit 0.3 s).
  monkeypatch.setattr(radar_mod, "XCP_R1_FRESH_ONLY", True)
  t0 = 215_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -2.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  now = t0 + 50_000_000
  tgt = _target(vx=-5.0, kin_upd=now, kin_chg=now - 210_000_000)
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  assert rad.tracks[22].vRel == -5.0
  assert rad.tracks[22].xcp_speed_applied


def test_r2_near_cluster_accepted_and_far_rejected_without_flag(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R2_CLUSTER_GATE", True)
  monkeypatch.setattr(radar_mod, "XCP_R2_FAR_CLUSTER", False)
  t0 = 220_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # near cluster: X - d_cam = +1.0 m (in [-2, 3 + 0.03*28]) -> accepted
  rr = SimpleNamespace(points=[_make_point(22, 28.0, 0.1, -2.0, measured=True)])
  tgt_near = _target(x=29.0, y=0.1, vx=-2.5, kin_upd=t0, kin_chg=t0)
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": tgt_near}, "targets": [tgt_near]})
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  assert rad.tracks[22].xcp_active and rad.tracks[22].vRel == -2.5
  # far cluster (X - d_cam = +8 m) is rejected while the far flag is off (and the policy-off gate rejects it too:
  # a rejected R2 falls back to exactly the policy-off gate)
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  tgt_far = _target(x=36.0, y=0.1, vx=-2.5, kin_upd=t0, kin_chg=t0)
  pol2.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": tgt_far}, "targets": [tgt_far]})
  pol2.update_tracks(_make_sm(t0, frame=1), rr, rad2)
  assert not rad2.tracks[22].xcp_active and rad2.tracks[22].vRel == -2.0


def test_r2_far_cluster_needs_speed_agreement(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R2_CLUSTER_GATE", True)
  monkeypatch.setattr(radar_mod, "XCP_R2_FAR_CLUSTER", True)
  t0 = 230_000_000_000
  rr = SimpleNamespace(points=[_make_point(22, 28.0, 0.1, -2.0, measured=True)])
  # far cluster with |Vx - v_ref| = 0.5 <= 2.0 -> accepted
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  tgt_ok = _target(x=33.0, y=0.1, vx=-2.5, kin_upd=t0, kin_chg=t0)  # d_cam 28, X-d = +5, v_ref -2.0
  pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": tgt_ok}, "targets": [tgt_ok]})
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  assert rad.tracks[22].xcp_active and rad.tracks[22].vRel == -2.5
  # far cluster with |Vx - v_ref| = 5.0 > 2.0 -> rejected
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  tgt_bad = _target(x=33.0, y=0.1, vx=3.0, kin_upd=t0, kin_chg=t0)
  pol2.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": tgt_bad}, "targets": [tgt_bad]})
  pol2.update_tracks(_make_sm(t0, frame=1), rr, rad2)
  assert not rad2.tracks[22].xcp_active and rad2.tracks[22].vRel == -2.0


def test_r3_holds_last_radar_speed_then_ramps_to_fallback(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", True)
  t0 = 240_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -4.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  now = t0 + 50_000_000
  tgt = _target(vx=-5.0, kin_upd=now, kin_chg=now)
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  assert rad.tracks[22].vRel == -5.0
  pol.set_xcp_snapshot(None)
  # for the 0.5 s hold the last radar ground speed is kept
  for step in range(3, 14):
    ts = t0 + step * 50_000_000
    pol.update_tracks(_make_sm(ts, frame=step + 1), rr, rad)
    assert rad.tracks[22].vRel == -5.0
  # after the hold it ramps toward the camera fallback and reaches it by 1.0 s
  for step in range(14, 24):
    ts = t0 + step * 50_000_000
    pol.update_tracks(_make_sm(ts, frame=step + 1), rr, rad)
  assert rad.tracks[22].vRel == -4.0


def test_r3_new_pairing_during_hold_takes_over_at_once(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", True)
  t0 = 250_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -4.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  now = t0 + 50_000_000
  tgt = _target(vx=-5.0, kin_upd=now, kin_chg=now)
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  pol.set_xcp_snapshot(None)
  ts = t0 + 100_000_000
  pol.update_tracks(_make_sm(ts, frame=3), rr, rad)
  assert rad.tracks[22].vRel == -5.0  # in the hold
  # a new pairing inside the hold takes over at once
  ts2 = t0 + 150_000_000
  tgt2 = _target(vx=-6.0, kin_upd=ts2, kin_chg=ts2)
  pol.set_xcp_snapshot({"mono_ns": ts2, "tracks_by_op_id": {"22": tgt2}, "targets": [tgt2]})
  pol.update_tracks(_make_sm(ts2, frame=4), rr, rad)
  assert rad.tracks[22].vRel == -6.0


def test_r4_unpaired_publishes_assist_off_value(monkeypatch):
  # With a confident camera lead reading the lead much slower, CameraSlowBound lowers the off value.
  # R4 makes the unpaired on-run publish that same lowered value instead of the raw camera vRel.
  monkeypatch.setattr(radar_mod, "XCP_R4_OFF_FALLBACK", True)
  t0 = 260_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 40.0, 0.1, -2.0, measured=True)])
  # a confident model lead at the track's range reading it 4 m/s slower
  lead = SimpleNamespace(x=[41.5], y=[0.0], v=[14.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.95)
  mv = SimpleNamespace(leadsV3=[lead, SimpleNamespace(x=[200.0], y=[0.0], v=[20.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.0)],
                       velocity=SimpleNamespace(x=[20.0]))

  class SM(dict):
    def __init__(self, mono):
      super().__init__({"carState": SimpleNamespace(vEgo=20.0, standstill=False), "modelV2": mv})
      self.recv_frame = {"radarTracks": 1, "carState": 1, "modelV2": 1}
      self.logMonoTime = {"radarTracks": mono, "modelV2": mono}

  for step in range(30):
    ts = t0 + step * 50_000_000
    rad.lead_prob_filters[0].x = 0.95  # a confident model lead (the replay harness primes this before leads())
    pol.update_tracks(SM(ts), rr, rad)
    out = pol.leads(SM(ts), rad, 20.0)
  # the off path (and R4's shadow) lowers the vRel below the raw camera -2.0
  assert out[0]["vRel"] < -2.0
  assert rad.tracks[22].xcp_publishing_fallback
  # and the published value is the shadow's (assist-off) value, not the raw camera vRel
  shadow = pol._shadow_published[0]
  assert shadow is not None
  assert out[0]["vRel"] == shadow["vRel"]


def test_all_variant_flags_off_is_bit_identical_to_current_assist(monkeypatch):
  # with every variant flag off the on-run must match the unmodified assist (the V0 baseline)
  for flag in ("XCP_R1_FRESH_ONLY", "XCP_R2_CLUSTER_GATE", "XCP_R2_FAR_CLUSTER", "XCP_R3_HOLD",
               "XCP_R4_OFF_FALLBACK"):
    monkeypatch.setattr(radar_mod, flag, False)
  t0 = 300_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 30.0, 0.1, -3.0, measured=True)])
  pol.update_tracks(_make_sm(t0, frame=1), rr, rad)
  now = t0 + 50_000_000
  tgt = _target(vx=-5.0, kin_upd=now, kin_chg=now)
  pol.set_xcp_snapshot({"mono_ns": now, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
  pol.update_tracks(_make_sm(now, frame=2), rr, rad)
  tr = rad.tracks[22]
  # the current assist's exact behavior: speed applied, no hold/fallback state engaged
  assert tr.xcp_active and tr.vRel == -5.0
  assert tr.xcp_speed_applied and not tr.xcp_publishing_fallback
  assert tr.xcp_hold_age == -1.0


def _cap_sm_factory(mono_ns, model_v):
  lead = SimpleNamespace(x=[41.5], y=[0.0], v=[model_v], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.95)
  mv = SimpleNamespace(leadsV3=[lead, SimpleNamespace(x=[200.0], y=[0.0], v=[20.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.0)],
                       velocity=SimpleNamespace(x=[20.0]))

  class SM(dict):
    def __init__(self):
      super().__init__({"carState": SimpleNamespace(vEgo=20.0, standstill=False), "modelV2": mv})
      self.recv_frame = {"radarTracks": 1, "carState": 1, "modelV2": 1}
      self.logMonoTime = {"radarTracks": mono_ns, "modelV2": mono_ns}
  return SM()


def test_r3_cap_off_applies_more_closing_off_value(monkeypatch):
  # R3 + R4 + CAP_OFF: the camera reads the lead closing 2 m/s FASTER than the held radar speed;
  # the assist-off value is more closing, so the cap lets it through during the hold.
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", True)
  monkeypatch.setattr(radar_mod, "XCP_R4_OFF_FALLBACK", True)
  monkeypatch.setattr(radar_mod, "XCP_R3_CAP_OFF", True)
  # isolate the cap from upstream's near-newborn bound: this 1.5 s old track disagrees with vision (-7 vs -5), which
  # NEAR_NEWBORN_BOUND (C-016) bounds toward vision on young tracks after every other stage
  monkeypatch.setattr(radar_mod, "NEAR_NEWBORN_BOUND", False)
  t0 = 360_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 40.0, 0.1, -7.0, measured=True)])
  for step in range(30):
    ts = t0 + step * 50_000_000
    rad.lead_prob_filters[0].x = 0.95  # a confident model lead (the replay harness primes this)
    pol.update_tracks(_cap_sm_factory(ts, 15.0), rr, rad)
    pol.leads(_cap_sm_factory(ts, 15.0), rad, 20.0)
  # pair: the radar reads the lead closing at 5.0 (the model agrees: v=15.0, ego 20.0)
  ts = t0 + 30 * 50_000_000
  pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": _target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)},
                        "targets": [_target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)]})
  rad.lead_prob_filters[0].x = 0.95
  pol.update_tracks(_cap_sm_factory(ts, 15.0), rr, rad)
  assert rad.tracks[22].vRel == -5.0
  # drop the pairing: the R3 hold keeps -5.0, but the off value (camera -7.0) is more closing
  ts2 = t0 + 31 * 50_000_000
  pol.set_xcp_snapshot(None)
  rad.lead_prob_filters[0].x = 0.95
  pol.update_tracks(_cap_sm_factory(ts2, 15.0), rr, rad)
  assert rad.tracks[22].xcp_hold_age >= 0.0  # in the hold
  out = pol.leads(_cap_sm_factory(ts2, 15.0), rad, 20.0)
  shadow = pol._shadow_published[0]
  assert shadow is not None
  assert out[0]["vRel"] == shadow["vRel"]  # the cap took the off value
  assert out[0]["vRel"] < -5.0
  # without the cap the hold value would be published
  monkeypatch.setattr(radar_mod, "XCP_R3_CAP_OFF", False)
  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  for step in range(30):
    ts = t0 + step * 50_000_000
    rad2.lead_prob_filters[0].x = 0.95
    pol2.update_tracks(_cap_sm_factory(ts, 15.0), rr, rad2)
    pol2.leads(_cap_sm_factory(ts, 15.0), rad2, 20.0)
  pol2.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": _target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)},
                         "targets": [_target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)]})
  rad2.lead_prob_filters[0].x = 0.95
  pol2.update_tracks(_cap_sm_factory(ts, 15.0), rr, rad2)
  pol2.set_xcp_snapshot(None)
  rad2.lead_prob_filters[0].x = 0.95
  pol2.update_tracks(_cap_sm_factory(ts2, 15.0), rr, rad2)
  out2 = pol2.leads(_cap_sm_factory(ts2, 15.0), rad2, 20.0)
  assert abs(out2[0]["vRel"] - (-5.0)) < 1e-6  # the hold, uncapped


def test_r3_cap_off_keeps_hold_when_off_is_higher(monkeypatch):
  # the camera reads the lead closing SLOWER than the held radar speed: the off value is higher
  # (less closing), so the cap keeps the hold.
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", True)
  monkeypatch.setattr(radar_mod, "XCP_R4_OFF_FALLBACK", True)
  monkeypatch.setattr(radar_mod, "XCP_R3_CAP_OFF", True)
  t0 = 370_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rr = SimpleNamespace(points=[_make_point(22, 40.0, 0.1, -2.0, measured=True)])
  for step in range(30):
    ts = t0 + step * 50_000_000
    rad.lead_prob_filters[0].x = 0.95
    pol.update_tracks(_cap_sm_factory(ts, 18.0), rr, rad)
    pol.leads(_cap_sm_factory(ts, 18.0), rad, 20.0)
  ts = t0 + 30 * 50_000_000
  pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": _target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)},
                        "targets": [_target(x=40.0, vx=-5.0, kin_upd=ts, kin_chg=ts)]})
  rad.lead_prob_filters[0].x = 0.95
  pol.update_tracks(_cap_sm_factory(ts, 18.0), rr, rad)
  assert rad.tracks[22].vRel == -5.0
  ts2 = t0 + 31 * 50_000_000
  pol.set_xcp_snapshot(None)
  rad.lead_prob_filters[0].x = 0.95
  pol.update_tracks(_cap_sm_factory(ts2, 18.0), rr, rad)
  out = pol.leads(_cap_sm_factory(ts2, 18.0), rad, 20.0)
  assert abs(out[0]["vRel"] - (-5.0)) < 1e-6  # the hold is kept (off value -2.0 is less closing)


def _hold_sm(mono_ns, *, lead_x=41.5, lead_y=0.0, lead_v=15.0, lead_prob=0.95, lead_ystd=1.0,
             lead2_x=200.0, lead2_prob=0.0, position_y=None, standstill=False, frame=1):
  """sm for the lead-hold tests: a model lead plus the planned path (x measured from the camera, model y
  is the negative of yRel). position_y: None = a straight path, a callable = model y as a function of x,
  False = no position attribute on modelV2 at all. lead_prob/lead2_prob are the RAW model probs (the
  filtered value is set on the radar by _hold_cycle)."""
  if position_y is False:
    position = None
  else:
    xs = [10.0 * i for i in range(11)]
    ys = [(float(position_y(x)) if position_y is not None else 0.0) for x in xs]
    position = SimpleNamespace(x=xs, y=ys)
  lead = SimpleNamespace(x=[lead_x], y=[lead_y], v=[lead_v], a=[0.0], xStd=[1.0], yStd=[lead_ystd],
                         vStd=[1.0], prob=lead_prob)
  lead2 = SimpleNamespace(x=[lead2_x], y=[0.0], v=[20.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0],
                          prob=lead2_prob)
  mv = SimpleNamespace(leadsV3=[lead, lead2], velocity=SimpleNamespace(x=[20.0]), position=position)

  class SM(dict):
    def __init__(self):
      super().__init__({"carState": SimpleNamespace(vEgo=20.0, aEgo=0.0, standstill=standstill), "modelV2": mv})
      self.recv_frame = {"radarTracks": frame, "carState": frame, "modelV2": frame}
      self.logMonoTime = {"radarTracks": mono_ns, "modelV2": mono_ns}
  return SM()


def _hold_cycle(pol, rad, ts, frame, *, points, lead_prob, lead_x=41.5, lead_v=15.0, lead_ystd=1.0,
                position_y=None, raw_prob=None, lead2_x=200.0, lead2_prob=0.0):
  # one 20 Hz cycle: update the tracks, set the filtered model-lead prob, publish the leads.
  # raw_prob (default = lead_prob) is the RAW model-lead prob the early-confirm vision tag reads.
  sm = _hold_sm(ts, lead_x=lead_x, lead_v=lead_v, lead_ystd=lead_ystd, position_y=position_y, frame=frame,
                lead_prob=lead_prob if raw_prob is None else raw_prob, lead2_x=lead2_x, lead2_prob=lead2_prob)
  rr = SimpleNamespace(points=points)
  pol.update_tracks(sm, rr, rad)
  rad.lead_prob_filters[0].x = lead_prob
  return pol.leads(sm, rad, 20.0)


def test_lead_hold_keeps_in_lane_list_lead_after_prob_drop():
  t0 = 400_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(6):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95)
    assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
    assert not pol.lead_hold_active
  # the vision gate drops the lead (filtered prob below the threshold); the same track continues in lane:
  # leadOne stays a list track for up to 2.0 s
  for k in range(6, 47):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0)
    assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
    assert pol.lead_hold_active
    assert abs(pol.lead_hold_age_s - (k - 6) * 0.05) < 1e-9


def test_lead_hold_releases_after_two_seconds_and_waits_for_base_lead(monkeypatch):
  # this test pins the HOLD's release/restart semantics; with the tag present the early confirm would
  # keep the lead after the hold releases, so the early rule is pinned off here
  monkeypatch.setattr(radar_mod, "LEAD_EARLY_ENABLED", False)
  t0 = 410_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(6):
    _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95)
  for k in range(6, 47):  # the hold: age 0 .. 2.0 s
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0)
    assert out[0]["present"] and pol.lead_hold_active
  out = _hold_cycle(pol, rad, t0 + 47 * 50_000_000, 48, points=pt, lead_prob=0.0)  # first cycle after 2.0 s
  assert not out[0]["present"] and not pol.lead_hold_active
  out = _hold_cycle(pol, rad, t0 + 48 * 50_000_000, 49, points=pt, lead_prob=0.0)  # no restart without a base lead
  assert not out[0]["present"] and not pol.lead_hold_active
  out = _hold_cycle(pol, rad, t0 + 49 * 50_000_000, 50, points=pt, lead_prob=0.95)  # a base lead returns
  assert out[0]["present"] and out[0]["radar"]
  out = _hold_cycle(pol, rad, t0 + 50 * 50_000_000, 51, points=pt, lead_prob=0.0)  # the next drop can hold again
  assert out[0]["present"] and pol.lead_hold_active


def test_lead_hold_releases_when_track_drifts_out_of_lane():
  t0 = 420_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 1.3, -7.0, measured=True)]  # yRel 1.3 m against a straight path: >= 1.2 m
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95, lead_ystd=2.5)
    assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0, lead_ystd=2.5)
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_rejects_reused_id_with_range_jump():
  t0 = 430_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95)
    assert out[0]["present"] and out[0]["radar"]
  # same id, range jumped 20 m (the gate is max(2.5, 0.06 * 40.0) = 2.5 m): a reused id, not the same target
  pt_far = [_make_point(22, 60.0, 0.1, -7.0, measured=True)]
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt_far, lead_prob=0.0)
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_never_holds_a_vision_only_lead():
  t0 = 440_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(3):  # no tracks at all: the published leadOne is vision-only
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=[], lead_prob=0.95)
    assert out[0]["present"] and not out[0]["radar"]
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0)  # the track exists now
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_releases_when_track_disappears():
  t0 = 450_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95)
    assert out[0]["present"] and out[0]["radar"]
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=[], lead_prob=0.0)  # the point is gone: track pruned
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_never_holds_below_min_v_ego():
  t0 = 460_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95)
    assert out[0]["present"] and out[0]["radar"]
  rad.v_ego = 2.0
  rad.v_ego_hist.appendleft(2.0)
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0)
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_never_holds_without_a_model_path():
  t0 = 470_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95, position_y=False)
    assert out[0]["present"] and out[0]["radar"]
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0, position_y=False)
  assert not out[0]["present"] and not pol.lead_hold_active


def test_lead_hold_is_inert_with_the_assist_switch_off():
  t0 = 480_000_000_000
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  pol_off = BoschALeadPolicy(xcp_assist=False, xcp_path=None)
  rad_off = _dummy_radar()
  for k in range(9):
    out = _hold_cycle(pol_off, rad_off, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95 if k < 6 else 0.0)
    if k < 6:
      assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
      assert out[0]["dRel"] == 40.0 and out[0]["vRel"] == -7.0
    else:
      # no hold: exactly the base result (the unmodified policy output)
      assert out[0] == {"present": False}
      assert not pol_off.lead_hold_active and pol_off.lead_hold_age_s == 0.0


def test_lead_hold_is_inert_with_leads_disabled(monkeypatch):
  monkeypatch.setattr(radar_mod, "LEAD_HOLD_ENABLED", False)
  # this test pins the round-1 flag; with the tag present the early confirm would publish the lead
  monkeypatch.setattr(radar_mod, "LEAD_EARLY_ENABLED", False)
  t0 = 490_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(9):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95 if k < 6 else 0.0)
    if k < 6:
      assert out[0]["present"] and out[0]["radar"]
    else:
      assert out[0] == {"present": False}
      assert not pol.lead_hold_active and pol.lead_hold_age_s == 0.0


def test_lead_hold_lane_test_sign():
  # a track at yRel = +2.0 m with a straight path is out of lane; with a path that bends 2.0 m to the
  # LEFT at that range (model y = -2.0, yRel = -model y) it is in lane
  t0 = 500_000_000_000
  pt = [_make_point(22, 40.0, 2.0, -7.0, measured=True)]

  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  for k in range(3):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95, lead_ystd=2.5)
    assert out[0]["present"] and out[0]["radar"]
  out = _hold_cycle(pol, rad, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0, lead_ystd=2.5)
  assert not out[0]["present"] and not pol.lead_hold_active  # straight path: offset 2.0 m >= 1.2 m

  def left_bend(x):
    if x <= 30.0:
      return 0.0
    if x >= 40.0:
      return -2.0
    return -2.0 * (x - 30.0) / 10.0

  pol2 = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad2 = _dummy_radar()
  for k in range(3):
    out = _hold_cycle(pol2, rad2, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95, lead_ystd=2.5,
                      position_y=left_bend)
    assert out[0]["present"] and out[0]["radar"]
  out = _hold_cycle(pol2, rad2, t0 + 3 * 50_000_000, 4, points=pt, lead_prob=0.0, lead_ystd=2.5,
                    position_y=left_bend)
  assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22 and pol2.lead_hold_active


# ================= early confirm: publish the nearest persistent in-lane list track when a vision lead tags it =================

def test_lead_early_fires_after_half_second_with_tag():
  t0 = 600_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  # no base lead (filtered prob 0.0), a slot-0 vision lead at RAW prob 0.25 near the track (41.5 - 1.52 = 39.98)
  for k in range(10):  # elapsed 0 .. 0.45 s: not yet the 0.5 s persistence
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False} and not pol.lead_early_active
  out = _hold_cycle(pol, rad, t0 + 10 * 50_000_000, 11, points=pt, lead_prob=0.0, raw_prob=0.25)  # 0.5 s
  assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22 and pol.lead_early_active


def test_lead_early_does_not_fire_below_vision_prob():
  t0 = 610_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(12):  # RAW prob 0.19 <= 0.20: the vision tag never applies
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.19)
    assert out[0] == {"present": False} and not pol.lead_early_active


def test_lead_early_does_not_fire_when_vision_lead_is_far():
  t0 = 620_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  # vision lead 9.98 m from the track, the tag gate is max(5.0, 0.15 * 40.0) = 6.0 m
  for k in range(12):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25, lead_x=51.5)
    assert out[0] == {"present": False} and not pol.lead_early_active


def test_lead_early_fires_on_a_slot_one_vision_lead():
  t0 = 630_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  # slot 0 has no lead; slot 1 tags the track (RAW prob 0.30 near it)
  for k in range(11):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.0,
                      lead2_x=41.5, lead2_prob=0.30)
    if k < 10:
      assert out[0] == {"present": False} and not pol.lead_early_active
  assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22 and pol.lead_early_active


def test_lead_early_position_jump_restarts_the_clock():
  t0 = 640_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(9):  # 0 .. 0.40 s at 40.0 m: no fire before 0.5 s
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False} and not pol.lead_early_active
  pt_far = [_make_point(22, 60.0, 0.1, -7.0, measured=True)]  # the tag follows the track to 60.0 m
  for k in range(9, 19):  # the run restarts at the jump; 0 .. 0.45 s at 60.0 m: still no fire
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt_far, lead_prob=0.0, raw_prob=0.25, lead_x=61.5)
    assert out[0] == {"present": False} and not pol.lead_early_active
  out = _hold_cycle(pol, rad, t0 + 19 * 50_000_000, 20, points=pt_far, lead_prob=0.0, raw_prob=0.25, lead_x=61.5)
  assert out[0]["present"] and out[0]["radarTrackId"] == 22 and pol.lead_early_active  # 0.5 s after the restart


def test_lead_early_does_not_fire_outside_the_lane():
  t0 = 650_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  # yRel 1.3 m against a straight path at 100.0 m: the lane gate is 1.2 m (LEAD_EARLY_LANE_SLOPE = 0,
  # the same gate as the hold), so 1.3 m is outside it
  pt = [_make_point(22, 100.0, 1.3, -7.0, measured=True)]
  for k in range(12):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False} and not pol.lead_early_active


def test_lead_early_does_not_fire_below_min_v_ego():
  t0 = 660_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 2.5
  rad.v_ego_hist.appendleft(2.5)
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(12):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False} and not pol.lead_early_active


def test_lead_early_does_not_fire_without_a_model_path():
  t0 = 670_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(12):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25,
                      position_y=False)
    assert out[0] == {"present": False} and not pol.lead_early_active


def test_lead_early_does_not_override_a_present_base_lead():
  t0 = 680_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(12):  # base lead present: the rule tracks the candidate but never publishes
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.95, raw_prob=0.95)
    assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
    assert not pol.lead_early_active


def test_lead_early_tag_loss_is_kept_by_the_hold():
  t0 = 690_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(11):  # the tag is on; the early confirm fires at 0.5 s
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
  assert out[0]["present"] and pol.lead_early_active
  # the tag is lost (RAW prob 0.05): the published leadOne is a list track, so the round-1 hold keeps it
  # for its own 2.0 s (this hold episode starts at cycle 11, the first cycle without a base lead after
  # the released episode of cycles 0..10)
  for k in range(11, 52):
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.05)
    assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
    assert pol.lead_hold_active and not pol.lead_early_active
  out = _hold_cycle(pol, rad, t0 + 52 * 50_000_000, 53, points=pt, lead_prob=0.0, raw_prob=0.05)  # 2.05 s, no tag
  assert not out[0]["present"] and not pol.lead_hold_active and not pol.lead_early_active


def test_lead_early_is_inert_with_the_assist_switch_off():
  t0 = 700_000_000_000
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  pol_off = BoschALeadPolicy(xcp_assist=False, xcp_path=None)
  rad_off = _dummy_radar()
  for k in range(12):
    out = _hold_cycle(pol_off, rad_off, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False}
    assert not pol_off.lead_early_active and not pol_off.lead_hold_active


def test_lead_early_is_inert_when_disabled(monkeypatch):
  monkeypatch.setattr(radar_mod, "LEAD_EARLY_ENABLED", False)
  t0 = 710_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  pt = [_make_point(22, 40.0, 0.1, -7.0, measured=True)]
  for k in range(12):  # switch on, rule off: exactly the round-1 behavior (no list lead published, no hold)
    out = _hold_cycle(pol, rad, t0 + k * 50_000_000, k + 1, points=pt, lead_prob=0.0, raw_prob=0.25)
    assert out[0] == {"present": False}
    assert not pol.lead_early_active and not pol.lead_hold_active


# ================= cnt parity: the assist may change speed, never the existence counter (cnt) =================

def _parity_cycle(pol, rad, ts, frame, points, snap):
  # one 20 Hz cycle: set the snapshot (None = no target) and update the tracks.
  if snap is None:
    pol.set_xcp_snapshot(None)
  else:
    pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": snap}, "targets": [snap]})
  pol.update_tracks(_make_sm(ts, frame=frame), SimpleNamespace(points=points), rad)


def test_track_cnt_matches_the_off_policy_cycle_by_cycle(monkeypatch):
  # The same camera points drive an off track and an on track through never-paired, paired-fresh
  # (handoff), paired-new-kin, paired-no-new-kin, R1-stale and R3 hold/ramp and fallback cycles:
  # the cnt must be identical after every cycle (the low-speed override keys on it).
  monkeypatch.setattr(radar_mod, "XCP_R1_FRESH_ONLY", True)
  monkeypatch.setattr(radar_mod, "XCP_R3_HOLD", True)
  t0 = 900_000_000_000
  pol_on = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  pol_off = BoschALeadPolicy(xcp_assist=False, xcp_path=None)
  rad_on = _dummy_radar()
  rad_off = _dummy_radar()
  pt = [_make_point(22, 8.0, 0.2, -3.0, measured=True)]
  pt_unmeas = [_make_point(22, 8.0, 0.2, -3.0, measured=False)]
  for k in range(28):
    ts = t0 + k * 50_000_000
    if k <= 1:  # never paired: the camera fallback
      snap = None
    elif k <= 3:  # k=2 handoff (fresh), k=3 a new kinematic sample
      snap = _target(x=9.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=ts)
    elif k in (4, 5):  # paired, no new kinematic sample (same kin_changed_ns as k=3)
      snap = _target(x=9.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=t0 + 3 * 50_000_000)
    elif k == 6:  # the velocity read is 500 ms old: R1-stale, pairing drops, the R3 hold starts
      snap = _target(x=9.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=ts - 500_000_000)
    else:  # no target: the R3 hold/ramp, then the fallback once it expires
      snap = None
    points = pt_unmeas if k in (8, 16) else pt  # two unmeasured cycles: cnt must not advance on either side
    _parity_cycle(pol_on, rad_on, ts, k + 1, points, snap)
    _parity_cycle(pol_off, rad_off, ts, k + 1, points, snap)
    assert rad_on.tracks[22].cnt == rad_off.tracks[22].cnt
    if k == 2:
      assert rad_on.tracks[22].xcp_active  # the handoff paired the track
    if 6 <= k <= 24:
      assert not rad_on.tracks[22].xcp_active and 0.0 <= rad_on.tracks[22].xcp_hold_age < 1.0
    if k == 25:  # the hold (0.5 s) plus the ramp (0.5 s) are done
      assert abs(rad_on.tracks[22].xcp_hold_age - 1.0) < 1e-9
    if k >= 26:
      assert rad_on.tracks[22].xcp_publishing_fallback and rad_on.tracks[22].xcp_hold_age == -1.0
  assert rad_off.tracks[22].cnt == 26  # 28 cycles minus the two unmeasured ones


def test_low_speed_override_picks_the_same_track_on_and_off():
  # v_ego 3.0 m/s (< V_EGO_STATIONARY 4.0), a track 6.0 m ahead with |yRel| < 1.0: the low-speed
  # override must pick it in the same cycle on and off. Before the cnt fix the on path froze cnt at
  # 2 in the handoff/no-new-kin/R3-hold branches, so it never fired while off published from k=2.
  t0 = 1_000_000_000_000
  cnts = {False: [], True: []}
  for xcp_assist in (False, True):
    pol = BoschALeadPolicy(xcp_assist=xcp_assist, xcp_path=None)
    rad = _dummy_radar()
    rad.v_ego = 3.0
    rad.v_ego_hist.appendleft(3.0)
    pt = [_make_point(22, 6.0, 0.2, -3.0, measured=True)]
    for k in range(8):
      ts = t0 + k * 50_000_000
      tgt = None
      if k == 2:  # paired fresh: handoff
        tgt = _target(x=7.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=ts)
      elif k in (3, 4):  # paired, no new kinematic sample (same kin_changed_ns as k=2)
        tgt = _target(x=7.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=t0 + 2 * 50_000_000)
      elif k == 5:  # R1-stale: pairing drops, the R3 hold starts
        tgt = _target(x=7.0, y=0.2, vx=-5.0, kin_upd=ts, kin_chg=ts - 500_000_000)
      else:  # k in (6, 7): no target, the R3 hold continues
        tgt = None
      if tgt is not None:
        pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
      else:
        pol.set_xcp_snapshot(None)
      out = _hold_cycle(pol, rad, ts, k + 1, points=pt, lead_prob=0.0, raw_prob=0.0)
      cnts[xcp_assist].append(rad.tracks[22].cnt)
      if k <= 1:
        assert out[0] == {"present": False}  # cnt < 3: not sane yet
      else:
        assert out[0]["present"] and out[0]["radar"] and out[0]["radarTrackId"] == 22
  assert cnts[True] == cnts[False]


# --- lead tweaks 2026-12-12 (XCP_LEAD_TWEAKS): T1 low-side speed gate, T2 list release / follow / ground cap / floor ---
def _tw_snap(ts, x, vx):
  tgt = _target(x=x, vx=vx, kin_upd=ts, kin_chg=ts)
  return {"mono_ns": ts, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]}


def _tw_cycle(pol, rad, ts, frame, d, v_list, x, vx, measured=True):
  pol.set_xcp_snapshot(_tw_snap(ts, x, vx))
  pol.update_tracks(_make_sm(ts, frame=frame), SimpleNamespace(points=[_make_point(22, d, 0.1, v_list, measured=measured)]), rad)
  return rad.tracks[22]


def test_lead_tweaks_defaults_are_the_replayed_values():
  # replay variant C6_D70 (radar-tracks/work/bm1211/replay, 2026-12-12)
  assert radar_mod.XCP_LOW_SIDE_MAX_DV_MPS == 6.0 and radar_mod.XCP_LOW_SIDE_MAX_D_M == 70.0
  assert radar_mod.XCP_LEAD_SPEED_FLOOR is True
  assert radar_mod.XCP_LOW_SIDE_MODEL_MAX_DV_MPS == 10.0 and radar_mod.XCP_EB1_KEEP_NEARER is True


def test_t2_floor_keeps_the_lead_ground_speed_at_or_above_min_zero_measured_list(monkeypatch):
  t0 = 730_000_000_000

  def first_cycle(tweaks, v_list, vx, measured=True):
    monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", tweaks)
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    rad.v_ego = 5.0
    rad.v_ego_hist.appendleft(5.0)
    return _tw_cycle(pol, rad, t0, 1, 10.0, v_list, 10.5, vx, measured=measured)

  # ego 5 m/s, the list says the lead stands (ground 0), the radar sample reads 1.2 m/s below that
  tr = first_cycle(True, -5.0, -6.2)
  assert abs(tr.vLead - 0.0) < 1e-6 and abs(tr.vRel - (-5.0)) < 1e-6
  # a measured list point that itself reads below zero is a measured source: it sets the floor
  tr = first_cycle(True, -5.8, -6.2)
  assert abs(tr.vLead - (-0.8)) < 1e-6
  # an unmeasured list point does not lower the floor
  tr = first_cycle(True, -5.8, -6.2, measured=False)
  assert abs(tr.vLead - 0.0) < 1e-6
  # switched off: the radar value is published as before
  tr = first_cycle(False, -5.0, -6.2)
  assert abs(tr.vLead - (-1.2)) < 1e-6


def test_t2_floor_is_gated_on_ego_speed_and_the_gate_default(monkeypatch):
  from openpilot.sunnypilot.selfdrive.car.honda_xcp import xcp_lead_rules as rlp
  assert rlp.XCP_LEAD_SPEED_FLOOR_MIN_V_EGO_MPS == 2.0
  t0 = 735_000_000_000

  def first_cycle(v_ego):
    monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    rad.v_ego = v_ego
    rad.v_ego_hist.appendleft(v_ego)
    return _tw_cycle(pol, rad, t0, 1, 10.0, -v_ego, 10.5, -v_ego - 1.2)

  # ego 5 m/s: the list says the lead stands, the radar reads 1.2 below -> floored to ground speed 0
  assert abs(first_cycle(5.0).vLead - 0.0) < 1e-6
  # ego 1.5 m/s (below the gate): the floor is not applied, the radar value is published
  assert abs(first_cycle(1.5).vLead - (-1.2)) < 1e-6


def test_t1_low_side_gate_accepts_5_lower_inside_70_m_only(monkeypatch):
  t0 = 750_000_000_000

  def paired(d, dx, vx, tweaks=True):
    monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", tweaks)
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    tr = _tw_cycle(pol, rad, t0, 1, d, -1.0, d + dx, vx)
    return tr.xcp_active, tr.vRel

  assert paired(60.0, 1.0, -6.0) == (True, -6.0)     # 5 m/s lower at 60 m, near window: accepted
  assert paired(60.0, 6.0, -6.0) == (True, -6.0)     # same in the far window (stock limit there is 2 m/s)
  assert paired(80.0, 1.0, -6.0) == (False, -1.0)    # 80 m: stock gate, rejected
  assert paired(60.0, 1.0, -8.0) == (False, -1.0)    # 7 m/s lower at 60 m: rejected
  monkeypatch.setattr(radar_mod, "XCP_HIGH_SIDE_NEWBORN", False)
  assert paired(60.0, 1.0, 4.0) == (False, -1.0)     # 5 m/s HIGHER: the high side is unchanged (T1d off; T1d has its own tests)
  monkeypatch.setattr(radar_mod, "XCP_HIGH_SIDE_NEWBORN", True)
  assert paired(60.0, 1.0, -6.0, tweaks=False) == (False, -1.0)  # switched off: the stock 3 m/s gate


def test_t1b_model_witnessed_low_side_gate_accepts_up_to_10_lower_only_with_model_agreement(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  # replayed hard-braking lead: the camera vRel lagged a hard-braking lead by 4-8 m/s, XCP and the model lead agreed
  t0 = 760_000_000_000

  def q(d=60.0, v_list=-1.0, x=61.0, vx=-8.5, model=((58.0, -8.0),), **kw):
    pt = _make_point(22, d, 0.1, v_list, measured=True)
    tgt = _target(x=x, y=0.1, vx=vx, kin_upd=t0, kin_chg=t0)
    return _qual(tgt, pt, model_leads=None if model is None else list(model), **kw)[0]

  assert q(model=None) is False                         # 7.5 m/s lower, no model witness: the 6 m/s T1 limit holds
  assert q(model=()) is False
  assert q() is True                                    # model lead reads 7 m/s lower than the camera at the XCP range: accepted
  assert q(model=((80.0, -8.0),)) is False              # model lead is a different object (range)
  assert q(model=((58.0, -1.5),)) is False              # model lead does not read more closing than the camera
  assert q(model=((58.0, -3.0),)) is False              # XCP reads 5.5 more closing than the model: contradicts it
  assert q(vx=-11.5, model=((58.0, -11.0),)) is False   # 10.5 m/s below the list point: past the new limit
  assert q(d=75.0, x=76.0, model=None) is False         # outside 70 m with no model witness: stock gate
  assert q(d=75.0, x=76.0, vx=-5.5, model=None) is False  # ... the unwitnessed 6 m/s T1 allowance still ends at 70 m
  assert q(d=75.0, x=76.0, model=((73.0, -8.0),)) is True   # T1c: outside 70 m the model-witnessed allowance applies
  assert q(d=75.0, x=76.0, model=((73.0, -3.0),)) is False  # ... and still needs the model lead to agree with XCP
  monkeypatch.setattr(radar_mod, "XCP_LOW_SIDE_MODEL_FAR", False)
  assert q(d=75.0, x=76.0, model=((73.0, -8.0),)) is False  # T1c off: outside 70 m the stock gate
  monkeypatch.setattr(radar_mod, "XCP_LOW_SIDE_MODEL_FAR", True)
  assert q(vx=-5.5, model=None) is True                 # inside the old T1 limit nothing changed


def test_t1c_far_newborn_closing_lead_pairs_with_model_witness(monkeypatch):
  # drive 0000001b t=723.4 s: list point newborn at 92.7 m reading -6.0, XCP 93.0 m reading -12.3, model lead ~100 m reading -10.3
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  t0 = 762_000_000_000
  pt = _make_point(42, 92.7, 0.2, -6.0, measured=True)
  tgt = _target(op=None, x=93.0, y=0.4, vx=-12.29, kin_upd=t0, kin_chg=t0)
  assert _qual(tgt, pt, model_leads=[(100.0, -10.3)])[0] is True
  assert _qual(tgt, pt, model_leads=None)[0] is False
  monkeypatch.setattr(radar_mod, "XCP_LOW_SIDE_MODEL_FAR", False)
  assert _qual(tgt, pt, model_leads=[(100.0, -10.3)])[0] is False


def test_t1d_newborn_list_point_reading_more_closing_pairs_unless_urgent(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  t0 = 763_000_000_000

  def q(d=62.9, v_list=-7.0, x=60.6, vx=-2.5, newborn=True):
    pt = _make_point(40, d, 0.1, v_list, measured=True)
    tgt = _target(op=None, x=x, y=0.1, vx=vx, kin_upd=t0, kin_chg=t0)
    return _qual(tgt, pt, newborn=newborn)[0]

  assert q() is True                          # drive 0000001b t=446 s: newborn list point -7.0, XCP -2.5 at the same place
  assert q(newborn=False) is False            # a settled list point: the stock 3 m/s gate
  assert q(v_list=-9.0) is False              # 6.5 m/s apart: past the T1d limit
  assert q(d=25.0, x=24.0) is False           # list point inside 30 m: urgent, the more closing reading wins
  assert q(d=40.0, x=39.0, v_list=-10.5, vx=-5.0) is False  # list TTC 3.8 s: urgent
  assert q(d=62.9, x=75.0) is False           # not the same place (12 m apart): no pairing
  monkeypatch.setattr(radar_mod, "XCP_HIGH_SIDE_NEWBORN", False)
  assert q() is False


def test_t1d_end_to_end_newborn_window(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  t0 = 764_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  step = int(radar_mod.DT_MDL * 1e9)
  n_window = int(radar_mod.XCP_HIGH_SIDE_NEWBORN_S / radar_mod.DT_MDL)
  # the list point keeps reading -7 while XCP reads -2.5: paired while newborn, the stock gate after
  tr = _tw_cycle(pol, rad, t0, 1, 62.0, -7.0, 60.5, -2.5)
  assert tr.xcp_active and abs(tr.vRel - (-2.5)) < 1e-6
  for i in range(2, n_window + 20):
    tr = _tw_cycle(pol, rad, t0 + (i - 1) * step, i, 62.0, -7.0, 60.5, -2.5)
    if i <= n_window - 2:
      assert tr.xcp_active, i
  assert not tr.xcp_active


def test_snapshot_drops_an_emptied_slot():
  # drive 0000001b t=1238.5 s: the stopped lead's slot read range/speed/accel all zero for one poll while still "measured"
  def row(d, v, a):
    return SimpleNamespace(stage="measured", ghost=False, latUpdatedNs=1, opTrackId=47, slot=9, radarTrackId=2273, age=80, flags=0xE0D0,
                           dRelM=d, yRelM=0.2, vRelMps=v, axMps2=a, kinAgeMs=6.0, kinUpdatedNs=1, kinChangedNs=1, kinValueChanges=3,
                           trustAccel=True)
  snap = radar_mod._snapshot_from_xcp_radar_msg(SimpleNamespace(targets=[row(0.0, 0.0, 0.0)]), 1)
  assert snap["targets"] == [] and snap["tracks_by_op_id"] == {}
  snap = radar_mod._snapshot_from_xcp_radar_msg(SimpleNamespace(targets=[row(4.3, -0.1, 0.26)]), 1)
  assert len(snap["targets"]) == 1 and "47" in snap["tracks_by_op_id"]


def test_t1b_end_to_end_pairs_with_model_lead_and_not_without(monkeypatch):
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  t0 = 765_000_000_000

  def run(leads):
    pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
    rad = _dummy_radar()
    sm = _make_sm(t0, frame=1)
    sm["modelV2"] = SimpleNamespace(leadsV3=leads)
    tgt = _target(x=61.0, vx=-8.5, kin_upd=t0, kin_chg=t0)
    pol.set_xcp_snapshot({"mono_ns": t0, "tracks_by_op_id": {"22": tgt}, "targets": [tgt]})
    pol.update_tracks(sm, SimpleNamespace(points=[_make_point(22, 60.0, 0.1, -1.0, measured=True)]), rad)
    return rad.tracks[22]

  lead = SimpleNamespace(prob=0.9, x=[58.0 + radar_mod.RADAR_TO_CAMERA], v=[20.0 - 8.0])  # ego 20 m/s: model vRel -8
  tr = run([lead])
  assert tr.xcp_active and abs(tr.vRel - (-8.5)) < 1e-6
  assert not run([]).xcp_active
  assert not run([SimpleNamespace(prob=0.3, x=lead.x, v=lead.v)]).xcp_active  # below the camera confidence floor


def test_eb1_vision_nearer_release_does_not_drop_an_xcp_target_nearer_than_the_camera_point(monkeypatch):
  # replayed hard-braking lead, t=-5.36: XCP 63.2 m, camera point 66.2 m, model range 54.9 m: the vision-nearer rule released the
  # target (which then stayed refused) and the lead published the lagging camera value
  cond = radar_mod._xcp_near_release_cond
  assert cond(63.2, 66.2, [54.9]) is False
  assert cond(66.2, 63.2, [54.9]) is True           # XCP farther than the camera point: still released
  monkeypatch.setattr(radar_mod, "XCP_EB1_KEEP_NEARER", False)
  assert cond(63.2, 66.2, [54.9]) is True


# ---- port improvements over PR #283 (2026-12-16): R2 falls back to the policy-off gate; wider near bound; prev_v reference ----

def _qual(t, pt, **kw):
  return radar_mod._xcp_target_qualifies(t, pt, 20.0, **kw)


def test_r2_reject_falls_back_to_the_policy_off_gate(monkeypatch):
  # camera 28 m / -2.0; XCP row 33 m (X - d_cam = +5, far cluster) at +0.5 m/s: |Vx - v_ref| = 2.5 > 2.0 so R2's far cluster rejects,
  # but the policy-off gate (trailer-offset range term, dv 2.5 <= 3.0) pairs it. ON must pair it exactly as OFF does.
  t0 = 240_000_000_000
  pt = _make_point(22, 28.0, 0.1, -2.0, measured=True)
  tgt = _target(x=33.0, y=0.1, vx=0.5, kin_upd=t0, kin_chg=t0)
  on = _qual(tgt, pt)
  monkeypatch.setattr(radar_mod, "XCP_LEAD_POLICY", False)
  off = _qual(tgt, pt)
  assert off[0] and on == off  # same decision and same cost as policy off


def test_r2_near_bound_accepts_camera_range_4m_past_xcp():
  # camera 28 m, XCP row 24 m (X - d_cam = -4.0): the old -2.0 bound rejected it (and so did the policy-off gate)
  pt = _make_point(22, 28.0, 0.1, -2.0, measured=True)
  ok, _ = _qual(_target(x=24.0, y=0.1, vx=-2.5), pt)
  assert ok
  # a row with no real lateral (yRel 0.0) keeps the narrow -2.0 bound
  ok0, _ = _qual(_target(x=24.0, y=0.0, vx=-2.5), pt)
  assert not ok0
  # still bounded below at -6.0
  ok2, _ = _qual(_target(x=21.5, y=0.1, vx=-2.5), pt)
  assert not ok2


def test_r2_far_cluster_speed_reference_is_the_tracks_last_xcp_speed():
  # camera under-reads a pulling-away lead (-2.0) while XCP says +0.9 and the track was last paired at +0.8: reference prev_v
  pt = _make_point(22, 28.0, 0.1, -2.0, measured=True)
  tgt = _target(x=33.0, y=0.1, vx=0.9)
  ok_cam, cost_cam = _qual(tgt, pt)  # vs camera v_ref: |0.9 - -2.0| = 2.9 > 2.0 -> R2 rejects; the OFF-gate fallback pairs it
  ok_prev, cost_prev = _qual(tgt, pt, prev_v=0.8)
  assert ok_cam and ok_prev
  assert cost_prev < cost_cam  # paired by the R2 far cluster (zero range score), not by the fallback


# --- anchor-only leads (HondaXcpAnchorOnly) ---

def _anchor_run(monkeypatch, steps, *, anchor=True, cam_v=18.0, bank_v=-7.0):
  """steps: per 50 ms cycle the XCP vRel paired to bank track 22, or None for no XCP target. Camera lead at the track's range.
  Returns the published leadOne per cycle. Ego 20 m/s; the bank track itself reads bank_v."""
  monkeypatch.setattr(radar_mod, "XCP_LEAD_TWEAKS", True)
  monkeypatch.setattr(radar_mod, "XCP_ANCHOR_ONLY", anchor)
  t0 = 900_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  lead = SimpleNamespace(x=[61.5], y=[0.0], v=[cam_v], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.95)
  mv = SimpleNamespace(leadsV3=[lead, SimpleNamespace(x=[200.0], y=[0.0], v=[20.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0], prob=0.0)],
                       velocity=SimpleNamespace(x=[20.0]))

  class SM(dict):
    def __init__(self, mono, frame):
      super().__init__({"carState": SimpleNamespace(vEgo=20.0, aEgo=0.0, standstill=False), "modelV2": mv})
      self.recv_frame = {"radarTracks": frame, "carState": frame, "modelV2": frame}
      self.logMonoTime = {"radarTracks": mono, "modelV2": mono}

  out = []
  for i, vx in enumerate(steps):
    ts = t0 + i * 50_000_000
    rad.lead_prob_filters[0].x = 0.95
    if vx is None:
      pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {}, "targets": []})
    else:
      pol.set_xcp_snapshot(_tw_snap(ts, 60.0, vx))
    pol.update_tracks(SM(ts, i + 1), SimpleNamespace(points=[_make_point(22, 60.0, 0.1, bank_v, measured=True)]), rad)
    out.append(pol.leads(SM(ts, i + 1), rad, 20.0)[0])
  return out


def test_anchor_only_is_off_by_default():
  assert radar_mod.XCP_ANCHOR_ONLY is False
  assert radar_mod.XCP_ANCHOR_HOLD_S == 1.0 and radar_mod.XCP_ANCHOR_HOLD_CAM_DV_MPS == 1.5


def test_anchor_only_never_publishes_an_unpaired_bank_track(monkeypatch):
  # the bank track reads -7 m/s closing, no XCP target at all (drive 0000001c, radar blocked by snow): the lead is the camera's
  out = _anchor_run(monkeypatch, [None] * 30)
  assert all(o["present"] and not o["radar"] for o in out)
  assert abs(out[-1]["vRel"] - (-2.0)) < 1e-6       # the camera lead: 18 - 20
  # the same input with the setting off publishes the bank track
  off = _anchor_run(monkeypatch, [None] * 30, anchor=False)
  assert off[-1]["radar"] and off[-1]["radarTrackId"] == 22


def test_anchor_only_publishes_a_paired_track_with_the_radar_speed_and_no_bank_accel(monkeypatch):
  out = _anchor_run(monkeypatch, [None] * 20 + [-2.5] * 20, bank_v=-4.0)
  first = next(i for i, o in enumerate(out) if o["radar"])
  assert first >= 20 and out[first]["radarTrackId"] == 22
  assert abs(out[-1]["vRel"] - (-2.5)) < 0.05
  # the bank track spent a second "settling"; none of that accel reaches the published lead on the hand-over
  assert all(abs(o["aLeadK"]) < 0.3 for o in out[first:])


def test_anchor_only_holds_through_a_short_pairing_gap_then_falls_back_to_the_camera(monkeypatch):
  n_hold = int(radar_mod.XCP_ANCHOR_HOLD_S / radar_mod.DT_MDL)
  out = _anchor_run(monkeypatch, [-2.5] * 20 + [None] * (n_hold + 20), cam_v=17.6, bank_v=-2.5)
  gap = out[20:]
  assert all(o["radar"] and abs(o["vRel"] - (-2.5)) < 0.05 and abs(o["aLeadK"]) < 1e-6 for o in gap[:n_hold - 2])   # held radar speed
  assert not gap[-1]["radar"]                                    # after the hold: the camera lead
  # the range through the hold is the last radar range moved by the held speed, not the bank track's
  assert abs(gap[10]["dRel"] - (gap[0]["dRel"] - 2.5 * 10 * radar_mod.DT_MDL)) < 0.3


def test_anchor_only_hold_ends_at_once_when_the_camera_reads_the_lead_slower(monkeypatch):
  # the radar read 17.5 m/s, the camera reads 15 m/s (a lead that braked as the pairing dropped): the 1 s hold is cut to
  # a couple of cycles, and nothing published in it is faster than the camera allows
  out = _anchor_run(monkeypatch, [-2.5] * 20 + [None] * 10, cam_v=15.0, bank_v=-2.5)
  assert out[19]["radar"]
  assert all(not o["radar"] for o in out[23:])
  assert all(o["vLead"] <= 15.0 + radar_mod.XCP_ANCHOR_HOLD_CAM_DV_MPS for o in out[20:])

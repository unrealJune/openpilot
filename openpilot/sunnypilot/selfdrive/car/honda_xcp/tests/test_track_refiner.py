"""XCP track refiner (track_refiner.py) and the settings gate (gate.py)."""
from types import SimpleNamespace

from opendbc.car.honda.values import HondaFlags
from opendbc.car.structs import car
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate
from openpilot.sunnypilot.selfdrive.car.honda_xcp.track_refiner import (
  MAX_DV_MPS,
  MAX_DY_M,
  MAX_KIN_AGE_MS,
  MAX_SNAPSHOT_AGE_S,
  MIN_AGE,
  TRAILER_OFFSET_M,
  XcpTrackRefiner,
  agrees,
  refined_v_rel,
)


def _target(**kw):
  base = {"slot": 1, "radarTrackId": 7, "opTrackId": 42, "dRelM": 30.0, "vRelMps": -1.4, "yRelM": 0.2, "age": 20, "stage": "measured",
          "measured": True, "ghost": False, "kinAgeMs": 40.0, "latUpdatedNs": 1}
  base.update(kw)
  return SimpleNamespace(**base)


def _snap(*targets):
  return SimpleNamespace(targets=list(targets))


def _radar_data(*points, can_error=False):
  rd = car.RadarData.new_message()
  rd.errors.canError = can_error
  out = rd.init('points', len(points))
  for o, (tid, d, y, v) in zip(out, points, strict=True):
    o.trackId, o.dRel, o.yRel, o.vRel = tid, d, y, v
    o.deprecated.measured = True
  return rd.as_reader()


class _SM(dict):
  def __init__(self, xcp, recv_time=100.0, recv_frame=1):
    super().__init__(xcpRadar=xcp)
    self.recv_time = {"xcpRadar": recv_time}
    self.recv_frame = {"xcpRadar": recv_frame}


def _refine(base, xcp, now=100.05, **kw):
  ref = XcpTrackRefiner(monotonic=lambda: now)
  return ref, ref.update(_SM(xcp, **kw), base)


def test_paired_agreeing_target_replaces_only_the_speed():
  base = _radar_data((42, 29.5, 0.1, -1.0), (43, 60.0, -3.0, 2.0))
  ref, rr = _refine(base, _snap(_target()))
  assert ref.refined_count == 1 and ref._failed is False
  assert [p.trackId for p in rr.points] == [42, 43]
  lead, other = rr.points
  assert abs(lead.vRel + 1.4) < 1e-6                             # XCP speed
  assert abs(lead.dRel - 29.5) < 1e-6 and abs(lead.yRel - 0.1) < 1e-6  # range and lateral stay the track's
  assert lead.deprecated.measured is True
  assert (other.dRel, other.yRel, other.vRel) == (60.0, -3.0, 2.0)


def test_xcp_never_adds_or_removes_a_track():
  # a target paired with a track id that is not in radarTracks, and an unpaired target: nothing is created
  base = _radar_data((43, 60.0, -3.0, 2.0))
  ref, rr = _refine(base, _snap(_target(opTrackId=42), _target(opTrackId=-1, dRelM=12.0)))
  assert rr is base and ref.refined_count == 0
  # no tracks at all: stays empty whatever XCP sees
  empty = _radar_data()
  _, rr = _refine(empty, _snap(_target()))
  assert rr is empty and len(rr.points) == 0


def test_quality_gates_leave_the_track_unrefined():
  base = _radar_data((42, 29.5, 0.1, -1.0))
  bad = [
    _target(stage="coasting"),
    _target(stage="stale"),
    _target(measured=False),
    _target(ghost=True),
    _target(latUpdatedNs=0),
    _target(age=MIN_AGE - 1),
    _target(kinAgeMs=MAX_KIN_AGE_MS + 1.0),
    _target(opTrackId=-1),
  ]
  for t in bad:
    _, rr = _refine(base, _snap(t))
    assert rr is base, t


def test_disagreeing_target_leaves_the_track_unrefined():
  base = _radar_data((42, 29.5, 0.1, -1.0))
  for t in (
    _target(vRelMps=-1.0 - MAX_DV_MPS - 0.1),   # speed too different
    _target(yRelM=0.1 + MAX_DY_M + 0.1),        # lateral too different
    _target(dRelM=40.0),                        # range outside the pairing window
  ):
    _, rr = _refine(base, _snap(t))
    assert rr is base, t


def test_range_window_and_trailer_offset():
  t = _target(dRelM=30.0, yRelM=0.0, vRelMps=0.0)
  assert agrees(t, 25.0, 0.0, 0.0) is True        # 5 m apart, inside the 5.5 m window
  far = _target(dRelM=32.0, yRelM=0.0, vRelMps=0.0)
  assert agrees(far, 26.0, 0.0, 0.0) is True      # 6 m apart, but 2.6 m after the trailer offset
  assert agrees(far, 26.0, 1.1, 0.0) is False     # the offset needs the two to line up laterally
  assert agrees(_target(dRelM=30.0 + 5.5 + TRAILER_OFFSET_M + 0.5, yRelM=0.0, vRelMps=0.0), 30.0, 0.0, 0.0) is False
  # the trailer offset only applies when XCP reads farther on a distant track
  assert agrees(_target(dRelM=16.0, yRelM=0.0, vRelMps=0.0), 10.0, 0.0, 0.0) is False
  assert agrees(_target(dRelM=24.0, yRelM=0.0, vRelMps=0.0), 30.0, 0.0, 0.0) is False
  # far away the window scales with range
  assert agrees(_target(dRelM=100.0, yRelM=0.0, vRelMps=0.0), 88.0, 0.0, 0.0) is True


def test_first_pairing_wins_when_two_targets_claim_one_track():
  base = _radar_data((42, 29.5, 0.1, -1.0))
  v = refined_v_rel(base.points, _snap(_target(vRelMps=-1.4), _target(slot=2, vRelMps=-2.0)))
  assert v == {42: -1.4}


def test_stale_or_missing_snapshot_passes_tracks_through():
  base = _radar_data((42, 29.5, 0.1, -1.0))
  _, rr = _refine(base, _snap(_target()), now=100.0 + MAX_SNAPSHOT_AGE_S + 0.01)
  assert rr is base
  _, rr = _refine(base, _snap(_target()), recv_frame=0)
  assert rr is base


def test_errors_from_card_are_kept_and_failures_never_raise():
  base = _radar_data((42, 29.5, 0.1, -1.0), can_error=True)
  _, rr = _refine(base, _snap(_target()))
  assert rr.errors.canError is True and abs(rr.points[0].vRel + 1.4) < 1e-6
  ref, rr = _refine(base, SimpleNamespace(targets=[object()]))
  assert rr is base and ref._failed is True


class _P:
  def __init__(self, **kw):
    self.kw = kw

  def get_bool(self, key):
    return bool(self.kw.get(key, False))


def _cp(flags=int(HondaFlags.BOSCH), brand="honda", **kw):
  base = {"brand": brand, "flags": flags, "notCar": False, "passive": False, "dashcamOnly": False}
  base.update(kw)
  return SimpleNamespace(**base)


def test_gate_supported_cars():
  assert gate.supported(_cp()) is True
  assert gate.supported(_cp(flags=int(HondaFlags.BOSCH | HondaFlags.BOSCH_RADARLESS))) is False
  assert gate.supported(_cp(flags=int(HondaFlags.BOSCH | HondaFlags.BOSCH_CANFD))) is False
  assert gate.supported(_cp(flags=int(HondaFlags.NIDEC))) is False
  assert gate.supported(_cp(brand="toyota")) is False
  assert gate.supported(_cp(dashcamOnly=True)) is False
  assert gate.supported(None) is False
  assert gate.supported(SimpleNamespace()) is False


def test_gate_refiner_needs_both_xcp_settings_and_object_bank_tracks():
  cp = _cp()
  tracks = SimpleNamespace(flags=int(HondaFlagsSP.BOSCH_RADAR_TRACKS))
  no_tracks = SimpleNamespace(flags=0)
  both = _P(HondaXcpRadar=True, HondaXcpRadarRefine=True)
  assert gate.xcpd_enabled(_P(), cp) is False
  assert gate.xcpd_enabled(_P(HondaXcpRadar=True), cp) is True
  assert gate.refine_wanted(_P(HondaXcpRadar=True), cp) is False
  assert gate.refine_wanted(_P(HondaXcpRadarRefine=True), cp) is False
  assert gate.refine_wanted(both, cp) is True
  assert gate.refine_enabled(both, cp, tracks) is True
  assert gate.refine_enabled(both, cp, no_tracks) is False
  assert gate.refine_enabled(both, cp, None) is False
  assert gate.refine_enabled(_P(HondaXcpRadar=True), cp, tracks) is False
  assert gate.refine_enabled(both, _cp(flags=int(HondaFlags.BOSCH | HondaFlags.BOSCH_CANFD)), tracks) is False

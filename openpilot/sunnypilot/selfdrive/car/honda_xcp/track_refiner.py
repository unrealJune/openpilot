"""Refines radard's Honda Bosch radar tracks with the radar's own speed, read over XCP by xcpd.

The tracks come from the Bosch-A object bank on CAN (opendbc/car/honda/bosch_a_radar.py, the
HondaBoschRadarTracks setting). With HondaXcpRadarRefine on, a track that xcpd has paired with one of the
radar's internal targets gets that target's relative speed, which the radar measures by Doppler.

XCP never adds, removes or moves a track: range and lateral position stay as the object bank gave them, so
which track becomes the lead is decided exactly as without XCP. Without a fresh, agreeing XCP target the
track is passed through unchanged.

Gates, same values as Biscuit-Labs/openpilot's XCP assist (starpilot/car/honda/radar.py):
- the snapshot is at most MAX_SNAPSHOT_AGE_S old
- the target is "measured" by the radar, not a ghost, has had a lateral read, is at least MIN_AGE radar
  cycles old, and its range/speed read is at most MAX_KIN_AGE_MS old
- the target still agrees with the track now: lateral within MAX_DY_M, speed within MAX_DV_MPS, range within
  the pairing window xcpd used

Biscuit Labs additionally filters and step-limits the XCP speed and can take range from XCP. Neither is ported.
"""
import time

from opendbc.car.structs import car
from openpilot.common.swaglog import cloudlog

MAX_SNAPSHOT_AGE_S = 0.2
MAX_KIN_AGE_MS = 200.0
MIN_AGE = 5
MAX_DY_M = 1.2
MAX_DV_MPS = 3.0
MAX_DD_MIN_M = 5.5
MAX_DD_FRAC = 0.14
TRAILER_OFFSET_M = 434.0 / 128.0  # Array B can read this much farther than the object bank on a distant lead
TRAILER_MIN_D_M = 25.0
TRAILER_MAX_DY_M = 1.0


def usable_targets(xcp_radar) -> dict[int, object]:
  """XCP targets that pass the quality gates, keyed by the radard track id xcpd paired each with."""
  out: dict[int, object] = {}
  for t in xcp_radar.targets:
    tid = int(t.opTrackId)
    if tid < 0 or tid in out:
      continue
    if str(t.stage) != "measured" or bool(t.ghost) or not bool(t.measured):
      continue
    if int(t.latUpdatedNs) <= 0 or int(t.age) < MIN_AGE or float(t.kinAgeMs) > MAX_KIN_AGE_MS:
      continue
    out[tid] = t
  return out


def agrees(target, d_rel: float, y_rel: float, v_rel: float) -> bool:
  """True when the XCP target still describes the same object as the track's current values."""
  dy = abs(float(target.yRelM) - y_rel)
  if dy > MAX_DY_M or abs(float(target.vRelMps) - v_rel) > MAX_DV_MPS:
    return False
  xd = float(target.dRelM)
  dd = abs(xd - d_rel)
  if xd >= d_rel and d_rel >= TRAILER_MIN_D_M and dy < TRAILER_MAX_DY_M:
    dd = min(dd, abs((xd - TRAILER_OFFSET_M) - d_rel))
  return dd <= max(MAX_DD_MIN_M, MAX_DD_FRAC * max(xd, d_rel, 0.0))


def refined_v_rel(points, xcp_radar) -> dict[int, float]:
  """{track id: XCP relative speed} for the tracks an agreeing XCP target refines."""
  targets = usable_targets(xcp_radar)
  out: dict[int, float] = {}
  for pt in points:
    t = targets.get(int(pt.trackId))
    if t is not None and agrees(t, float(pt.dRel), float(pt.yRel), float(pt.vRel)):
      out[int(pt.trackId)] = float(t.vRelMps)
  return out


class XcpTrackRefiner:
  def __init__(self, monotonic=time.monotonic):
    self._monotonic = monotonic
    self._failed = False
    self.refined_count = 0  # tracks refined in the last update, for tests and debugging

  def update(self, sm, base):
    """RadarData for radard: `base` (card's radarTracks) with vRel replaced on refined tracks, else `base` itself."""
    self.refined_count = 0
    try:
      if len(base.points) == 0:
        return base
      if sm.recv_frame['xcpRadar'] <= 0 or (self._monotonic() - sm.recv_time['xcpRadar']) > MAX_SNAPSHOT_AGE_S:
        return base
      v_rel = refined_v_rel(base.points, sm['xcpRadar'])
      if not v_rel:
        return base

      rr = car.RadarData.new_message()
      rr.errors = base.errors
      out = rr.init('points', len(base.points))
      for o, pt in zip(out, base.points, strict=True):
        o.trackId = pt.trackId
        o.dRel = pt.dRel
        o.yRel = pt.yRel
        o.vRel = v_rel.get(int(pt.trackId), pt.vRel)
        o.deprecated.aRel = pt.deprecated.aRel
        o.deprecated.yvRel = pt.deprecated.yvRel
        o.deprecated.measured = pt.deprecated.measured
      self.refined_count = len(v_rel)
      return rr.as_reader()
    except Exception:
      # never raise into radard; say so once, because falling back means unrefined tracks
      if not self._failed:
        self._failed = True
        cloudlog.exception("honda xcp track refiner: failed, radard continues with unrefined tracks")
      return base

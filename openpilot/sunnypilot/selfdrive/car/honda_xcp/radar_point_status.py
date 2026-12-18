"""Bosch-A F0 STATUS per radarTracks point, from card to radard.

car.capnp's RadarPoint has no field for it, so card publishes the decoder's point_statuses as hondaRadarPointStatus
right after the radarTracks message they describe, stamped with that message's logMonoTime. radard uses them only
when they belong to the radarTracks message it holds or one close to it. Absent, stale or unpaired statuses read as
empty, so the STATUS tell is off (no bound).
"""
from __future__ import annotations

SERVICE = 'hondaRadarPointStatus'
PAIR_TOLERANCE_NS = 250_000_000  # about 3.5 Bosch-A sweeps; STATUS changes far slower than that


def write(companion, radar_tracks_mono_time: int, statuses: dict[int, int]) -> None:
  companion.radarTracksMonoTime = int(radar_tracks_mono_time)
  rows = companion.init('radarPointStatus', len(statuses))
  for row, (track_id, status) in zip(rows, sorted(statuses.items()), strict=True):
    row.trackId = int(track_id)
    row.objectStatus = int(status)


def read(sm) -> dict[int, int]:
  try:
    companion = sm[SERVICE]
    stamp = int(companion.radarTracksMonoTime)
    tracks_stamp = int(sm.logMonoTime['radarTracks'])
    if stamp == 0 or abs(stamp - tracks_stamp) > PAIR_TOLERANCE_NS:
      return {}
    return {int(row.trackId): int(row.objectStatus) for row in companion.radarPointStatus}
  except (AttributeError, KeyError, TypeError, ValueError):
    return {}

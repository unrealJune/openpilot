"""Tests for the xcpRadar cereal publish path of the Honda Bosch-A XCP logger (split from test_xcp_radar_logger.py for file size)."""
from __future__ import annotations

from types import SimpleNamespace

from opendbc.car.honda.values import HondaFlags
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import (
  NUM_SLOTS,
  REC0,
  STRIDE,
  XCP_BUS,
  XCP_DTO,
  XcpRadarLogger,
)
from openpilot.sunnypilot.selfdrive.car.honda_xcp.tests.test_xcp_radar_logger import _capture_events, _write_slot


class _RecordingPM:
  def __init__(self, fail: bool = False) -> None:
    self.sent: list[tuple[str, bytes]] = []
    self.fail = fail

  def send(self, topic: str, dat: bytes) -> None:
    if self.fail and topic == "xcpRadar":
      raise RuntimeError("boom")
    self.sent.append((topic, dat))


def _radar_pub_logger(monkeypatch, pm):
  rows = _capture_events(monkeypatch)
  cp = SimpleNamespace(brand="honda", flags=int(HondaFlags.BOSCH), passive=False)
  logger = XcpRadarLogger(
    cp, pm=pm, radar_topic="xcpRadar", use_io_thread=False,
    sender_lock_path=None, shm_path=None, assist_shm_path=None,
  )
  logger.state = "READY"
  logger.last_v_ego = 18.0
  t0 = 20_000_000_000
  for s, x, y in ((3, 40.0, 0.2), (7, 25.5, -3.0)):
    logger.slot_cache[s].update({
      "X_raw": int(round(x * 128)), "Y_raw": int(round(y * 128)),
      "Vx_raw": int(round(-2.0 * 256)), "Vy_raw": 0,
      "age": 30, "flags": 0xE0C0, "subflags": 0x0400, "qual": 25, "cls_conf": 85,
      "flags_updated_ns": t0, "age_updated_ns": t0, "lat_updated_ns": t0,
      "kin_updated_ns": t0, "qual_updated_ns": t0, "radar_track_id": 100 + s,
    })
    logger.active_slots[s] = logger.slot_cache[s]
  return logger, rows, t0


def test_xcp_radar_published_each_20hz_snapshot(monkeypatch):
  from openpilot.cereal import log
  pm = _RecordingPM()
  logger, rows, t0 = _radar_pub_logger(monkeypatch, pm)
  logger._maybe_log_20hz(t0)
  ev = rows[-1]
  radar = [d for topic, d in pm.sent if topic == "xcpRadar"]
  assert len(radar) == 1
  with log.Event.from_bytes(radar[0]) as msg:
    assert msg.which() == "xcpRadar"
    x = msg.xcpRadar
    assert x.monoNs == ev["mono_ns"] == t0
    assert abs(x.vEgo - ev["v_ego"]) < 1e-3
    assert len(x.targets) == len(ev["targets"]) == 2
    for out, t in zip(x.targets, ev["targets"], strict=True):
      assert out.slot == t["slot"]
      assert abs(out.dRelM - t["dRel_m"]) < 1e-3
      assert abs(out.yRelM - t["yRel_m"]) < 1e-3
      assert abs(out.vRelMps - t["vRel_mps"]) < 1e-3
      assert out.flags == t["flags"] == 0xE0C0
      assert out.radarTrackId == t["radar_track_id"]
      assert out.stage == t["stage"]
      assert out.inPath == t["in_path"]
      assert out.opTrackId == -1
    assert [t.slot for t in x.targets] == [7, 3]  # sorted by |dRel|
  logger._maybe_log_20hz(t0 + 10_000_000)  # before the next 50 ms grid point: no second message
  assert len([1 for topic, _ in pm.sent if topic == "xcpRadar"]) == 1
  logger.close()


def test_xcp_radar_publish_failure_never_raises(monkeypatch):
  pm = _RecordingPM(fail=True)
  logger, rows, t0 = _radar_pub_logger(monkeypatch, pm)
  logger._maybe_log_20hz(t0)
  assert logger.xcp_radar_pub_failures == 1
  assert rows  # JSONL snapshot still emitted
  logger.close()


def test_xcp_radar_not_published_without_pm_or_topic(monkeypatch):
  logger, _rows, t0 = _radar_pub_logger(monkeypatch, None)
  logger._maybe_log_20hz(t0)
  assert logger.xcp_radar_pub_failures == 0
  logger.close()


def test_fast_assist_publishes_xcp_radar_mid_epoch_without_shm_or_duplicate_cloudlog(monkeypatch):
  from openpilot.cereal import log
  from openpilot.selfdrive.pandad import can_list_to_can_capnp

  rows = _capture_events(monkeypatch)
  ram = bytearray(NUM_SLOTS * STRIDE)
  _write_slot(ram, 5, {"x": 30.0, "vx": -1.5, "ax": -1.0, "y": 0.1, "vy": 0.0, "flags": 0xE0C0, "sub": 0x0400, "age": 35, "qual": 25, "cls": 85})

  pm = _RecordingPM()
  ctos: list[bytes] = []

  class _CtoSender:
    def send(self, addr, dat, bus):
      ctos.append(bytes(dat))
      return True

  cp = SimpleNamespace(brand="honda", flags=int(HondaFlags.BOSCH), passive=False)
  logger = XcpRadarLogger(
    cp,
    pm=pm,
    sender=_CtoSender(),
    radar_topic="xcpRadar",
    use_io_thread=False,
    sender_lock_path=None,
    shm_path=None,
    assist_shm_path=None,
    assist_fast_publish=True,
    probe_wayb=False,
  )
  logger.state = "READY"
  logger._tx_armed = True
  t0 = 1_000_000_000
  logger._tx_armed_ns = t0 - 1_000_000_000
  rd = SimpleNamespace(points=[SimpleNamespace(trackId=12, dRel=30.0, yRel=0.1, vRel=-1.5)])

  # Initialize slot 5 by answering each sent CTO from step_io() on the next step.
  t = t0
  pending_can: list[bytes] = []
  seen_sends = 0
  for _ in range(15):
    logger.observe_radar_tracks(rd, t)
    logger.step_io(pending_can, t)
    new_sends = ctos[seen_sends:]
    seen_sends += len(new_sends)
    pending_can = []
    for pkt in new_sends:
      if pkt[0] != 0xF4:
        continue
      sz = pkt[1]
      off = int.from_bytes(pkt[4:8], "big") - REC0
      pending_can.append(can_list_to_can_capnp([(XCP_DTO, b"\xFF" + bytes(ram[off : off + sz]), XCP_BUS)], valid=True))
    t += 15_000_000

  # Sync cleanly onto a 50 ms epoch after answering any remaining pending CTO.
  if pending_can:
    logger.step_io(pending_can, t)
  epoch_ns = max(t + 20_000_000, logger._next_log_ns)
  logger.observe_radar_tracks(rd, epoch_ns)
  logger.step_io([], epoch_ns)
  radar_before = [d for topic, d in pm.sent if topic == "xcpRadar"]
  events_before = len(rows)
  assert len(radar_before) >= 1 and events_before >= 1
  assert logger.slot_cache[5]["flags_updated_ns"] > 0 and 5 in logger.active_slots

  # Mid-epoch primary-lead kin change 22 ms later (< 50 ms EPOCH_NS): publishes xcpRadar immediately without SHM or duplicate cloudlog.
  t_mid = epoch_ns + 22_000_000
  _write_slot(ram, 5, {"x": 29.8, "vx": -3.25, "ax": -3.0, "y": 0.1, "vy": 0.0, "flags": 0xE0C0, "sub": 0x0400, "age": 36, "qual": 25, "cls": 85})
  with logger._lock:
    logger.in_flight = ("F4", 5, 16, 6, t_mid - 8_000_000)
  rep_mid = can_list_to_can_capnp([(XCP_DTO, b"\xFF" + bytes(ram[5 * STRIDE + 16 : 5 * STRIDE + 22]), XCP_BUS)], valid=True)
  logger.step_io([rep_mid], t_mid)

  radar_mid = [d for topic, d in pm.sent if topic == "xcpRadar"]
  assert len(radar_mid) == len(radar_before) + 1
  assert len(rows) == events_before
  with log.Event.from_bytes(radar_mid[-1]) as msg:
    assert msg.logMonoTime >= msg.xcpRadar.monoNs == t_mid
    tgt = next(s for s in msg.xcpRadar.targets if s.slot == 5)
    assert abs(tgt.vRelMps - (-3.25)) < 1e-3

  # 10 ms later (< 20 ms rate limit): must not publish another xcpRadar.
  t_soon = t_mid + 10_000_000
  _write_slot(ram, 5, {"x": 29.7, "vx": -3.75, "ax": -3.0, "y": 0.1, "vy": 0.0, "flags": 0xE0C0, "sub": 0x0400, "age": 36, "qual": 25, "cls": 85})
  with logger._lock:
    logger.in_flight = ("F4", 5, 16, 6, t_soon - 5_000_000)
  rep_soon = can_list_to_can_capnp([(XCP_DTO, b"\xFF" + bytes(ram[5 * STRIDE + 16 : 5 * STRIDE + 22]), XCP_BUS)], valid=True)
  logger.step_io([rep_soon], t_soon)
  assert len([1 for topic, _ in pm.sent if topic == "xcpRadar"]) == len(radar_mid)

  # On next 50 ms epoch boundary with a fresh kin change in the same step_io call: emit only 1 xcpRadar (no double publish).
  t_ep2 = max(t_soon + 25_000_000, logger._next_log_ns)
  n_before_ep2 = len([1 for topic, _ in pm.sent if topic == "xcpRadar"])
  _write_slot(ram, 5, {"x": 29.5, "vx": -4.0, "ax": -3.0, "y": 0.1, "vy": 0.0, "flags": 0xE0C0, "sub": 0x0400, "age": 37, "qual": 25, "cls": 85})
  with logger._lock:
    logger.in_flight = ("F4", 5, 16, 6, t_ep2 - 5_000_000)
  rep_ep2 = can_list_to_can_capnp([(XCP_DTO, b"\xFF" + bytes(ram[5 * STRIDE + 16 : 5 * STRIDE + 22]), XCP_BUS)], valid=True)
  logger.step_io([rep_ep2], t_ep2)
  assert len([1 for topic, _ in pm.sent if topic == "xcpRadar"]) == n_before_ep2 + 1
  logger.close()

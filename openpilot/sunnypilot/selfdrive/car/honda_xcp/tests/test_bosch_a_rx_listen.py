"""Tests for the parked receive re-enable test tool (bosch_a_rx_listen)."""
from __future__ import annotations

import zlib

import pytest

import openpilot.sunnypilot.selfdrive.car.honda_xcp.bosch_a_rx_listen as rx
import openpilot.sunnypilot.selfdrive.car.honda_xcp.enable_bosch_a_xcp as tool
from openpilot.sunnypilot.selfdrive.car.honda_xcp.tests.test_enable_bosch_a_xcp import _FakeRadar

ALL_GROUPS = 0x000001FF
FD07_ENABLED = bytes([0] * 7 + [1] + [0] * 40)


def _fake_flash(addr: int, size: int) -> bytes:
  return bytes(((addr + i) * 7 + 3) & 0xFF for i in range(size))


class _Radar(_FakeRadar):
  """Models what the firmware analysis says: 28 03 stops groups 0, 2..6 and 7; the radar only tracks while it
  has heard the engine running; writes need resource 0x01."""

  def __init__(self, *, fw: str = rx.RADAR_FW, engine_on_after_reads: int | None = None, ignore_silence: bool = False,
               transmit_on_write: bool = False) -> None:
    super().__init__(fw=fw, fd07=FD07_ENABLED)
    self.mask = ALL_GROUPS
    self.engine = False
    self.heard_engine = False
    self.engine_on_after_reads = engine_on_after_reads  # reads after the silence request before the engine starts
    self.ignore_silence = ignore_silence
    self.transmit_on_write = transmit_on_write
    self.silenced = False
    self.reads_since_silence = 0
    self.protection = 0x05
    self.pending_resource = 0
    self.mta = 0
    self.writes: list[tuple[int, int]] = []
    self.tester_presents = 0

  def _process_uds_request(self, req: bytes) -> None:
    if req == b"\x10\x03":
      self.session = 0x03
      self._send_uds_payload(b"\x50\x03")
    elif req == b"\x28\x03\x03":
      assert self.session == 0x03
      if not self.ignore_silence:
        self.mask &= ~(rx.TX_GROUP_BITS | rx.RX_GROUP_BIT)
      self.silenced = True
      self._send_uds_payload(b"\x68\x03")
    elif req == b"\x3e\x80":
      self.tester_presents += 1
    elif req == b"\x10\x01":
      self.mask = ALL_GROUPS
      super()._process_uds_request(req)
    else:
      super()._process_uds_request(req)

  def _ram(self, addr: int, size: int) -> bytes:
    out = bytearray()
    for a in range(addr, addr + size):
      if rx.GROUP_MASK_ADDR <= a < rx.GROUP_MASK_ADDR + 4:
        out.append(self.mask.to_bytes(4, "big")[a - rx.GROUP_MASK_ADDR])
      elif rx.ARRAY_B_REC0 <= a < rx.ARRAY_B_REC0 + rx.ARRAY_B_STRIDE * rx.ARRAY_B_SLOTS:
        slot = (a - rx.ARRAY_B_REC0) // rx.ARRAY_B_STRIDE
        out.append(0x11 if self.heard_engine and slot < 5 else 0)
      else:
        out.append(0)
    return bytes(out)

  def _handle_xcp_frame(self, pkt: bytes) -> None:
    if self.mask & rx.RX_GROUP_BIT:
      self.heard_engine = self.engine
    cmd = pkt[0]
    if cmd == 0xF8:
      self.pending_resource = pkt[2]
      if not self.protection & pkt[2]:
        self._enqueue(tool.XCP_RX, b"\xff\x00" + bytes(6))
      else:
        self._enqueue(tool.XCP_RX, b"\xff\x04" + self.xcp_seed + bytes(2))
    elif cmd == 0xF7:
      assert pkt[2:6] == tool.key_for_seed(self.xcp_seed)
      self.protection &= ~self.pending_resource
      self._enqueue(tool.XCP_RX, bytes([0xFF, self.protection]) + bytes(6))
    elif cmd == 0xF4:
      assert not self.protection & 0x04
      if self.silenced:
        self.reads_since_silence += 1
        if self.engine_on_after_reads is not None and self.reads_since_silence >= self.engine_on_after_reads:
          self.engine = True
      size, addr = pkt[1], int.from_bytes(pkt[4:8], "big")
      data = self._ram(addr, size) if addr >= rx.RAM_LO else _fake_flash(addr, size)
      self._enqueue(tool.XCP_RX, (b"\xff" + data).ljust(8, b"\x00"))
    elif cmd == 0xF6:
      assert not self.protection & 0x04
      self.mta = int.from_bytes(pkt[4:8], "big")
      self._enqueue(tool.XCP_RX, b"\xff" + bytes(7))
    elif cmd == 0xF0:
      if self.protection & 0x01:
        self._enqueue(tool.XCP_RX, b"\xfe\x25" + bytes(6))
        return
      assert pkt[1] == 1
      self.writes.append((self.mta, pkt[2]))
      assert self.mta == rx.GROUP_MASK_LOW_BYTE_ADDR
      self.mask = (self.mask & ~0xFF) | pkt[2]
      if self.transmit_on_write:
        self.mask |= 0x01
      self._enqueue(tool.XCP_RX, b"\xff" + bytes(7))
    else:
      super()._handle_xcp_frame(pkt)

  def can_recv(self) -> list[tuple]:
    out = super().can_recv()
    if self.safety_mode == tool.SAFETY_ALLOUTPUT and self.mask & rx.TX_GROUP_BITS:
      out.append((0x1DF, 0, bytes(8), tool.DEFAULT_BUS))
    if self.safety_mode == tool.SAFETY_ALLOUTPUT:
      out.append((rx.POWERTRAIN_DATA_ID, 0, bytes([0, 0]) + (720 if self.engine else 0).to_bytes(2, "big") + bytes(4), tool.DEFAULT_BUS))
    return out


@pytest.fixture(autouse=True)
def _fake_flash_checks(monkeypatch):
  monkeypatch.setattr(rx, "FLASH_CHECKS", tuple((a, n, zlib.crc32(_fake_flash(a, n)), w) for a, n, _, w in rx.FLASH_CHECKS))


def _run(radar, argv):
  return rx.run(argv, panda=radar, skip_proc_check=True, period_s=0.02, listen_s=0.02, settle_s=0.0, passive_listen_s=0.01)


def _xcp_cmds(radar, cmd):
  return [pkt for addr, pkt, _ in radar.sent_frames if addr == tool.XCP_TX and pkt[0] == cmd]


def test_status_is_read_only():
  radar = _Radar()
  res = _run(radar, ["--status"])
  assert res["before"]["group_mask"] == ALL_GROUPS and res["before"]["receive_on"]
  assert res["before"]["radar_frames_per_s"] > 0
  assert res["wrote"] is False and radar.writes == []
  assert not _xcp_cmds(radar, 0xF6) and not _xcp_cmds(radar, 0xF0)
  assert radar.session == 0x01 and not radar.silenced
  assert radar.safety_mode == tool.SAFETY_SILENT


def test_receive_comes_back_and_radar_stays_quiet():
  # the engine starts while the radar is deaf: no targets until the receive group is turned back on
  radar = _Radar(engine_on_after_reads=10)
  res = _run(radar, ["--test", "--parked", "--hold", "0.2", "--watch", "0.1"])
  assert all(not s["receive_on"] and s["transmit_groups_on"] == 0 for s in res["silenced"])
  assert res["silenced"][-1]["targets"] == 0 and res["silenced"][-1]["radar_frames_per_s"] == 0
  assert radar.writes == [(rx.GROUP_MASK_LOW_BYTE_ADDR, 0x82)]
  assert res["wrote"] and res["receive_stayed_on"] and res["radar_stayed_quiet"]
  assert res["listening"][-1]["targets"] == 5
  assert res["listening"][-1]["group_mask"] == 0x00000182
  assert len(_xcp_cmds(radar, 0xF6)) == 1 and len(_xcp_cmds(radar, 0xF0)) == 1
  assert radar.tester_presents > 0
  # on exit the radar is back in the default session with every group running
  assert radar.session == 0x01 and radar.mask == ALL_GROUPS
  assert radar.safety_mode == tool.SAFETY_SILENT


def test_wait_engine_holds_the_write_until_the_engine_runs():
  radar = _Radar(engine_on_after_reads=150)
  res = _run(radar, ["--test", "--parked", "--wait-engine", "5", "--hold", "0.1", "--watch", "0.1"])
  assert res["before"]["engine_rpm"] == 0
  rpms = [s["engine_rpm"] for s in res["silenced"]]
  assert rpms[0] == 0 and rpms[-1] == 720
  assert all(s["targets"] == 0 for s in res["silenced"])  # deaf: the engine start is never heard
  assert res["wrote"] and res["listening"][-1]["targets"] == 5


def test_wait_engine_gives_up_without_writing():
  radar = _Radar()
  with pytest.raises(RuntimeError, match="did not start"):
    _run(radar, ["--test", "--parked", "--wait-engine", "0.1"])
  assert radar.writes == [] and radar.session == 0x01


def test_wait_engine_refuses_a_running_engine():
  radar = _Radar()
  radar.engine = True
  with pytest.raises(RuntimeError, match="already running"):
    _run(radar, ["--test", "--parked", "--wait-engine", "5"])
  assert radar.writes == [] and not radar.silenced


def test_reports_a_radar_that_starts_transmitting():
  radar = _Radar(transmit_on_write=True)
  with pytest.raises(RuntimeError, match="Read back"):
    _run(radar, ["--test", "--parked", "--hold", "0", "--watch", "0"])
  assert radar.session == 0x01


@pytest.mark.parametrize("radar, argv, match", [
  (_Radar(fw="36802-TBA-A150"), ["--test", "--parked"], "only knows"),
  (_Radar(), ["--test"], "requires --parked"),
  (_Radar(ignore_silence=True), ["--test", "--parked", "--hold", "0"], "not what a silenced radar"),
])
def test_refusals_never_write(radar, argv, match):
  with pytest.raises(RuntimeError, match=match):
    _run(radar, argv)
  assert radar.writes == [] and not _xcp_cmds(radar, 0xF0)
  assert radar.session == 0x01


def test_refuses_a_different_build(monkeypatch):
  monkeypatch.setattr(rx, "FLASH_CHECKS", ((0x0014DE28, 48, 0x12345678, "receive group stop"),))
  radar = _Radar()
  with pytest.raises(RuntimeError, match="not the analysed build"):
    _run(radar, ["--test", "--parked"])
  assert radar.writes == [] and not radar.silenced


@pytest.mark.parametrize("cto", [
  b"\xf6\x00\x00\x00" + (rx.GROUP_MASK_LOW_BYTE_ADDR - 1).to_bytes(4, "big"),  # SET_MTA elsewhere
  b"\xf6\x00\x00\x00" + (0x00030000).to_bytes(4, "big"),                      # SET_MTA into flash
  b"\xf0\x02\x82\x00" + bytes(4),                                             # two-byte DOWNLOAD
  b"\xed\x01\x00\x00" + rx.GROUP_MASK_LOW_BYTE_ADDR.to_bytes(4, "big"),      # SHORT_DOWNLOAD
  b"\xf4\x04\x00\x00" + (0x50000000).to_bytes(4, "big"),                      # read outside flash and RAM
])
def test_validate_cto_rejects(cto):
  with pytest.raises(ValueError):
    rx.validate_cto(cto)


@pytest.mark.parametrize("old, new", [(0x02, 0x83), (0x02, 0x02), (0x02, 0x00), (0x82, 0xFF)])
def test_write_only_changes_the_receive_bit(old, new):
  radar = _Radar()
  with pytest.raises(ValueError):
    rx.RadarXcp(radar).write_group_low_byte(old, new)
  assert radar.sent_frames == []

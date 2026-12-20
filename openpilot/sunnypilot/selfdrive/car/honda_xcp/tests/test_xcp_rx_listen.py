"""xcpd's opt-in receive re-enable (HondaXcpRadarListen): the one place the XCP reader writes to the radar."""
from __future__ import annotations

import dataclasses
import zlib
from types import SimpleNamespace

import pytest

import openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger as xcp_mod
from openpilot.sunnypilot.selfdrive.car.honda_xcp import gate
from openpilot.sunnypilot.selfdrive.car.honda_xcp.tests.test_xcp_radar_logger import _capture_events, _tgv_cp, _unlock_logger
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import XCP_BUS, XCP_DTO, XcpRadarLogger, key_for_seed

RXL = xcp_mod._ARRAY_B_LAYOUT_BY_FW["36802-TGV-A060"].rx_listen
SILENCED, LISTENING, NORMAL = 0x00000102, 0x00000182, 0x000001E3
SEED = b"\x9a\x01\x7c\x33"


def _flash(addr: int, size: int) -> bytes:
  return bytes(((addr + i) * 5 + 1) & 0xFF for i in range(size))


class _Radar:
  def __init__(self, mask: int = NORMAL, *, refuse: int | None = None, drop: int | None = None, sticky: bool = True,
               wrong_flash: bool = False) -> None:
    self.mask = mask
    self.refuse, self.drop, self.sticky, self.wrong_flash = refuse, drop, sticky, wrong_flash
    self.cal_unlocked = False
    self.mta: int | None = None
    self.sent: list[bytes] = []
    self.writes: list[tuple[int, int]] = []
    self.track_reads = 0

  def answer(self, pkt: bytes) -> bytes | None:
    self.sent.append(pkt)
    cmd = pkt[0]
    if cmd == self.drop:
      return None
    if cmd == self.refuse:
      return b"\xFE\x25"
    if cmd == 0xF4:
      size, addr = pkt[1], int.from_bytes(pkt[4:8], "big")
      self.mta = addr + size  # SHORT_UPLOAD moves the MTA: a DOWNLOAD without its SET_MTA would land here
      if addr == RXL.mask_addr:
        return b"\xFF" + self.mask.to_bytes(4, "big")[:size]
      if addr < 0x40000000:
        data = _flash(addr, size)
        return b"\xFF" + (bytes(size) if self.wrong_flash else data)
      assert 0x40030000 <= addr < 0x40040000, f"unexpected read {addr:#x}"  # a track table read
      self.track_reads += 1
      return b"\xFF" + bytes(size)
    if cmd == 0xF8:
      assert pkt[2] == 0x01
      return b"\xFF\x00" if self.cal_unlocked else b"\xFF\x04" + SEED
    if cmd == 0xF7:
      assert pkt[1] == 4 and pkt[2:6] == key_for_seed(SEED)
      self.cal_unlocked = True
      return b"\xFF\x00"
    if cmd == 0xF6:
      self.mta = int.from_bytes(pkt[4:8], "big")
      return b"\xFF"
    if cmd == 0xF0:
      assert self.cal_unlocked and pkt[1] == 1
      self.writes.append((self.mta, pkt[2]))
      if self.sticky and self.mta == RXL.mask_addr + 3:
        self.mask = (self.mask & ~0xFF) | pkt[2]
      self.mta += 1
      return b"\xFF"
    raise AssertionError(f"unexpected command {cmd:#x}")


def _logger(listen: bool = True, depth: int = 1, cp=None) -> XcpRadarLogger:
  lg = XcpRadarLogger(cp or _tgv_cp(), listen_rx=listen, pipeline_depth=depth)
  if lg._rxl is not None:
    lg._rxl = dataclasses.replace(lg._rxl, flash_checks=tuple((a, n, zlib.crc32(_flash(a, n))) for a, n, _ in lg._rxl.flash_checks))
  return lg


def _drive(lg: XcpRadarLogger, radar: _Radar, t: int, steps: int, on_step=None) -> int:
  for i in range(steps):
    if on_step is not None:
      on_step(i)
    sends = lg.next_can_sends(t)
    if sends:
      rep = radar.answer(bytes(sends[0].dat))
      if rep is not None:
        lg.observe_can([(t, [(XCP_DTO, rep, XCP_BUS)])], t + 19_000_000, v_ego=0.0)
    t += 20_000_000
  return t


def _cmds(radar: _Radar, *cmds: int) -> list[bytes]:
  return [p for p in radar.sent if p[0] in cmds]


def test_off_by_default_and_unknown_firmware_never_write():
  for lg in (XcpRadarLogger(_tgv_cp()), _logger(listen=False),
             _logger(cp=SimpleNamespace(brand="honda", flags=_tgv_cp().flags, passive=False,
                                        carFw=[SimpleNamespace(ecu="fwdRadar", fwVersion=b"36802-TBA-A150\x00\x00")]))):
    assert lg._rxl_enabled is False
    radar = _Radar(SILENCED)
    _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 200)
    lg.close()
    assert radar.track_reads > 50
    assert all(p[0] == 0xF4 for p in radar.sent) and not any(int.from_bytes(p[4:8], "big") == RXL.mask_addr for p in radar.sent)


def test_only_polls_while_the_radar_is_not_silenced():
  lg, radar = _logger(), _Radar(NORMAL)
  _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 200)  # 4 s
  lg.close()
  assert all(p[0] == 0xF4 for p in radar.sent)
  polls = [p for p in radar.sent if int.from_bytes(p[4:8], "big") == RXL.mask_addr]
  assert 3 <= len(polls) <= 5
  assert radar.track_reads > 150
  assert lg._rxl_state["state"] == "polling" and lg._rxl_state["mask"] == "0x000001e3"


def test_turns_receive_back_on_once_after_the_radar_is_silenced(monkeypatch):
  rows = _capture_events(monkeypatch)
  lg, radar = _logger(), _Radar(NORMAL)
  t = _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 100)
  assert radar.writes == []
  radar.mask = SILENCED  # openpilot's 28 83 03
  n_before = len(radar.sent)
  t = _drive(lg, radar, t, 250)
  lg.close()

  assert radar.writes == [(RXL.mask_addr + 3, 0x82)] and radar.mask == LISTENING
  # the exact frames, in order, with nothing else sent in between
  seq = radar.sent[n_before:]
  i = next(k for k, p in enumerate(seq) if p[0] == 0xF8)
  assert seq[i - 1] == b"\xF4\x04\x00\x00" + RXL.mask_addr.to_bytes(4, "big")
  assert seq[i : i + 5] == [
    b"\xF8\x00\x01" + bytes(5),
    b"\xF7\x04" + key_for_seed(SEED) + bytes(2),
    b"\xF6\x00\x00\x00" + (RXL.mask_addr + 3).to_bytes(4, "big"),
    b"\xF0\x01\x82" + bytes(5),
    b"\xF4\x04\x00\x00" + RXL.mask_addr.to_bytes(4, "big"),
  ]
  # the firmware was checked before the write: every byte of every check region was read
  flash_read = sum(p[1] for p in seq[:i] if p[0] == 0xF4 and int.from_bytes(p[4:8], "big") < 0x40000000)
  assert flash_read == sum(n for _, n, _ in RXL.flash_checks)
  assert len(_cmds(radar, 0xF6)) == 1 and len(_cmds(radar, 0xF0)) == 1
  st = rows[-1]["rx_listen"]
  assert (st["state"], st["mask"], st["writes"], st["errors"]) == ("listening", "0x00000182", 1, 0)
  assert radar.track_reads > 250  # the track reads carry on before and after


def test_writes_again_if_the_radar_is_silenced_again_but_checks_the_firmware_once():
  lg, radar = _logger(), _Radar(SILENCED)
  t = _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 150)
  assert radar.mask == LISTENING
  radar.mask = SILENCED
  _drive(lg, radar, t, 150)
  lg.close()
  assert radar.writes == [(RXL.mask_addr + 3, 0x82)] * 2
  flash_read = sum(p[1] for p in radar.sent if p[0] == 0xF4 and int.from_bytes(p[4:8], "big") < 0x40000000)
  assert flash_read == sum(n for _, n, _ in RXL.flash_checks)
  assert len(_cmds(radar, 0xF8)) == 2 and len(_cmds(radar, 0xF7)) == 1  # second time already unlocked


def test_never_writes_to_a_different_build():
  lg, radar = _logger(), _Radar(SILENCED, wrong_flash=True)
  _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 300)
  lg.close()
  assert radar.writes == [] and not _cmds(radar, 0xF8, 0xF7, 0xF6, 0xF0)
  assert lg._rxl_enabled is False and lg._rxl_state["state"] == "disabled"
  assert "not the analysed build" in lg._rxl_state["last_err"]
  assert radar.track_reads > 200


@pytest.mark.parametrize("mask", [0x00000100, 0x00000002, 0x00000000, 0x00000103, 0x00000302, 0x00000142])
def test_never_writes_on_any_other_mask(mask):
  lg, radar = _logger(), _Radar(mask)
  _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 200)
  lg.close()
  assert all(p[0] == 0xF4 for p in radar.sent)


def test_mask_changing_between_poll_and_write_cancels_the_write():
  lg, radar = _logger(), _Radar(SILENCED)
  t = _unlock_logger(lg, 1_000_000_000)

  def back_to_normal(_i):
    if lg._rxl_stage == "mask":
      radar.mask = NORMAL

  _drive(lg, radar, t, 200, on_step=back_to_normal)
  lg.close()
  assert radar.writes == [] and not _cmds(radar, 0xF6, 0xF0)
  assert lg._rxl_state["errors"] == 0 and lg._rxl_enabled is True


@pytest.mark.parametrize("kw, cmd", [({"refuse": 0xF8}, 0xF8), ({"refuse": 0xF6}, 0xF6), ({"drop": 0xF6}, 0xF6),
                                     ({"refuse": 0xF0}, 0xF0), ({"drop": 0xF0}, 0xF0)])
def test_gives_up_after_three_failures_and_keeps_reading(kw, cmd):
  # drop 0xF6 is what a panda safety build without the write carve-out looks like from here
  lg, radar = _logger(), _Radar(SILENCED, **kw)
  _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 600)
  lg.close()
  assert len(_cmds(radar, cmd)) == xcp_mod.RX_LISTEN_MAX_ERRORS
  assert radar.writes == []
  if cmd != 0xF0:
    assert not _cmds(radar, 0xF0)  # no DOWNLOAD without an answered SET_MTA
  assert lg._rxl_enabled is False and lg._rxl_state["state"] == "disabled" and lg.state == "READY"
  n = radar.track_reads
  _drive(lg, radar, 60_000_000_000, 50)
  assert radar.track_reads > n + 40


def test_a_write_that_does_not_stick_is_an_error_and_is_bounded():
  lg, radar = _logger(), _Radar(SILENCED, sticky=False)
  _drive(lg, radar, _unlock_logger(lg, 1_000_000_000), 600)
  lg.close()
  assert len(radar.writes) == xcp_mod.RX_LISTEN_MAX_ERRORS and set(radar.writes) == {(RXL.mask_addr + 3, 0x82)}
  assert lg._rxl_enabled is False


def test_sequence_is_single_in_flight_when_pipelining():
  lg, radar = _logger(depth=3), _Radar(SILENCED)
  t = _unlock_logger(lg, 1_000_000_000)
  pending: list[bytes] = []
  for _ in range(400):
    for pkt in lg._build_ctos_locked(t):
      if pkt[0] != 0xF4 or int.from_bytes(pkt[4:8], "big") < 0x40000000:
        assert not pending, "a sequence step went out with another request outstanding"
      pending.append(pkt)
    if pending:
      head = pending.pop(0)
      if head[0] != 0xF4 or int.from_bytes(head[4:8], "big") < 0x40000000:
        assert not pending
      lg.observe_can([(t, [(XCP_DTO, radar.answer(head), XCP_BUS)])], t + 9_000_000, v_ego=0.0)
    t += 10_000_000
  lg.close()
  assert radar.writes == [(RXL.mask_addr + 3, 0x82)] and lg._rxl_state["state"] == "listening"


def test_tables_match_the_parked_tool_and_the_gate():
  tool = pytest.importorskip("openpilot.sunnypilot.selfdrive.car.honda_xcp.bosch_a_rx_listen")
  assert RXL.flash_checks == tuple((a, n, c) for a, n, c, _ in tool.FLASH_CHECKS)
  assert RXL.mask_addr == tool.GROUP_MASK_ADDR and RXL.mask_addr + 3 == tool.GROUP_MASK_LOW_BYTE_ADDR
  assert RXL.listening_mask == RXL.silenced_mask | tool.RX_GROUP_BIT and not RXL.silenced_mask & tool.TX_GROUP_BITS

  class _P:
    def __init__(self, on):
      self.on = set(on)

    def get_bool(self, k):
      return k in self.on

  cp = SimpleNamespace(brand="honda", notCar=False, passive=False, dashcamOnly=False, flags=_tgv_cp().flags)
  assert gate.rx_listen_wanted(_P({gate.KEY, gate.RX_LISTEN_KEY}), cp) is True
  assert gate.rx_listen_wanted(_P({gate.RX_LISTEN_KEY}), cp) is False
  assert gate.rx_listen_wanted(_P({gate.KEY}), cp) is False

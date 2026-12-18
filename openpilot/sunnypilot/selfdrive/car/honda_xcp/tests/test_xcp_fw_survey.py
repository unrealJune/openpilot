"""Tests for parked-only XCP Bosch-A FW survey, FW-version layout gating, and rlog reconstruction."""
from __future__ import annotations

import hashlib
import json
import threading
from types import SimpleNamespace

import pytest
import zstandard as zstd

from opendbc.car.honda.values import HondaFlags
from opendbc.car.structs import car
from openpilot.cereal import log as capnp_log
from openpilot.selfdrive.pandad import can_list_to_can_capnp
from openpilot.sunnypilot.selfdrive.car.honda_xcp.extract_xcp_survey_from_rlog import extract_survey_from_targets
import openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_fw_survey as survey_mod
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_fw_survey import (
  BANNER_LEN,
  FLASH_APP_LO,
  PAGE_SIZE,
  XcpFwSurvey,
  reconstruct_array_b_layout,
  validate_survey_cto,
)
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import (
  _ARRAY_B_LAYOUT_BY_FW,
  XCP_BUS,
  XCP_CTO,
  XCP_DTO,
  XcpRadarLogger,
  _extract_fwd_radar_fw,
  _resolve_array_b_layout_optional,
  key_for_seed,
)
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcpd import run_xcpd


def _make_cp_bytes(
  *,
  fp: str = "HONDA_ACCORD",
  radar_fw: str | None = "36802-TVA-A199",
  brand: str = "honda",
  flags: int = int(HondaFlags.BOSCH),
  passive: bool = False,
) -> bytes:
  msg = car.CarParams.new_message()
  msg.brand = brand
  msg.carFingerprint = fp
  msg.flags = flags
  msg.passive = passive
  if radar_fw is not None:
    fws = msg.init("carFw", 1)
    fws[0].ecu = car.CarParams.Ecu.fwdRadar
    fws[0].fwVersion = radar_fw.encode("ascii") + b"\x00\x00"
  return msg.to_bytes()


def _make_fake_flash_window(*, array_b_base: int, total_size: int, anchor_off: int) -> bytearray:
  """Synthesize a 4 KB or 8 KB flash buffer with realistic VLE Array B constructor instructions."""
  n_pages = ((anchor_off + 0x100) // PAGE_SIZE) + 1
  buf = bytearray(b"\xff" * (n_pages * PAGE_SIZE))

  def _encode_lis_add(addr: int, reg: int) -> bytes:
    hi = (addr >> 16) & 0xFFFF
    lo = addr & 0xFFFF
    if lo >= 0x8000:
      hi = (hi + 1) & 0xFFFF
      simm = lo - 0x10000
    else:
      simm = lo
    # VLE e_lis I16L format: op6=28 (0x70), subop in [16..19]=0xe000, imm[0:5] in [11..15], imm[5:16] in [21..31]
    w0 = 0x7000E000 | (reg << 21) | (((hi >> 11) & 0x1F) << 16) | (hi & 0x7FF)
    w1 = (7 << 26) | (reg << 21) | (reg << 16) | (simm & 0xFFFF)
    return w0.to_bytes(4, "big") + w1.to_bytes(4, "big")

  # Place 3 references to array_b_base inside [anchor_off - 0x380, anchor_off - 0x80]
  buf[anchor_off - 0x320 : anchor_off - 0x318] = _encode_lis_add(array_b_base, 12)
  buf[anchor_off - 0x180 : anchor_off - 0x178] = _encode_lis_add(array_b_base, 11)
  buf[anchor_off - 0x090 : anchor_off - 0x088] = _encode_lis_add(array_b_base, 0)
  # Anchor loop: e_cmpli cr0, r31, 40 ... e_li r4, total_size ... e_li r4, 384
  buf[anchor_off - 0x20 : anchor_off - 0x1C] = bytes.fromhex("189fa828")
  buf[anchor_off : anchor_off + 4] = bytes.fromhex("70820550" if total_size == 5456 else "70820558")
  buf[anchor_off + 8 : anchor_off + 12] = bytes.fromhex("70800180")
  return buf


class _SurveyResponder:
  """Simulates read-only XCP flash replies from a sparse page dict + 64B banner."""

  def __init__(self, banner: bytes, flash_pages: dict[int, bytes]) -> None:
    assert len(banner) == BANNER_LEN
    self.banner = banner
    self.flash_pages = flash_pages
    self.sent: list[tuple[int, bytes, int]] = []
    self.unlocked = False
    self.can_queue: list[bytes] = []
    self.seed = b"\x12\x34\x56\x78"

  def _read_flash(self, addr: int, sz: int) -> bytes:
    if FLASH_APP_LO <= addr and addr + sz <= FLASH_APP_LO + BANNER_LEN:
      off = addr - FLASH_APP_LO
      return self.banner[off : off + sz]
    page = (addr // PAGE_SIZE) * PAGE_SIZE
    off = addr - page
    raw = self.flash_pages.get(page, b"\xff" * PAGE_SIZE)
    return raw[off : off + sz]

  def send(self, addr: int, data: bytes, bus: int) -> bool:
    assert addr == XCP_CTO and bus == XCP_BUS and len(data) == 8
    pkt = bytes(data)
    self.sent.append((addr, pkt, bus))
    cmd = pkt[0]
    if cmd == 0xFF:
      rep = b"\xff\x05\x01\x08\x00\x08\x01\x01"
    elif cmd == 0xFD:
      rep = bytes([0xFF, 0x00, 0x00 if self.unlocked else 0x04, 0, 0, 0, 0, 0])
    elif cmd == 0xF8:
      rep = b"\xff\x04" + self.seed + bytes(2)
    elif cmd == 0xF7:
      assert pkt[2:6] == key_for_seed(self.seed)
      self.unlocked = True
      rep = b"\xff" + bytes(7)
    elif cmd == 0xF4:
      assert self.unlocked
      sz = pkt[1]
      mem_addr = int.from_bytes(pkt[4:8], "big")
      rep = b"\xff" + self._read_flash(mem_addr, sz)
    else:
      raise AssertionError(f"Unexpected cmd {cmd:#x}")
    self.can_queue.append(can_list_to_can_capnp([(XCP_DTO, rep, XCP_BUS)], msgtype="can", valid=True))
    return True

  def close(self) -> None:
    pass


def test_fw_layout_resolution_and_fail_closed_gate():
  assert len(_ARRAY_B_LAYOUT_BY_FW) == 18
  thr = _ARRAY_B_LAYOUT_BY_FW["36802-THR-A220"]
  assert (thr.array_b_base, thr.rec0, thr.kin_offset, thr.lat_offset) == (0x4003928C, 0x4003929C, 16, 22)
  tny = _ARRAY_B_LAYOUT_BY_FW["36802-TNY-A030"]
  assert (tny.array_b_base, tny.rec0, tny.kin_offset, tny.lat_offset) == (0x400360FC, 0x4003610C, 16, 22)
  a080 = _ARRAY_B_LAYOUT_BY_FW["36802-TLA-A080"]
  assert (a080.array_b_base, a080.rec0, a080.kin_offset, a080.lat_offset) == (0x400333E8, 0x400333F0, 18, 24)
  twa080 = _ARRAY_B_LAYOUT_BY_FW["36802-TWA-A080"]
  assert (twa080.array_b_base, twa080.rec0, twa080.kin_offset, twa080.lat_offset) == (0x40035074, 0x4003507C, 18, 24)
  twa330 = _ARRAY_B_LAYOUT_BY_FW["36802-TWA-A330"]
  assert (twa330.array_b_base, twa330.rec0, twa330.kin_offset, twa330.lat_offset) == (0x400363AC, 0x400363BC, 16, 22)
  tgv060 = _ARRAY_B_LAYOUT_BY_FW["36802-TGV-A060"]
  assert (tgv060.array_b_base, tgv060.rec0, tgv060.kin_offset, tgv060.lat_offset) == (0x400381AC, 0x400381BC, 16, 22)
  tva160 = _ARRAY_B_LAYOUT_BY_FW["36802-TVA-A160"]
  assert (tva160.array_b_base, tva160.rec0, tva160.kin_offset, tva160.lat_offset) == (0x40034F94, 0x40034F9C, 18, 24)
  for fw_name, expected in _ARRAY_B_LAYOUT_BY_FW.items():
    with car.CarParams.from_bytes(_make_cp_bytes(radar_fw=fw_name)) as cp:
      assert _extract_fwd_radar_fw(cp) == fw_name
      assert _resolve_array_b_layout_optional(cp) == expected
      lg = XcpRadarLogger(cp, sender=None, sender_lock_path=None, shm_path=None, assist_shm_path=None)
      assert lg.enabled and lg._rec0 == expected.rec0
      lg.close()

  # Verified Accord TVA-A170 resolves exact 8B-header +18/+24 layout
  a170 = _ARRAY_B_LAYOUT_BY_FW["36802-TVA-A170"]
  assert a170.array_b_base == 0x40034F94 and a170.rec0 == 0x40034F9C
  assert a170.kin_offset == 18 and a170.lat_offset == 24

  # Unmapped firmware (e.g. Accord TVA-A199) fails closed on XcpRadarLogger
  with car.CarParams.from_bytes(_make_cp_bytes(fp="HONDA_ACCORD", radar_fw="36802-TVA-A199")) as cp_unk:
    assert _extract_fwd_radar_fw(cp_unk) == "36802-TVA-A199"
    assert _resolve_array_b_layout_optional(cp_unk) is None
    lg_unk = XcpRadarLogger(cp_unk, sender=None, sender_lock_path=None, shm_path=None, assist_shm_path=None)
    assert not lg_unk.enabled and lg_unk.state == "DISABLED"
    assert XcpFwSurvey.is_eligible(cp_unk)

  # Legacy CarParams without carFw retains civic/crv support and rejects unmapped fingerprints
  assert _resolve_array_b_layout_optional(SimpleNamespace(carFingerprint="")) is not None
  assert _resolve_array_b_layout_optional(SimpleNamespace(carFingerprint="HONDA_CIVIC_BOSCH")) is not None
  crv_layout = _resolve_array_b_layout_optional(SimpleNamespace(carFingerprint="HONDA_CRV_5G"))
  assert crv_layout is not None and crv_layout.rec0 == 0x40034CB0
  assert _resolve_array_b_layout_optional(SimpleNamespace(carFingerprint="HONDA_ACCORD")) is None


@pytest.mark.parametrize(
  ("base", "total_sz", "anchor_off", "want_hdr", "want_kin", "want_lat"),
  [
    (0x40034FA0, 5456, 0x0A00, 8, 18, 24),
    (0x400371C4, 5464, 0x0912, 16, 16, 22),
    (0x40039120, 5456, 0x0800, 8, 18, 24),  # negative simm16 via e_lis 0x4004
  ],
)
def test_reconstruct_array_b_layout_variants(base, total_sz, anchor_off, want_hdr, want_kin, want_lat):
  blob = bytes(_make_fake_flash_window(array_b_base=base, total_size=total_sz, anchor_off=anchor_off))
  res = reconstruct_array_b_layout({0xA8000: blob[:PAGE_SIZE]})
  assert res is not None and res["status"] == "ok"
  assert res["array_b_base"] == hex(base)
  assert res["hdr"] == want_hdr
  assert res["rec0"] == hex(base + want_hdr)
  assert (res["kin_offset"], res["lat_offset"]) == (want_kin, want_lat)


def test_reconstruct_handles_cross_page_boundary():
  # Anchor near start of 0xA8000 (0xA8180) so [anchor - 0x400, anchor] spans back into 0xA7000
  blob = bytes(_make_fake_flash_window(array_b_base=0x40034FA0, total_size=5456, anchor_off=0x1180))
  p_prev, p_cur = blob[:PAGE_SIZE], blob[PAGE_SIZE : 2 * PAGE_SIZE]
  need = reconstruct_array_b_layout({0xA8000: p_cur})
  assert need is not None and need["status"] == "need_prev_page" and need["needed_page"] == 0xA7000
  resolved = reconstruct_array_b_layout({0xA7000: p_prev, 0xA8000: p_cur})
  assert resolved is not None and resolved["status"] == "ok"
  assert resolved["array_b_base"] == "0x40034fa0" and resolved["rec0"] == "0x40034fa8"


def test_survey_validate_cto_bounds_and_opcodes():
  assert len(validate_survey_cto(bytes([0xF4, 7, 0, 0]) + (0x00030000).to_bytes(4, "big"))) == 8
  assert len(validate_survey_cto(bytes([0xF4, 1, 0, 0]) + (0x0017FFFF).to_bytes(4, "big"))) == 8
  for bad in (
    bytes([0xF4, 6, 0, 0]) + (0x400371B4).to_bytes(4, "big"),  # SRAM forbidden
    bytes([0xF4, 1, 0, 0]) + (0x0002FFFF).to_bytes(4, "big"),
    bytes([0xF4, 2, 0, 0]) + (0x0017FFFF).to_bytes(4, "big"),  # crosses upper bound
    bytes([0xF4, 0, 0, 0]) + (0x00030000).to_bytes(4, "big"),
    bytes([0xF4, 8, 0, 0]) + (0x00030000).to_bytes(4, "big"),
    bytes([0xF0, 0, 0, 0, 0, 0, 0, 0]),  # SET_MTA / write opcodes rejected
    bytes([0xF6, 0, 0, 0, 0, 0, 0, 0]),  # SET_MTA rejected
    bytes([0xE2, 0, 0, 0, 0, 0, 0, 0]),  # DOWNLOAD rejected
  ):
    with pytest.raises(ValueError):
      validate_survey_cto(bad)


def test_survey_moving_suppression_and_rlog_roundtrip(monkeypatch, tmp_path):
  events: list[tuple[str, dict]] = []
  monkeypatch.setattr(survey_mod.cloudlog, "event", lambda name, **kw: events.append((name, kw)))

  blob = bytes(_make_fake_flash_window(array_b_base=0x40034FA0, total_size=5456, anchor_off=0x1180))
  banner = (b"\xd5\x7f\xfe{SYSB_PLUS_HONDA_MY18_ACCORD_A199_TEST").ljust(BANNER_LEN, b"\x00")
  flash_pages = {0xA7000: blob[:PAGE_SIZE], 0xA8000: blob[PAGE_SIZE : 2 * PAGE_SIZE]}
  sender = _SurveyResponder(banner, flash_pages)

  cp_bytes = _make_cp_bytes(fp="HONDA_ACCORD", radar_fw="36802-TVA-A199")
  with car.CarParams.from_bytes(cp_bytes) as cp:
    sv = XcpFwSurvey(
      cp,
      sender=sender,
      sender_lock_path=None,
      pages_to_scan=(0xA8000, 0xA9000),  # starts at 0xA8000 -> auto-backtracks to 0xA7000!
      survey_out_path=tmp_path / "backup.json",
    )
    assert sv.enabled
    t = 1_000_000_000
    sv.arm_tx(t)
    t += 600_000_000

    # Moving car must send zero frames
    sv.step_io([], t, v_ego=2.0, standstill=False)
    assert sender.sent == []

    # Parked resumes cleanly and completes banner + 0xA8000 + backtracked 0xA7000
    for _ in range(1500):
      can_in = list(sender.can_queue)
      sender.can_queue.clear()
      sv.step_io(can_in, t, v_ego=0.0, standstill=True)
      t += 15_000_000
      if sv.done:
        break

    assert sv.done and sv.status_reason == "complete"
    assert sv.reconstructed is not None
    assert sv.reconstructed["array_b_base"] == "0x40034fa0"
    assert sv.reconstructed["rec0"] == "0x40034fa8"
    assert (tmp_path / "backup.json").is_file()

    # Zero TX after completion
    sent_count = len(sender.sent)
    sv.step_io([], t + 100_000_000, v_ego=0.0, standstill=True)
    assert len(sender.sent) == sent_count
    sv.close()

  # Write captured cloudlog events into a real zstd-compressed rlog and reconstruct offline
  rlog_path = tmp_path / "00000001--abcdef0123--0" / "rlog.zst"
  rlog_path.parent.mkdir(parents=True)
  init_evt = capnp_log.Event.new_message(logMonoTime=90)
  init_evt.init("initData")
  cp_evt = capnp_log.Event.new_message(logMonoTime=100)
  with car.CarParams.from_bytes(cp_bytes) as cp:
    cp_evt.carParams = cp.as_builder()
  capnp_events = [init_evt.to_bytes(), cp_evt.to_bytes()]
  for idx, (ev_name, kw) in enumerate(events):
    msg_evt = capnp_log.Event.new_message(logMonoTime=200 + idx)
    msg_evt.logMessage = json.dumps({"msg": {"event": ev_name, **kw}})
    capnp_events.append(msg_evt.to_bytes())
  rlog_path.write_bytes(zstd.compress(b"".join(capnp_events)))

  summary = extract_survey_from_targets([str(rlog_path.parent)], export_dir=tmp_path / "out")
  assert summary["radar_fw"] == "36802-TVA-A199"
  assert summary["banner_sha256"] == hashlib.sha256(banner).hexdigest()
  assert summary["pages_count"] == 2
  rec = summary["reconstructed"]
  assert rec is not None and rec["array_b_base"] == "0x40034fa0" and rec["rec0"] == "0x40034fa8"
  assert '"36802-TVA-A199": _ArrayBLayout(' in str(summary["layout_snippet"])
  assert (tmp_path / "out" / "flash_000a7000.bin").read_bytes() == flash_pages[0xA7000]
  assert (tmp_path / "out" / "flash_000a8000.bin").read_bytes() == flash_pages[0xA8000]

  # Corrupt sha256 inside rlog payload -> extractor must reject
  bad_evt = capnp_log.Event.new_message(logMonoTime=999)
  _, page_kw = next((n, k) for n, k in events if n == "xcp_fw_survey_page")
  bad_kw = dict(page_kw, sha256="0" * 64)
  bad_evt.logMessage = json.dumps({"msg": {"event": "xcp_fw_survey_page", **bad_kw}})
  bad_path = tmp_path / "bad_rlog.zst"
  bad_path.write_bytes(zstd.compress(bad_evt.to_bytes()))
  with pytest.raises(ValueError, match="SHA256 mismatch"):
    extract_survey_from_targets([str(bad_path)])


def test_run_xcpd_invokes_survey_for_unknown_fw(monkeypatch, tmp_path):
  events: list[tuple[str, dict]] = []
  monkeypatch.setattr(survey_mod.cloudlog, "event", lambda name, **kw: events.append((name, kw)))
  monkeypatch.setattr(survey_mod, "SURVEY_CTOR_PAGES", (0xA8000, 0xA9000))

  blob = bytes(_make_fake_flash_window(array_b_base=0x40034FA0, total_size=5456, anchor_off=0x0900))
  banner = (b"\xd5\x7f\xfe{SYSB_PLUS_HONDA_MY18_ACCORD_A199_XCPD").ljust(BANNER_LEN, b"\x00")
  sender = _SurveyResponder(banner, {0xA8000: blob[:PAGE_SIZE]})

  stop = threading.Event()
  clock = [1_000_000_000]
  cycles = [0]
  car_state_sent = [False]

  class _MsgMod:
    def sub_sock(self, topic: str, **_kw):
      return topic

    def PubMaster(self, topics: list[str]):
      return SimpleNamespace(send=lambda *_a, **_k: None)

    def recv_one_or_none(self, sock: str):
      if sock == "carState" and not car_state_sent[0]:
        car_state_sent[0] = True
        return SimpleNamespace(carState=SimpleNamespace(vEgo=0.0, standstill=True))
      return None

    def drain_sock_raw(self, sock: str, wait_for_one: bool = False):
      assert sock == "can"
      cycles[0] += 1
      clock[0] += 600_000_000 if cycles[0] == 1 else 15_000_000
      out = list(sender.can_queue)
      sender.can_queue.clear()
      if cycles[0] >= 800:
        stop.set()
      return out

  class _Params:
    def __init__(self, cp_bytes: bytes) -> None:
      self._cp = cp_bytes

    def get_bool(self, key: str) -> bool:
      return key == "HondaXcpRadar"

    def get(self, key: str, *_args, **_kwargs):
      return self._cp if key == "CarParams" else None

  cp_bytes = _make_cp_bytes(fp="HONDA_ACCORD", radar_fw="36802-TVA-A199")
  run_xcpd(
    params=_Params(cp_bytes),
    messaging_mod=_MsgMod(),
    stop_event=stop,
    clock_ns=lambda: clock[0],
    sender_lock_path=tmp_path / "xcp.lock",
    shm_path=None,
    assist_shm_path=None,
    exit_if_disabled=True,
    poll_sleep_s=0.001,
    sender=sender,
  )
  # Wait exited cleanly once survey.done became True
  assert cycles[0] < 700
  done_evs = [kw for name, kw in events if name == "xcp_fw_survey_done"]
  assert len(done_evs) == 1 and done_evs[0]["status"] == "complete"
  assert done_evs[0]["reconstructed"]["array_b_base"] == "0x40034fa0"
  # Every 0xF4 read stayed strictly inside application flash (no SRAM Array B reads)
  for _a, pkt, _b in sender.sent:
    validate_survey_cto(pkt)


class _DeadRegionResponder(_SurveyResponder):
  """Silently drops SHORT_UPLOADs that overlap [lo, hi), like a radar with an unreadable flash region."""

  def __init__(self, banner: bytes, flash_pages: dict[int, bytes], dead: tuple[int, int]) -> None:
    super().__init__(banner, flash_pages)
    self.dead = dead

  def send(self, addr: int, data: bytes, bus: int) -> bool:
    pkt = bytes(data)
    if pkt[0] == 0xF4:
      mem_addr = int.from_bytes(pkt[4:8], "big")
      if mem_addr < self.dead[1] and mem_addr + pkt[1] > self.dead[0]:
        self.sent.append((addr, pkt, bus))
        return True  # no reply -> survey times out on this chunk
    return super().send(addr, data, bus)


def test_survey_midpage_failure_abandons_page_and_records_later_page(monkeypatch, tmp_path):
  events: list[tuple[str, dict]] = []
  monkeypatch.setattr(survey_mod.cloudlog, "event", lambda name, **kw: events.append((name, kw)))

  blob = bytes(_make_fake_flash_window(array_b_base=0x40034FA0, total_size=5456, anchor_off=0x0900))
  banner = (b"\xd5\x7f\xfe{SYSB_PLUS_HONDA_MY18_ACCORD_A199_DEAD").ljust(BANNER_LEN, b"\x00")
  sender = _DeadRegionResponder(banner, {0xA8000: blob[:PAGE_SIZE]}, dead=(0xA7B80, 0xA7C00))
  out = tmp_path / "backup.json"

  with car.CarParams.from_bytes(_make_cp_bytes(fp="HONDA_ACCORD", radar_fw="36802-TVA-A199")) as cp:
    sv = XcpFwSurvey(
      cp, sender=sender, sender_lock_path=None, pages_to_scan=(0xA7000, 0xA8000), survey_out_path=out
    )
    t = 1_000_000_000
    sv.arm_tx(t)
    t += 600_000_000
    for _ in range(20000):
      can_in = list(sender.can_queue)
      sender.can_queue.clear()
      sv.step_io(can_in, t, v_ego=0.0, standstill=True)
      t += 15_000_000
      if sv.done:
        break

    assert sv.done
    assert sv.status_reason == "complete"  # 0xA8000 alone yielded the anchor; failed page did not abort the run
    assert sv._failed_pages == [0xA7000]
    assert 0xA8000 in sv._pages and 0xA7000 not in sv._pages
    assert sv._cur_page is None and not sv._cur_page_buf
    saved = json.loads(out.read_text())
    assert saved["failed_pages"] == ["0xa7000"]
    assert [p["page_addr"] for p in saved["pages"]] == ["0xa8000"]
    done = [kw for n, kw in events if n == "xcp_fw_survey_done"]
    assert done and done[-1]["failed_pages"] == ["0xa7000"]
    sv.close()


def test_survey_all_pages_unreadable_finalizes_partial_not_abort(monkeypatch, tmp_path):
  monkeypatch.setattr(survey_mod.cloudlog, "event", lambda name, **kw: None)
  banner = (b"\xd5\x7f\xfe{SYSB_PLUS_HONDA_MY18_ACCORD_A199_DEAD").ljust(BANNER_LEN, b"\x00")
  sender = _DeadRegionResponder(banner, {}, dead=(0xA7000, 0xA9000))
  out = tmp_path / "backup.json"
  with car.CarParams.from_bytes(_make_cp_bytes(fp="HONDA_ACCORD", radar_fw="36802-TVA-A199")) as cp:
    sv = XcpFwSurvey(
      cp, sender=sender, sender_lock_path=None, pages_to_scan=(0xA7000, 0xA8000), survey_out_path=out
    )
    t = 1_000_000_000
    sv.arm_tx(t)
    t += 600_000_000
    for _ in range(20000):
      can_in = list(sender.can_queue)
      sender.can_queue.clear()
      sv.step_io(can_in, t, v_ego=0.0, standstill=True)
      t += 15_000_000
      if sv.done:
        break
    assert sv.done and sv.status_reason == "complete_partial"
    assert sv._failed_pages == [0xA7000, 0xA8000]
    saved = json.loads(out.read_text())
    assert saved["status"] == "complete_partial" and saved["pages"] == [] and saved["banner_sha256"]
    sv.close()

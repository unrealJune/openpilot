"""Tests for openpilot.sunnypilot.selfdrive.car.honda_xcp.enable_bosch_a_xcp."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import openpilot.sunnypilot.selfdrive.car.honda_xcp.enable_bosch_a_xcp as tool


def _make_fake_flash_window(*, array_b_base: int, total_size: int, anchor_off: int) -> bytearray:
  """Synthesize a 4 KB or 8 KB flash buffer with realistic VLE Array B constructor instructions."""
  n_pages = ((anchor_off + 0x100) // tool.PAGE_SIZE) + 1
  buf = bytearray(b"\xff" * (n_pages * tool.PAGE_SIZE))

  def _encode_lis_add(addr: int, reg: int) -> bytes:
    hi = (addr >> 16) & 0xFFFF
    lo = addr & 0xFFFF
    if lo >= 0x8000:
      hi = (hi + 1) & 0xFFFF
      simm = lo - 0x10000
    else:
      simm = lo
    w0 = 0x7000E000 | (reg << 21) | (((hi >> 11) & 0x1F) << 16) | (hi & 0x7FF)
    w1 = (7 << 26) | (reg << 21) | (reg << 16) | (simm & 0xFFFF)
    return w0.to_bytes(4, "big") + w1.to_bytes(4, "big")

  buf[anchor_off - 0x320 : anchor_off - 0x318] = _encode_lis_add(array_b_base, 12)
  buf[anchor_off - 0x180 : anchor_off - 0x178] = _encode_lis_add(array_b_base, 11)
  buf[anchor_off - 0x090 : anchor_off - 0x088] = _encode_lis_add(array_b_base, 0)
  buf[anchor_off - 0x20 : anchor_off - 0x1C] = bytes.fromhex("189fa828")
  buf[anchor_off : anchor_off + 4] = bytes.fromhex("70820550" if total_size == 5456 else "70820558")
  buf[anchor_off + 8 : anchor_off + 12] = bytes.fromhex("70800180")
  return buf


class _FakeRadar:
  """Simulates Honda Bosch-A UDS ISO-TP (with FC BS/WAIT + 0x78 ResponsePending) and XCP."""

  def __init__(
    self,
    *,
    fw: str,
    fd07: bytes,
    flash_pages: dict[int, bytes] | None = None,
    banner: bytes | None = None,
    fc_bs: int = 3,
    fc_waits: int = 1,
    pending_count: int = 2,
    tuple_len: int = 4,
    passive_frames: list[tuple] | None = None,
    ignition_line: bool = True,
    fail_write_midway: bool = False,
    drop_upload_from: int | None = None,
    drop_range: tuple[int, int] | None = None,
    heartbeat_timeout_frames: int | None = None,
    xcp_reset_after_uploads: int | None = None,
  ) -> None:
    self.fw = fw
    self.fd07 = bytearray(fd07)
    self.enable_idx = tool.fd07_enable_index(fd07) if len(fd07) in (47, 48) else 7
    self.banner = (banner or (b"\xd5\x7f\xfe{SYSB_TEST_" + fw.encode("ascii"))).ljust(tool.BANNER_LEN, b"\x00")
    self.flash_pages = dict(flash_pages or {})
    self.fc_bs = fc_bs
    self.fc_waits = fc_waits
    self.pending_count = pending_count
    self.tuple_len = tuple_len
    self.passive_frames = list(passive_frames or [])
    self._passive_drained = False
    self.ignition_line = ignition_line
    self.fail_write_midway = fail_write_midway
    self.drop_upload_from = drop_upload_from  # SHORT_UPLOADs at/after this addr get no reply (simulated silent region)

    self.drop_range = drop_range  # SHORT_UPLOADs overlapping [lo, hi) get no reply; pages above hi stay readable
    # After this many SHORT_UPLOADs the radar drops its XCP session once: uploads go unanswered until the
    # client connects and unlocks again.
    self.xcp_reset_after_uploads = xcp_reset_after_uploads
    self.uploads = 0

    self.bootstub = False
    self.safety_mode = tool.SAFETY_SILENT
    self.safety_history: list[int] = []
    self.heartbeats = 0
    # Panda firmware goes SAFETY_SILENT when the host stops heartbeating. Modeled by frame
    # count (deterministic) instead of the real 5 s wall clock.
    self.heartbeat_timeout_frames = heartbeat_timeout_frames
    self._frames_since_hb = 0
    self.closed = False

    self.session = 0x01
    self.uds_unlocked = False
    self.uds_seed = bytes.fromhex("985fc798")
    self.xcp_connected = False
    self.xcp_unlocked = False
    self.xcp_seed = b"\x12\x34\x56\x78"
    self.nvm_writes = 0
    self.sent_frames: list[tuple[int, bytes, int]] = []

    self._rx_queue: list[tuple] = []
    self._tx_buf = bytearray()
    self._tx_expected = 0
    self._tx_seq = 1
    self._tx_in_block = 0
    self._out_chunks: list[bytes] = []

  def _read_flash(self, addr: int, sz: int) -> bytes:
    if tool.FLASH_APP_LO <= addr and addr + sz <= tool.FLASH_APP_LO + tool.BANNER_LEN:
      off = addr - tool.FLASH_APP_LO
      return self.banner[off : off + sz]
    page = (addr // tool.PAGE_SIZE) * tool.PAGE_SIZE
    off = addr - page
    raw = self.flash_pages.get(page, b"\xff" * tool.PAGE_SIZE)
    return raw[off : off + sz]

  def _enqueue(self, addr: int, data: bytes, bus: int = tool.DEFAULT_BUS) -> None:
    if self.tuple_len == 4:
      self._rx_queue.append((addr, 0, bytes(data), bus))
    else:
      self._rx_queue.append((addr, bytes(data), bus))

  def _send_uds_payload(self, payload: bytes) -> None:
    if len(payload) <= 7:
      self._enqueue(tool.UDS_RX, bytes([len(payload)]) + payload + bytes(7 - len(payload)))
      return
    total = len(payload)
    ff = bytes([0x10 | ((total >> 8) & 0x0F), total & 0xFF]) + payload[:6]
    self._enqueue(tool.UDS_RX, ff)
    self._out_chunks = []
    pos = 6
    seq = 1
    while pos < total:
      chunk = payload[pos : pos + 7]
      self._out_chunks.append((bytes([0x20 | (seq & 0x0F)]) + chunk).ljust(8, b"\x00"))
      pos += len(chunk)
      seq = (seq + 1) & 0x0F

  def set_safety_mode(self, mode: int) -> None:
    self.safety_mode = int(mode)
    self.safety_history.append(self.safety_mode)

  def health(self) -> dict:
    return {"ignition_line": self.ignition_line, "ignition_can": False}

  def send_heartbeat(self, engaged: bool = False) -> None:
    self.heartbeats += 1
    self._frames_since_hb = 0

  def close(self) -> None:
    self.closed = True

  def can_recv(self) -> list[tuple]:
    if self.safety_mode == tool.SAFETY_SILENT and self.passive_frames:
      if not self._passive_drained:
        self._passive_drained = True
        return []
      out = list(self.passive_frames)
      self.passive_frames.clear()
      return out
    out = list(self._rx_queue)
    self._rx_queue.clear()
    return out

  def can_send(self, addr: int, data: bytes, bus: int) -> None:
    pkt = bytes(data)
    self.sent_frames.append((addr, pkt, bus))
    if self.heartbeat_timeout_frames is not None:
      self._frames_since_hb += 1
      if self._frames_since_hb > self.heartbeat_timeout_frames:
        self.safety_mode = tool.SAFETY_SILENT
    if self.safety_mode != tool.SAFETY_ALLOUTPUT or bus != tool.DEFAULT_BUS:
      return
    if addr == tool.UDS_TX:
      self._handle_uds_frame(pkt)
    elif addr == tool.XCP_TX:
      self._handle_xcp_frame(pkt)

  def _handle_uds_frame(self, pkt: bytes) -> None:
    pci = pkt[0] & 0xF0
    if pci == 0x00:
      n = pkt[0] & 0x0F
      self._process_uds_request(pkt[1 : 1 + n])
    elif pci == 0x10:
      self._tx_expected = ((pkt[0] & 0x0F) << 8) | pkt[1]
      self._tx_buf = bytearray(pkt[2:])
      self._tx_seq = 1
      self._tx_in_block = 0
      for _ in range(self.fc_waits):
        self._enqueue(tool.UDS_RX, b"\x31\x00\x00" + bytes(5))
      self._enqueue(tool.UDS_RX, bytes([0x30, self.fc_bs, 0x00]) + bytes(5))
    elif pci == 0x20:
      assert (pkt[0] & 0x0F) == (self._tx_seq & 0x0F)
      self._tx_seq = (self._tx_seq + 1) & 0x0F
      self._tx_buf.extend(pkt[1:])
      self._tx_in_block += 1
      if len(self._tx_buf) >= self._tx_expected:
        self._process_uds_request(bytes(self._tx_buf[: self._tx_expected]))
      elif self.fc_bs > 0 and self._tx_in_block >= self.fc_bs:
        self._tx_in_block = 0
        self._enqueue(tool.UDS_RX, bytes([0x30, self.fc_bs, 0x00]) + bytes(5))
    elif pci == 0x30 and (pkt[0] & 0x0F) == 0:
      for cf in self._out_chunks:
        self._enqueue(tool.UDS_RX, cf)
      self._out_chunks = []

  def _process_uds_request(self, req: bytes) -> None:
    if req == b"\x22\xf1\x81":
      self._send_uds_payload(b"\x62\xf1\x81" + self.fw.encode("ascii"))
    elif req == b"\x10\x60":
      self.session = 0x60
      self._send_uds_payload(b"\x50\x60")
    elif req == b"\x10\x01":
      self.session = 0x01
      self.uds_unlocked = False
      self._send_uds_payload(b"\x50\x01")
    elif req == b"\x27\x61":
      assert self.session == 0x60
      self._send_uds_payload(b"\x67\x61" + self.uds_seed)
    elif req[:2] == b"\x27\x62":
      assert self.session == 0x60
      if req[2:] != tool.key31(self.uds_seed):
        self._send_uds_payload(b"\x7f\x27\x35")
      else:
        self.uds_unlocked = True
        self._send_uds_payload(b"\x67\x62")
    elif req == b"\x22\xfd\x07":
      if self.session != 0x60 or not self.uds_unlocked:
        self._send_uds_payload(b"\x7f\x22\x33")
      else:
        self._send_uds_payload(b"\x62\xfd\x07" + bytes(self.fd07))
    elif req[:3] == b"\x2e\xfd\x07":
      if self.session != 0x60 or not self.uds_unlocked:
        self._send_uds_payload(b"\x7f\x2e\x33")
        return
      if self.fail_write_midway:
        self._send_uds_payload(b"\x7f\x2e\x72")
        return
      for _ in range(self.pending_count):
        self._send_uds_payload(b"\x7f\x2e\x78")
      self.fd07 = bytearray(req[3:])
      self.nvm_writes += 1
      self._send_uds_payload(b"\x6e\xfd\x07")
    else:
      self._send_uds_payload(bytes([0x7F, req[0], 0x11]))

  def _handle_xcp_frame(self, pkt: bytes) -> None:
    if self.fd07[self.enable_idx] != 1:
      return
    cmd = pkt[0]
    if cmd == 0xFF:
      self.xcp_connected = True
      self._enqueue(tool.XCP_RX, b"\xff\x05\x01\x08\x00\x08\x01\x01")
    elif cmd == 0xFE:
      self.xcp_connected = False
      self.xcp_unlocked = False
      self._enqueue(tool.XCP_RX, b"\xff" + bytes(7))
    elif cmd == 0xFD:
      prot = 0x00 if self.xcp_unlocked else 0x04
      self._enqueue(tool.XCP_RX, bytes([0xFF, 0x00, prot, 0, 0, 0]))
    elif cmd == 0xF8:
      self._enqueue(tool.XCP_RX, b"\xff\x04" + self.xcp_seed + bytes(2))
    elif cmd == 0xF7:
      assert pkt[2:6] == tool.key_for_seed(self.xcp_seed)
      self.xcp_unlocked = True
      self._enqueue(tool.XCP_RX, b"\xff" + bytes(7))
    elif cmd == 0xF4:
      self.uploads += 1
      if self.xcp_reset_after_uploads is not None:
        if self.uploads == self.xcp_reset_after_uploads:
          self.xcp_connected = False
          self.xcp_unlocked = False
        if not self.xcp_unlocked:
          return
      assert self.xcp_unlocked
      sz = pkt[1]
      addr = int.from_bytes(pkt[4:8], "big")
      if self.drop_upload_from is not None and addr + sz > self.drop_upload_from:
        return  # silent: no XCP_RX reply, so the client times out on this chunk
      if self.drop_range is not None and addr < self.drop_range[1] and addr + sz > self.drop_range[0]:
        return
      self._enqueue(tool.XCP_RX, (b"\xff" + self._read_flash(addr, sz)).ljust(8, b"\x00"))
    else:
      raise AssertionError(f"Unexpected XCP cmd 0x{cmd:02x}")


def _run(radar: _FakeRadar, argv: list[str]) -> dict:
  return tool.run(argv, panda=radar, skip_proc_check=True, passive_listen_s=0.01, post_write_wait_s=0.01)


def test_keys_and_fd07_enable_index_golden():
  seed = bytes.fromhex("985fc798")
  xored = (int.from_bytes(seed, "big") ^ 0xB21ACD23).to_bytes(4, "big")
  assert tool.key31(seed) == bytes([xored[1], xored[3], xored[0], xored[2]])
  assert len(tool.key_for_seed(bytes.fromhex("12345678"))) == 4
  assert tool.fd07_enable_index(bytes(48)) == 7
  assert tool.fd07_enable_index(bytes(47)) == 6
  with pytest.raises(ValueError):
    tool.fd07_enable_index(bytes(46))


def test_enable_backup_idempotency_disable_and_restore(tmp_path):
  fd07_init = bytes.fromhex("010d271821" + "00" * 43)
  radar = _FakeRadar(fw="36802-TBA-A150", fd07=fd07_init, tuple_len=4)
  bdir = tmp_path / "backups"

  st = _run(radar, ["--status", "--backup-dir", str(bdir)])
  assert st["xcp_pre_connect"] is None
  assert st["fd07_before_val"] == 0
  assert st["wrote_fd07"] is False
  assert radar.nvm_writes == 0
  assert radar.session == 0x01 and radar.safety_mode == tool.SAFETY_SILENT

  en = _run(radar, ["--enable", "--parked", "--backup-dir", str(bdir)])
  assert en["wrote_fd07"] is True
  assert radar.nvm_writes == 1
  assert radar.fd07[7] == 1
  assert "SYSB_TEST_36802-TBA-A150" in en["banner_ascii"]
  factory_path = Path(en["factory_backup_path"])
  ts_backup = Path(en["backup_path"])
  assert factory_path.is_file() and ts_backup.is_file()
  assert bytes.fromhex(json.loads(factory_path.read_text())["original_hex"]) == fd07_init

  en2 = _run(radar, ["--enable", "--parked", "--backup-dir", str(bdir)])
  assert en2["wrote_fd07"] is False
  assert radar.nvm_writes == 1
  assert bytes.fromhex(json.loads(factory_path.read_text())["original_hex"]) == fd07_init

  dis = _run(radar, ["--disable", "--parked", "--backup-dir", str(bdir)])
  assert dis["wrote_fd07"] is True
  assert radar.nvm_writes == 2
  assert radar.fd07[7] == 0
  assert dis["xcp_post_connect"] is None

  _run(radar, ["--enable", "--parked", "--backup-dir", str(bdir)])
  assert radar.fd07[7] == 1
  res = _run(radar, ["--restore", str(factory_path), "--parked", "--backup-dir", str(bdir)])
  assert res["wrote_fd07"] is True
  assert bytes(radar.fd07) == fd07_init
  assert res["xcp_post_connect"] is None


def test_tla_47byte_fd07_uses_index_6(tmp_path):
  radar = _FakeRadar(fw="36802-TLA-A070", fd07=bytes(47), tuple_len=3)
  res = _run(radar, ["--enable", "--parked", "--backup-dir", str(tmp_path / "bk")])
  assert res["enable_byte_idx"] == 6
  assert radar.fd07[6] == 1 and radar.fd07[7] == 0


def test_safety_gates_and_failure_cleanup(tmp_path):
  fd07 = bytes(48)
  moving_frame = (0x158, 0, (1234).to_bytes(2, "big") + bytes(6), tool.DEFAULT_BUS)
  radar_moving = _FakeRadar(fw="36802-TBA-A150", fd07=fd07, passive_frames=[moving_frame])
  with pytest.raises(RuntimeError, match="Vehicle moving"):
    _run(radar_moving, ["--enable", "--parked", "--backup-dir", str(tmp_path)])
  assert tool.SAFETY_ALLOUTPUT not in radar_moving.safety_history

  radar = _FakeRadar(fw="36802-TBA-A150", fd07=fd07)
  with pytest.raises(RuntimeError, match="--parked"):
    _run(radar, ["--enable"])

  radar_bad_fw = _FakeRadar(fw="00000-XXX-0000", fd07=fd07)
  with pytest.raises(RuntimeError, match="36802-"):
    _run(radar_bad_fw, ["--status"])
  assert radar_bad_fw.session == 0x01 and radar_bad_fw.safety_mode == tool.SAFETY_SILENT

  bad_fd07 = bytearray(48)
  bad_fd07[7] = 0xFF
  radar_bad_val = _FakeRadar(fw="36802-TBA-A150", fd07=bytes(bad_fd07))
  with pytest.raises(RuntimeError, match="0xff"):
    _run(radar_bad_val, ["--enable", "--parked", "--backup-dir", str(tmp_path)])

  radar_fail = _FakeRadar(fw="36802-TBA-A150", fd07=fd07, fail_write_midway=True)
  with pytest.raises(RuntimeError, match="7f2e72"):
    _run(radar_fail, ["--enable", "--parked", "--backup-dir", str(tmp_path)])
  assert radar_fail.session == 0x01 and radar_fail.safety_mode == tool.SAFETY_SILENT


def test_enable_and_survey_synthetic_vle_variants(tmp_path):
  # 1. 16-byte header (5464 B, kin=+16, lat=+22, 48B FD07) in 0xA8000
  blob_16 = bytes(_make_fake_flash_window(array_b_base=0x400371A4, total_size=5464, anchor_off=0x0900))
  radar_16 = _FakeRadar(
    fw="36802-TBA-A160",
    fd07=bytes(48),
    flash_pages={0xA8000: blob_16[: tool.PAGE_SIZE]},
  )
  out_16 = tmp_path / "tba_survey.json"
  res_16 = _run(
    radar_16,
    ["--enable", "--parked", "--survey", "--backup-dir", str(tmp_path / "bk16"), "--survey-out", str(out_16)],
  )
  assert res_16["wrote_fd07"] is True
  rec_16 = json.loads(out_16.read_text())["reconstructed"]
  assert rec_16["array_b_base"] == "0x400371a4"
  assert rec_16["hdr"] == 16 and rec_16["rec0"] == "0x400371b4"
  assert rec_16["kin_offset"] == 16 and rec_16["lat_offset"] == 22

  # 2. 8-byte header (5456 B, kin=+18, lat=+24, 47B FD07) with cross-page backtrack 0xA8180 -> 0xA7000
  blob_8 = bytes(_make_fake_flash_window(array_b_base=0x40034CA8, total_size=5456, anchor_off=0x1180))
  radar_8 = _FakeRadar(
    fw="36802-TLA-A070",
    fd07=bytes(47),
    flash_pages={0xA7000: blob_8[: tool.PAGE_SIZE], 0xA8000: blob_8[tool.PAGE_SIZE : 2 * tool.PAGE_SIZE]},
  )
  out_8 = tmp_path / "tla_survey.json"
  res_8 = _run(
    radar_8,
    ["--enable", "--parked", "--survey", "--backup-dir", str(tmp_path / "bk8"), "--survey-out", str(out_8)],
  )
  assert res_8["enable_byte_idx"] == 6
  saved_8 = json.loads(out_8.read_text())
  rec_8 = saved_8["reconstructed"]
  assert rec_8["array_b_base"] == "0x40034ca8"
  assert rec_8["hdr"] == 8 and rec_8["rec0"] == "0x40034cb0"
  assert rec_8["kin_offset"] == 18 and rec_8["lat_offset"] == 24
  assert len(saved_8["pages"]) == 2
  for p in saved_8["pages"]:
    assert len(p["sha256"]) == 64 and hashlib.sha256(b"").name == "sha256"

  # 3. --survey-only on an already-enabled radar makes 0 NVM writes and validates every CTO
  out_only = tmp_path / "survey_only.json"
  pre_writes = radar_8.nvm_writes
  res_only = _run(radar_8, ["--survey-only", "--survey-out", str(out_only)])
  assert radar_8.nvm_writes == pre_writes
  assert res_only["survey"]["reconstructed"]["array_b_base"] == "0x40034ca8"
  for addr, pkt, _bus in radar_8.sent_frames:
    if addr == tool.XCP_TX:
      tool.validate_xcp_cto(pkt)


def test_survey_partial_on_midpage_timeout_is_not_fatal(tmp_path, monkeypatch):
  # A SHORT_UPLOAD that never answers mid-page (observed on the car at ~0xa7b80) must
  # not abort the run: the enable/flash already succeeded, so run() returns normally
  # (=> main() exit 0) and a PARTIAL survey JSON is written with incomplete=True.
  monkeypatch.setattr(tool, "SURVEY_READ_TIMEOUT", 0.02)
  monkeypatch.setattr(tool, "SURVEY_READ_RETRIES", 2)
  monkeypatch.setattr(tool, "SURVEY_READ_PACE", 0.0)

  blob_8 = bytes(_make_fake_flash_window(array_b_base=0x40034CA8, total_size=5456, anchor_off=0x1180))
  radar = _FakeRadar(
    fw="36802-TLA-A070",
    fd07=bytes(47),
    flash_pages={0xA7000: blob_8[: tool.PAGE_SIZE], 0xA8000: blob_8[tool.PAGE_SIZE : 2 * tool.PAGE_SIZE]},
    drop_upload_from=0xA7B80,  # first survey page is 0xA7000; go silent partway through it
  )
  out = tmp_path / "partial_survey.json"
  res = _run(  # must NOT raise
    radar,
    ["--enable", "--parked", "--survey", "--backup-dir", str(tmp_path / "bk"), "--survey-out", str(out)],
  )
  assert res["wrote_fd07"] is True  # enable still completed
  saved = json.loads(out.read_text())
  assert saved["incomplete"] is True
  assert saved["survey_error"]["page_addr"] == "0xa7000"
  assert saved["banner_sha256"]  # banner (below the drop addr) was still read


def test_survey_skips_unreadable_page_and_records_later_pages(tmp_path, monkeypatch):
  # A dead region part-way through the first page must not zero the survey: that page is
  # abandoned, listed in failed_pages, and the later (readable) pages are still recorded.
  monkeypatch.setattr(tool, "SURVEY_READ_TIMEOUT", 0.02)
  monkeypatch.setattr(tool, "SURVEY_READ_RETRIES", 2)
  monkeypatch.setattr(tool, "SURVEY_READ_PACE", 0.0)

  blob_8 = bytes(_make_fake_flash_window(array_b_base=0x40034CA8, total_size=5456, anchor_off=0x1180))
  radar = _FakeRadar(
    fw="36802-TLA-A070",
    fd07=bytes(47),
    flash_pages={0xA7000: blob_8[: tool.PAGE_SIZE], 0xA8000: blob_8[tool.PAGE_SIZE : 2 * tool.PAGE_SIZE]},
    drop_range=(0xA7B80, 0xA7C00),  # dead window inside page 0xA7000 only
  )
  out = tmp_path / "skip_survey.json"
  res = _run(
    radar,
    ["--enable", "--parked", "--survey", "--backup-dir", str(tmp_path / "bk"), "--survey-out", str(out)],
  )
  assert res["wrote_fd07"] is True
  saved = json.loads(out.read_text())
  assert saved["incomplete"] is True
  assert saved["survey_error"]["page_addr"] == "0xa7000"
  assert "0xa7000" in [f["page_addr"] for f in saved["failed_pages"]]
  captured = [p["page_addr"] for p in saved["pages"]]
  assert "0xa7000" not in captured
  assert "0xa8000" in captured


def test_survey_page_overrides_default_unchanged():
  args = tool.parse_args(["--enable", "--parked", "--survey"])
  assert args.survey_pages is None and args.survey_scan is None
  assert tool.survey_pages_from_args(args) == tool.SURVEY_CTOR_PAGES


def test_survey_pages_hex_parse():
  args = tool.parse_args(["--survey-only", "--survey-pages", "0x31000, 0x40000,0x17F000"])
  assert tool.survey_pages_from_args(args) == (0x31000, 0x40000, 0x17F000)


def test_survey_scan_expansion_and_default_step():
  args = tool.parse_args(["--survey-only", "--survey-scan", "0x30000", "0x33000"])
  assert tool.survey_pages_from_args(args) == (0x30000, 0x31000, 0x32000)
  args = tool.parse_args(["--survey-only", "--survey-scan", "0x30000", "0x38000", "0x4000"])
  assert tool.survey_pages_from_args(args) == (0x30000, 0x34000)
  # HI is exclusive and the last page must still fit below FLASH_APP_HI
  assert tool.expand_survey_scan(0x17F000, 0x180000) == (0x17F000,)


@pytest.mark.parametrize(
  "argv",
  [
    ["--survey-only", "--survey-pages", "0x2F000"],  # below FLASH_APP_LO
    ["--survey-only", "--survey-pages", "0x180000"],  # at FLASH_APP_HI (page would overrun)
    ["--survey-only", "--survey-pages", "0x31080"],  # misaligned
    ["--survey-only", "--survey-pages", "zzz"],
    ["--survey-only", "--survey-scan", "0x30000", "0x181000"],  # runs past FLASH_APP_HI
    ["--survey-only", "--survey-scan", "0x30000", "0x32000", "0x800"],  # step not page multiple
    ["--survey-only", "--survey-scan", "0x32000", "0x30000"],  # LO >= HI
    ["--survey-only", "--survey-scan", "0x30000"],  # missing HI
    ["--survey-only", "--survey-pages", "0x31000", "--survey-scan", "0x30000", "0x31000"],  # both
    ["--enable", "--parked", "--survey-pages", "0x31000"],  # needs --survey
  ],
)
def test_survey_override_rejects_bad_input(argv):
  with pytest.raises(SystemExit):
    tool.parse_args(argv)


def test_survey_override_reaches_flash_survey(tmp_path, monkeypatch):
  seen: list[tuple[int, ...]] = []

  def fake_survey(xcp, *, radar_fw, out_path, pages_to_scan=tool.SURVEY_CTOR_PAGES):
    seen.append(tuple(pages_to_scan))
    return {"pages": [], "incomplete": False, "banner_ascii": "", "reconstructed": None}

  monkeypatch.setattr(tool, "run_flash_survey", fake_survey)
  radar = _FakeRadar(fw="36802-THR-A220", fd07=bytes(47), flash_pages={})
  _run(radar, ["--enable", "--parked", "--survey", "--survey-scan", "0x30000", "0x32000", "--backup-dir", str(tmp_path / "bk")])
  assert seen == [(0x30000, 0x31000)]


def _survey_only_after_enable(tmp_path, monkeypatch, radar):
  monkeypatch.setattr(tool, "SURVEY_READ_TIMEOUT", 0.01)
  monkeypatch.setattr(tool, "SURVEY_READ_RETRIES", 2)
  monkeypatch.setattr(tool, "SURVEY_READ_PACE", 0.0)
  monkeypatch.setattr(tool, "HEARTBEAT_INTERVAL_S", 0.0)  # heartbeat every frame under the fake
  out = tmp_path / "hb_survey.json"
  _run(radar, ["--enable", "--parked", "--survey", "--backup-dir", str(tmp_path / "bk"), "--survey-out", str(out)])
  return json.loads(out.read_text())


def test_survey_keeps_panda_alive_with_heartbeats(tmp_path, monkeypatch):
  # Field failure (THR-A220, TWA-A080): with pandad stopped, the panda went SILENT ~5 s into
  # the survey and every later page timed out. The fake drops to SILENT after 50 frames with
  # no heartbeat; a two-page survey (~1,200 frames) must still complete.
  blob_8 = bytes(_make_fake_flash_window(array_b_base=0x40034CA8, total_size=5456, anchor_off=0x1180))
  radar = _FakeRadar(
    fw="36802-TLA-A070",
    fd07=bytes(47),
    flash_pages={0xA7000: blob_8[: tool.PAGE_SIZE], 0xA8000: blob_8[tool.PAGE_SIZE : 2 * tool.PAGE_SIZE]},
    heartbeat_timeout_frames=50,
  )
  saved = _survey_only_after_enable(tmp_path, monkeypatch, radar)
  assert saved["incomplete"] is False
  assert {p["page_addr"] for p in saved["pages"]} >= {"0xa7000"}


def test_survey_without_xcp_heartbeat_reproduces_field_failure(tmp_path, monkeypatch):
  # Positive control for the fake: with XCP heartbeats disabled, the same survey dies the
  # way the car did, and stops after SURVEY_MAX_CONSECUTIVE_FAILED_PAGES instead of trying all.
  monkeypatch.setattr(tool.XcpClient, "_heartbeat", lambda self: None)
  monkeypatch.setattr(tool, "SURVEY_CTOR_PAGES", tuple(0xA0000 + i * tool.PAGE_SIZE for i in range(10)))
  radar = _FakeRadar(fw="36802-TLA-A070", fd07=bytes(47), heartbeat_timeout_frames=50)
  saved = _survey_only_after_enable(tmp_path, monkeypatch, radar)
  assert saved["incomplete"] is True
  assert len(saved["failed_pages"]) == tool.SURVEY_MAX_CONSECUTIVE_FAILED_PAGES
  assert saved["survey_error"]["stopped_early"] is True
  assert saved["survey_error"]["pages_not_tried"] == 10 - tool.SURVEY_MAX_CONSECUTIVE_FAILED_PAGES


def test_wayb_defaults_match_logger():
  # The standalone tool keeps its own copy of the logger's Way B defaults; a stale T1 (0x40032AE4)
  # once made generated layout lines disagree with the logger's route-confirmed 0x40032AEC.
  import openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger as logger
  assert tool.WAYB_DEFAULT_T1_BASE == logger.WAYB_DEFAULT_T1_BASE
  assert tool.WAYB_DEFAULT_OUT18_BASE == logger.WAYB_DEFAULT_OUT18_BASE
  assert tool.WAYB_DEFAULT_P_BASE == logger.WAYB_DEFAULT_P_BASE


# ---- --dump ----

DUMP_LO = 0x40000
DUMP_N = 4
DUMP_HI = DUMP_LO + DUMP_N * tool.PAGE_SIZE


def _dump_pages() -> dict[int, bytes]:
  return {DUMP_LO + i * tool.PAGE_SIZE: hashlib.sha256(bytes([i])).digest() * (tool.PAGE_SIZE // 32) for i in range(DUMP_N)}


def _dump_radar(**kw) -> _FakeRadar:
  fd07 = bytearray(47)
  fd07[6] = 1  # XCP already enabled: --dump never writes FD07
  return _FakeRadar(fw="36802-TLA-A070", fd07=bytes(fd07), flash_pages=_dump_pages(), **kw)


def _dump(radar: _FakeRadar, out: Path, *extra: str) -> dict:
  argv = ["--dump", "--dump-range", hex(DUMP_LO), hex(DUMP_HI), "--dump-dir", str(out), *extra]
  return _run(radar, argv)["dump"]


@pytest.fixture
def fast_reads(monkeypatch):
  monkeypatch.setattr(tool, "SURVEY_READ_TIMEOUT", 0.01)
  monkeypatch.setattr(tool, "SURVEY_READ_RETRIES", 2)
  monkeypatch.setattr(tool, "SURVEY_READ_PACE", 0.0)


def test_dump_writes_whole_range_read_only(tmp_path, fast_reads):
  radar = _dump_radar()
  out = tmp_path / "dump"
  res = _dump(radar, out)

  expected = b"".join(_dump_pages()[a] for a in sorted(_dump_pages()))
  assert res["complete"] is True
  assert res["pages_read"] == DUMP_N and res["failed_pages"] == [] and res["verify_mismatches"] == []
  assert res["verified_pages"] == DUMP_N
  assert Path(res["image_path"]).read_bytes() == expected
  assert res["image_sha256"] == hashlib.sha256(expected).hexdigest()

  manifest = json.loads((out / tool.DUMP_MANIFEST_NAME).read_text())
  assert manifest["complete"] is True and manifest["missing_pages"] == []
  assert manifest["radar_fw"] == "36802-TLA-A070"
  assert manifest["image"]["sha256"] == res["image_sha256"]
  assert set(manifest["pages"]) == {hex(a) for a in _dump_pages()}

  # Read-only: no NVM write, no UDS session change, and only the read-only XCP commands were sent.
  assert radar.nvm_writes == 0
  assert radar.session == 0x01
  xcp_cmds = {pkt[0] for addr, pkt, _ in radar.sent_frames if addr == tool.XCP_TX}
  assert xcp_cmds <= {0xFF, 0xFE, 0xFD, 0xF8, 0xF7, 0xF4}
  assert radar.safety_history[-1] == tool.SAFETY_SILENT


def test_dump_resumes_and_reads_only_missing_pages(tmp_path, fast_reads):
  out = tmp_path / "dump"
  bad = DUMP_LO + tool.PAGE_SIZE
  first = _dump(_dump_radar(drop_range=(bad + 0x100, bad + 0x180)), out)
  assert first["complete"] is False
  assert first["failed_pages"] == [hex(bad)]
  assert first["pages_on_disk"] == DUMP_N - 1
  assert first["image_path"] is None
  manifest = json.loads((out / tool.DUMP_MANIFEST_NAME).read_text())
  assert manifest["missing_pages"] == [hex(bad)] and manifest["complete"] is False

  radar = _dump_radar()
  second = _dump(radar, out, "--dump-verify", "0")
  assert second["complete"] is True
  assert second["pages_resumed"] == DUMP_N - 1 and second["pages_read"] == 1
  read_pages = {int.from_bytes(pkt[4:8], "big") // tool.PAGE_SIZE * tool.PAGE_SIZE
                for addr, pkt, _ in radar.sent_frames if addr == tool.XCP_TX and pkt[0] == 0xF4}
  assert read_pages == {tool.FLASH_APP_LO, bad}  # banner + the one missing page
  assert Path(second["image_path"]).read_bytes() == b"".join(_dump_pages()[a] for a in sorted(_dump_pages()))


def test_dump_rereads_a_page_file_damaged_on_disk(tmp_path, fast_reads):
  out = tmp_path / "dump"
  _dump(_dump_radar(), out)
  tool._dump_page_path(out, DUMP_LO).write_bytes(b"\x00" * tool.PAGE_SIZE)
  res = _dump(_dump_radar(), out, "--dump-verify", "0")
  assert res["pages_read"] == 1 and res["complete"] is True
  assert tool._dump_page_path(out, DUMP_LO).read_bytes() == _dump_pages()[DUMP_LO]


def test_dump_recovers_from_a_dropped_xcp_session(tmp_path, fast_reads):
  # The radar drops the session part-way through the second page; the dump reconnects, unlocks and carries on.
  radar = _dump_radar(xcp_reset_after_uploads=900)
  res = _dump(radar, tmp_path / "dump")
  assert res["complete"] is True and res["failed_pages"] == []
  assert Path(res["image_path"]).read_bytes() == b"".join(_dump_pages()[a] for a in sorted(_dump_pages()))


def test_dump_stops_when_the_link_is_dead_and_keeps_what_it_has(tmp_path, fast_reads):
  out = tmp_path / "dump"
  lo, n = 0x50000, 6
  radar = _dump_radar(drop_upload_from=lo + tool.PAGE_SIZE)  # only the first page answers
  res = _run(radar, ["--dump", "--dump-range", hex(lo), hex(lo + n * tool.PAGE_SIZE), "--dump-dir", str(out)])["dump"]
  assert res["complete"] is False
  assert res["pages_on_disk"] == 1
  assert len(res["failed_pages"]) == tool.SURVEY_MAX_CONSECUTIVE_FAILED_PAGES  # did not grind through all 5
  assert res["verified_pages"] == 0


def test_dump_drops_a_page_that_reads_differently(tmp_path, fast_reads):
  out = tmp_path / "dump"
  radar = _dump_radar()
  real_read = radar._read_flash
  seen: set[int] = set()

  def flaky(addr: int, sz: int) -> bytes:
    data = real_read(addr, sz)
    if addr == DUMP_LO + 2 * tool.PAGE_SIZE and addr not in seen:  # first read of this chunk is corrupt
      seen.add(addr)
      return bytes(b ^ 0xFF for b in data)
    return data

  radar._read_flash = flaky
  res = _dump(radar, out)
  bad = hex(DUMP_LO + 2 * tool.PAGE_SIZE)
  assert res["verify_mismatches"] == [bad]
  assert res["complete"] is False and res["image_path"] is None
  assert not tool._dump_page_path(out, DUMP_LO + 2 * tool.PAGE_SIZE).exists()

  again = _dump(radar, out)  # the dropped page is read again, correctly this time
  assert again["complete"] is True and again["pages_read"] == 1


def test_dump_refuses_a_directory_from_another_radar(tmp_path, fast_reads):
  out = tmp_path / "dump"
  _dump(_dump_radar(), out)
  fd07 = bytearray(47)
  fd07[6] = 1
  other = _FakeRadar(fw="36802-TBA-A150", fd07=bytes(fd07), flash_pages=_dump_pages())
  with pytest.raises(RuntimeError, match="holds a dump of"):
    _dump(other, out)


def test_dump_needs_xcp_enabled(tmp_path, fast_reads):
  radar = _FakeRadar(fw="36802-TLA-A070", fd07=bytes(47))
  with pytest.raises(RuntimeError, match="XCP CONNECT unavailable"):
    _dump(radar, tmp_path / "dump")
  assert radar.nvm_writes == 0


def test_dump_default_range_is_the_whole_application_flash():
  args = tool.parse_args(["--dump"])
  assert tool.dump_range_from_args(args) == (tool.FLASH_APP_LO, tool.FLASH_APP_HI)


@pytest.mark.parametrize("argv", [
  ["--dump", "--dump-range", "0x2f000", "0x31000"],    # below application flash
  ["--dump", "--dump-range", "0x17f000", "0x181000"],  # past the end
  ["--dump", "--dump-range", "0x30010", "0x31000"],    # misaligned start
  ["--dump", "--dump-range", "0x30000", "0x30800"],    # misaligned end
  ["--dump", "--dump-range", "0x40000", "0x40000"],    # empty
  ["--dump", "--dump-range", "zz", "0x31000"],         # not a number
  ["--dump-range", "0x30000", "0x31000"],              # without --dump
  ["--dump", "--enable"],                              # mutually exclusive with writes
])
def test_dump_rejects_bad_input(argv):
  with pytest.raises(SystemExit):
    tool.parse_args(argv)

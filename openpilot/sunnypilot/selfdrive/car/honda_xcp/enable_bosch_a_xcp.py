#!/usr/bin/env python3
"""Parked-only Honda Bosch-A XCP enable/restore and optional constructor flash survey tool.

Run directly on a Comma 3X / Comma 4 over SSH after stopping openpilot/pandad:
  tmux kill-server && sleep 2
  python3 enable_bosch_a_xcp.py --status
  python3 enable_bosch_a_xcp.py --enable --parked --survey
  python3 enable_bosch_a_xcp.py --dump --dump-range 0x30000 0x40000   # 16 page pilot: measures the read rate
  python3 enable_bosch_a_xcp.py --dump                                # whole application flash; rerun to resume

Pure Python stdlib + Comma's installed `panda` library. Never writes outside DID 0xFD07's
single XCP-enable byte (or an exact backup restore) and enforces read-only application
flash bounds [0x00030000, 0x00180000) for XCP SHORT_UPLOAD.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import time
import zlib
from collections import Counter, deque
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_BUS = 1
UDS_TX = 0x18DAB0F1
UDS_RX = 0x18DAF1B0
XCP_TX = 0x1EC00079
XCP_RX = 0x1EC00179

ENGINE_DATA_ID = 0x158  # Honda ENGINE_DATA: XMISSION_SPEED is big-endian uint16[0:2] * 0.01 km/h

SAFETY_SILENT = 0
SAFETY_ALLOUTPUT = 17

FLASH_APP_LO = 0x00030000
FLASH_APP_HI = 0x00180000
BANNER_LEN = 64
PAGE_SIZE = 4096

# Survey reads are a long back-to-back burst of ~586 7-byte SHORT_UPLOADs per 4 KB
# page (~5,800 across all pages). The read-only survey path is more tolerant than the
# enable-path verification: more retries, a longer per-attempt timeout, and a small
# inter-chunk gap to pace the ECU. A single lost response no longer aborts the whole
# run (see run_flash_survey) — the enable itself has already completed by this point.
SURVEY_READ_RETRIES = 6
SURVEY_READ_TIMEOUT = 0.4
SURVEY_READ_PACE = 0.001

# pandad is stopped while this tool runs, so nothing else keeps the panda alive. The panda
# firmware drops to SAFETY_SILENT after 5 s (ignition on) / 2 s (off) without a USB
# heartbeat (panda/board/main.c HEARTBEAT_IGNITION_CNT_ON/OFF), after which every XCP
# frame is silently not sent. The UDS client already heartbeats; XCP reads must too, or a
# survey longer than ~5 s dies mid-page and never recovers (seen on THR-A220 and TWA-A080).
HEARTBEAT_INTERVAL_S = 0.4
# After the link dies, every remaining page times out (6 retries x 0.4 s x each page).
# Stop once this many pages in a row fail rather than burning minutes on a dead link.
SURVEY_MAX_CONSECUTIVE_FAILED_PAGES = 3

# --dump: pages re-read and compared after the dump. Flash does not change, so a mismatch is a bad read.
DUMP_VERIFY_PAGES = 16
DUMP_MANIFEST_NAME = "manifest.json"
DUMP_SCHEMA_VERSION = 1

SURVEY_CTOR_PAGES = (
  0x000A7000,
  0x000A8000,
  0x000AE000,
  0x000AA000,
  0x000A9000,
  0x000AB000,
  0x000AC000,
  0x000AD000,
  0x000A6000,
  0x000AF000,
)


def check_survey_page(page_addr: int) -> int:
  """Bound/alignment check shared by the survey loop and the CLI overrides."""
  if page_addr < FLASH_APP_LO or page_addr + PAGE_SIZE > FLASH_APP_HI or (page_addr % PAGE_SIZE) != 0:
    raise ValueError(f"Invalid survey flash page address: 0x{page_addr:08x}")
  return page_addr


def parse_survey_pages(spec: str) -> tuple[int, ...]:
  """Parse '0xA6000,0xA7000,...' into validated page addresses."""
  items = [t.strip() for t in spec.split(",") if t.strip()]
  if not items:
    raise ValueError("--survey-pages needs at least one address")
  out: list[int] = []
  for tok in items:
    try:
      addr = int(tok, 0)
    except ValueError:
      raise ValueError(f"Invalid survey page address (use 0x hex): {tok!r}") from None
    out.append(check_survey_page(addr))
  return tuple(out)


def expand_survey_scan(lo: int, hi: int, step: int = PAGE_SIZE) -> tuple[int, ...]:
  """Expand [lo, hi) by step into validated page addresses."""
  if step <= 0 or step % PAGE_SIZE != 0:
    raise ValueError(f"--survey-scan STEP must be a positive multiple of {PAGE_SIZE}: {step}")
  if lo >= hi:
    raise ValueError(f"--survey-scan needs LO < HI: 0x{lo:08x} >= 0x{hi:08x}")
  return tuple(check_survey_page(a) for a in range(lo, hi, step))


def dump_range_from_args(args: argparse.Namespace) -> tuple[int, int]:
  """Return the page-aligned [lo, hi) for --dump: --dump-range LO HI, or the whole application flash."""
  if args.dump_range is None:
    return FLASH_APP_LO, FLASH_APP_HI
  try:
    lo, hi = (int(v, 0) for v in args.dump_range)
  except ValueError:
    raise ValueError(f"Invalid --dump-range (use 0x hex): {args.dump_range!r}") from None
  if lo >= hi:
    raise ValueError(f"--dump-range needs LO < HI: 0x{lo:08x} >= 0x{hi:08x}")
  if hi % PAGE_SIZE != 0 or hi > FLASH_APP_HI:
    raise ValueError(f"Invalid --dump-range end: 0x{hi:08x}")
  check_survey_page(lo)
  return lo, hi


def survey_pages_from_args(args: argparse.Namespace) -> tuple[int, ...]:
  """Return the override page list, or the unchanged SURVEY_CTOR_PAGES default."""
  if args.survey_pages is not None:
    return parse_survey_pages(args.survey_pages)
  if args.survey_scan is not None:
    vals = [int(v, 0) for v in args.survey_scan]
    if len(vals) not in (2, 3):
      raise ValueError("--survey-scan takes LO HI [STEP]")
    return expand_survey_scan(*vals)
  return SURVEY_CTOR_PAGES


ALLOWED_XCP_CMDS = frozenset({0xFF, 0xFE, 0xFD, 0xF8, 0xF7, 0xF4})

# VLE signatures around Array B constructor loop:
# - e_cmpli cr0, r31, 40        -> 18 9f a8 28
# - e_li    r4, 5456 (8B hdr)   -> 70 82 05 50
# - e_li    r4, 5464 (16B hdr)  -> 70 82 05 58
# - e_li    r4, 384             -> 70 80 01 80
_PAT_CMPLI_40 = bytes.fromhex("189fa828")
_PAT_LI_5456 = bytes.fromhex("70820550")
_PAT_LI_5464 = bytes.fromhex("70820558")
_PAT_LI_384 = bytes.fromhex("70800180")

# Default Way B probe bases matching openpilot's xcp_radar_logger.py
WAYB_DEFAULT_T1_BASE = 0x40032AEC
WAYB_DEFAULT_OUT18_BASE = 0x4003681C
WAYB_DEFAULT_P_BASE = 0x400397FC


def key31(seed: bytes) -> bytes:
  """Compute Honda Bosch-A UDS 27 61/62 engineering-session key."""
  if len(seed) != 4:
    raise ValueError(f"UDS 27 61 seed must be 4 bytes, got {len(seed)}")
  t = (int.from_bytes(seed, "big") ^ 0xB21ACD23).to_bytes(4, "big")
  return bytes(t[i] for i in (1, 3, 0, 2))


def key_for_seed(seed_be: bytes) -> bytes:
  """Compute Honda Bosch-A XCP resource 0x04 unlock key (4B little-endian)."""
  if len(seed_be) != 4:
    raise ValueError(f"XCP seed must be 4 bytes, got {len(seed_be)}")
  v = int.from_bytes(seed_be, "big")
  for _ in range(7):
    carry = v >> 31
    v = ((v << 1) | carry) & 0xFFFFFFFF
    if not carry:
      break
    v ^= 0xFB312378
  return v.to_bytes(4, "little")


def fd07_enable_index(fd07: bytes) -> int:
  """Return XCP-enable byte offset inside DID 0xFD07 (7 for 48B, 6 for 47B)."""
  if len(fd07) == 48:
    return 7
  if len(fd07) == 47:
    return 6
  raise ValueError(f"Unsupported DID 0xFD07 length {len(fd07)} (expected 47 or 48 bytes)")


def _ensure_comma_sys_path() -> None:
  for candidate in ("/data/openpilot", "/data/openpilot/opendbc_repo", "/data/openpilot/panda"):
    if os.path.isdir(candidate) and candidate not in sys.path:
      sys.path.insert(0, candidate)


def _safety_modes() -> tuple[int, int]:
  _ensure_comma_sys_path()
  try:
    car_mod = importlib.import_module("opendbc.car.structs")
    return int(car_mod.car.CarParams.SafetyModel.silent), int(car_mod.car.CarParams.SafetyModel.allOutput)
  except (ImportError, AttributeError):
    return SAFETY_SILENT, SAFETY_ALLOUTPUT


def _open_panda():
  _ensure_comma_sys_path()
  panda_mod = importlib.import_module("panda")
  return panda_mod.Panda(disable_checks=True)


def _unpack_can_frame(msg: tuple) -> tuple[int, bytes, int]:
  if len(msg) == 4:
    return int(msg[0]), bytes(msg[2]), int(msg[3])
  if len(msg) == 3:
    return int(msg[0]), bytes(msg[1]), int(msg[2])
  raise ValueError(f"Unexpected CAN tuple length {len(msg)}")


def check_pandad_stopped() -> None:
  """Refuse to contend with an active pandad instance."""
  found: list[str] = []
  proc_root = Path("/proc")
  if proc_root.is_dir():
    for cmd_path in proc_root.glob("[0-9]*/cmdline"):
      try:
        cmd = cmd_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
      except OSError:
        continue
      if "pandad" in cmd and "enable_bosch_a_xcp" not in cmd:
        found.append(f"{cmd_path.parent.name}: {cmd}")
  else:
    res = subprocess.run(["pgrep", "-af", "pandad"], capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
      found.extend(res.stdout.strip().splitlines())
  if found:
    raise RuntimeError(
      "pandad is still running; stop openpilot first:\n"
      + "  tmux kill-server && sleep 2\n"
      + f"Detected: {'; '.join(found[:3])}"
    )


def check_ignition_and_passive_standstill(
  panda,
  *,
  bus: int,
  listen_s: float = 0.35,
  allow_ignition_off: bool = False,
) -> dict:
  """Verify ignition and ensure bus has no moving ENGINE_DATA speed frames while silent."""
  if getattr(panda, "bootstub", False):
    raise RuntimeError("Panda is in bootstub mode; aborting")

  health = panda.health() if hasattr(panda, "health") else {}
  ignition_line = bool(health.get("ignition_line", True))
  ignition_can = bool(health.get("ignition_can", False))
  if not allow_ignition_off and not (ignition_line or ignition_can):
    raise RuntimeError(f"Ignition appears OFF (health={health}); pass --allow-ignition-off only if parked on bench")

  # Drain stale frames, then passively observe for moving speed before entering allOutput.
  panda.can_recv()
  max_speed_kph = 0.0
  rx_count = 0
  deadline = time.monotonic() + listen_s
  while time.monotonic() < deadline:
    for msg in panda.can_recv():
      addr, data, rx_bus = _unpack_can_frame(msg)
      if rx_bus != bus:
        continue
      rx_count += 1
      if addr == ENGINE_DATA_ID and len(data) >= 2:
        # 0xFEFF/0xFFFF can be invalid sentinel on some states; treat >300 km/h as invalid only if == 0xFFFF
        raw = int.from_bytes(data[0:2], "big")
        if raw != 0xFFFF:
          speed_kph = raw * 0.01
          max_speed_kph = max(max_speed_kph, speed_kph)
          if speed_kph > 0.5:
            raise RuntimeError(
              f"Vehicle moving ({speed_kph:.2f} km/h on CAN 0x158 bus {bus}); refusing all UDS/XCP operations"
            )
    time.sleep(0.01)

  return {
    "ignition_line": ignition_line,
    "ignition_can": ignition_can,
    "passive_rx_frames": rx_count,
    "max_observed_speed_kph": round(max_speed_kph, 3),
  }


class IsoTpUds:
  """Minimal, self-contained ISO-TP UDS transport over Panda USB/SPI CAN."""

  def __init__(self, panda, *, bus: int = DEFAULT_BUS, tx_id: int = UDS_TX, rx_id: int = UDS_RX) -> None:
    self.p = panda
    self.bus = bus
    self.tx_id = tx_id
    self.rx_id = rx_id
    self._last_hb = 0.0
    self._rx_queue: deque[bytes] = deque()

  def _heartbeat(self) -> None:
    now = time.monotonic()
    if now - self._last_hb >= HEARTBEAT_INTERVAL_S and hasattr(self.p, "send_heartbeat"):
      self.p.send_heartbeat(False)
      self._last_hb = now

  def _send_frame(self, data: bytes) -> None:
    if len(data) > 8:
      raise ValueError(f"CAN frame exceeds 8 bytes: {len(data)}")
    self.p.can_send(self.tx_id, bytes(data).ljust(8, b"\x00"), self.bus)

  def _recv_uds_frame(self, deadline: float) -> bytes | None:
    while time.monotonic() < deadline:
      self._heartbeat()
      if not self._rx_queue:
        for msg in self.p.can_recv():
          addr, data, rx_bus = _unpack_can_frame(msg)
          if rx_bus == self.bus and addr == self.rx_id and len(data) >= 2:
            self._rx_queue.append(data)
      if self._rx_queue:
        return self._rx_queue.popleft()
      time.sleep(0.002)
    return None

  @staticmethod
  def _decode_stmin(st_byte: int) -> float:
    if st_byte <= 0x7F:
      return max(st_byte / 1000.0, 0.002)
    if 0xF1 <= st_byte <= 0xF9:
      return max((st_byte - 0xF0) * 0.0001, 0.002)
    return 0.010

  def _wait_flow_control(self, timeout: float) -> tuple[int, float]:
    deadline = time.monotonic() + timeout
    waits = 0
    while time.monotonic() < deadline:
      frame = self._recv_uds_frame(deadline)
      if frame is None:
        break
      if (frame[0] & 0xF0) != 0x30 or len(frame) < 3:
        continue
      fs = frame[0] & 0x0F
      if fs == 0:
        return int(frame[1]), self._decode_stmin(frame[2])
      if fs == 1:
        waits += 1
        if waits > 16:
          raise TimeoutError("ISO-TP FlowControl WAIT limit exceeded")
        deadline = time.monotonic() + timeout
        continue
      raise RuntimeError(f"ISO-TP FlowControl Overflow/Invalid status 0x{fs:x}")
    raise TimeoutError("Timed out waiting for ISO-TP FlowControl CTS")

  def _send_isotp(self, payload: bytes, timeout: float) -> None:
    if not payload:
      raise ValueError("Empty UDS payload")
    if len(payload) <= 7:
      self._send_frame(bytes([len(payload)]) + payload)
      return

    total = len(payload)
    if total > 4095:
      raise ValueError(f"ISO-TP payload too large: {total}")
    ff = bytes([0x10 | ((total >> 8) & 0x0F), total & 0xFF]) + payload[:6]
    self._send_frame(ff)

    pos = 6
    seq = 1
    bs, stmin = self._wait_flow_control(timeout)
    sent_in_block = 0
    while pos < total:
      chunk = payload[pos : pos + 7]
      self._send_frame(bytes([0x20 | (seq & 0x0F)]) + chunk)
      pos += len(chunk)
      seq = (seq + 1) & 0x0F
      sent_in_block += 1
      if pos < total:
        if bs > 0 and sent_in_block >= bs:
          bs, stmin = self._wait_flow_control(timeout)
          sent_in_block = 0
        time.sleep(stmin)

  def _recv_isotp(self, sid: int, timeout: float, pending_timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    while True:
      frame = self._recv_uds_frame(deadline)
      if frame is None:
        raise TimeoutError(f"Timed out waiting for UDS 0x{sid:02x} response")
      pci_type = frame[0] & 0xF0
      if pci_type == 0x00:
        sf_len = frame[0] & 0x0F
        if sf_len == 0 or 1 + sf_len > len(frame):
          continue
        msg = frame[1 : 1 + sf_len]
      elif pci_type == 0x10:
        total_len = ((frame[0] & 0x0F) << 8) | frame[1]
        if total_len < 7 or len(frame) < 8:
          continue
        buf = bytearray(frame[2:])
        self._send_frame(b"\x30\x00\x00\x00\x00\x00\x00\x00")
        seq = 1
        cf_deadline = time.monotonic() + max(timeout, 1.5)
        while len(buf) < total_len:
          cf = self._recv_uds_frame(cf_deadline)
          if cf is None:
            raise TimeoutError(f"Timed out receiving ISO-TP Consecutive Frame ({len(buf)}/{total_len} B)")
          if (cf[0] & 0xF0) != 0x20:
            continue
          if (cf[0] & 0x0F) != (seq & 0x0F):
            raise RuntimeError(f"ISO-TP CF sequence mismatch: got {cf[0] & 0x0F}, expected {seq & 0x0F}")
          buf.extend(cf[1:])
          seq = (seq + 1) & 0x0F
        msg = bytes(buf[:total_len])
      else:
        continue

      # Handle UDS 0x78 ResponsePending transparently (especially during 2E FD 07 NVM writes).
      if len(msg) >= 3 and msg[0] == 0x7F and msg[1] == sid and msg[2] == 0x78:
        deadline = time.monotonic() + pending_timeout
        continue
      return msg

  def request(self, payload: bytes, *, timeout: float = 1.5, pending_timeout: float = 5.0) -> bytes:
    self._rx_queue.clear()
    self.p.can_recv()
    self._send_isotp(payload, timeout=timeout)
    return self._recv_isotp(payload[0], timeout=timeout, pending_timeout=pending_timeout)

  def expect(self, payload: bytes, expected_sid: int, *, timeout: float = 1.5, pending_timeout: float = 5.0) -> bytes:
    resp = self.request(payload, timeout=timeout, pending_timeout=pending_timeout)
    if not resp or resp[0] != expected_sid:
      raise RuntimeError(f"UDS {payload[:3].hex()} unexpected response: {resp.hex()}")
    return resp


def validate_xcp_cto(pkt: bytes) -> bytes:
  raw = bytes(pkt)
  if len(raw) != 8:
    raise ValueError(f"XCP CTO must be 8 bytes, got {len(raw)}")
  cmd = raw[0]
  if cmd not in ALLOWED_XCP_CMDS:
    raise ValueError(f"Disallowed XCP opcode in tool: 0x{cmd:02x}")
  if cmd == 0xF4:
    sz = raw[1]
    if not (1 <= sz <= 7):
      raise ValueError(f"SHORT_UPLOAD size must be 1..7, got {sz}")
    if raw[2] != 0 or raw[3] != 0:
      raise ValueError("SHORT_UPLOAD reserved bytes must be 0")
    addr = int.from_bytes(raw[4:8], "big")
    if addr < FLASH_APP_LO or addr + sz > FLASH_APP_HI:
      raise ValueError(
        f"SHORT_UPLOAD out of application flash bounds: 0x{addr:08x}+{sz} "
        + f"outside [0x{FLASH_APP_LO:08x}, 0x{FLASH_APP_HI:08x})"
      )
  return raw


class XcpClient:
  """Read-only XCP over CAN client (CONNECT/GET_STATUS/SEED/KEY/SHORT_UPLOAD/DISCONNECT)."""

  def __init__(self, panda, *, bus: int = DEFAULT_BUS, tx_id: int = XCP_TX, rx_id: int = XCP_RX) -> None:
    self.p = panda
    self.bus = bus
    self.tx_id = tx_id
    self.rx_id = rx_id
    self.connected = False
    self._last_hb = 0.0

  def _heartbeat(self) -> None:
    now = time.monotonic()
    if now - self._last_hb >= HEARTBEAT_INTERVAL_S and hasattr(self.p, "send_heartbeat"):
      self.p.send_heartbeat(False)
      self._last_hb = now

  def txrx(self, cto: bytes, *, timeout: float = 0.4) -> bytes | None:
    pkt = validate_xcp_cto(cto)
    self._heartbeat()
    self.p.can_recv()
    self.p.can_send(self.tx_id, pkt, self.bus)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
      for msg in self.p.can_recv():
        addr, data, rx_bus = _unpack_can_frame(msg)
        if rx_bus == self.bus and addr == self.rx_id and data:
          return data
      time.sleep(0.002)
    return None

  def connect(self, *, timeout: float = 0.4) -> bytes | None:
    resp = self.txrx(b"\xff" + bytes(7), timeout=timeout)
    if resp is not None and len(resp) >= 4 and resp[0] == 0xFF and resp[3] == 8:
      self.connected = True
    return resp

  def get_status(self, *, timeout: float = 0.4) -> bytes:
    resp = self.txrx(b"\xfd" + bytes(7), timeout=timeout)
    if resp is None or not (6 <= len(resp) <= 8) or resp[0] != 0xFF:
      raise RuntimeError(f"XCP GET_STATUS failed: {resp.hex() if resp else 'timeout'}")
    return resp

  def unlock(self, *, timeout: float = 0.4) -> bytes:
    seed_resp = self.txrx(b"\xf8\x00\x04" + bytes(5), timeout=timeout)
    if seed_resp is None or len(seed_resp) < 6 or seed_resp[0] != 0xFF:
      raise RuntimeError(f"XCP GET_SEED failed: {seed_resp.hex() if seed_resp else 'timeout'}")
    key = key_for_seed(seed_resp[2:6])
    ul_resp = self.txrx(b"\xf7\x04" + key + b"\x00\x00", timeout=timeout)
    if ul_resp is None or ul_resp[0] != 0xFF:
      raise RuntimeError(f"XCP UNLOCK failed: {ul_resp.hex() if ul_resp else 'timeout'}")
    return seed_resp[2:6]

  def short_upload(self, addr: int, size: int, *, retries: int = 3, timeout: float = 0.25) -> bytes:
    cto = validate_xcp_cto(bytes([0xF4, size, 0x00, 0x00]) + addr.to_bytes(4, "big"))
    last_resp: bytes | None = None
    for _ in range(retries):
      resp = self.txrx(cto, timeout=timeout)
      last_resp = resp
      if resp is not None and resp[0] == 0xFF and len(resp) >= 1 + size:
        return resp[1 : 1 + size]
    raise RuntimeError(f"XCP SHORT_UPLOAD failed @ 0x{addr:08x}+{size}: {last_resp.hex() if last_resp else 'timeout'}")

  def read_flash(
    self, addr: int, length: int, *, retries: int = 3, timeout: float = 0.25, pace: float = 0.0
  ) -> bytes:
    if addr < FLASH_APP_LO or addr + length > FLASH_APP_HI:
      raise ValueError(f"Flash read out of bounds: 0x{addr:08x}+{length}")
    out = bytearray()
    pos = addr
    end = addr + length
    while pos < end:
      n = min(7, end - pos)
      out.extend(self.short_upload(pos, n, retries=retries, timeout=timeout))
      pos += n
      if pace:
        time.sleep(pace)
    return bytes(out)

  def disconnect(self) -> None:
    if not self.connected:
      return
    try:
      self.txrx(b"\xfe" + bytes(7), timeout=0.25)
    finally:
      self.connected = False


def reconstruct_array_b_layout(pages: dict[int, bytes]) -> dict | None:
  """Locate Array B constructor anchor & RAM base from captured 4 KB flash pages."""
  if not pages:
    return None

  regions: list[tuple[int, bytes]] = []
  cur_start: int | None = None
  cur_buf = bytearray()
  for paddr in sorted(pages):
    data = pages[paddr]
    if len(data) != PAGE_SIZE:
      raise ValueError(f"Expected {PAGE_SIZE} B page @ 0x{paddr:08x}, got {len(data)}")
    if cur_start is not None and paddr == cur_start + len(cur_buf):
      cur_buf.extend(data)
    else:
      if cur_start is not None:
        regions.append((cur_start, bytes(cur_buf)))
      cur_start = paddr
      cur_buf = bytearray(data)
  if cur_start is not None:
    regions.append((cur_start, bytes(cur_buf)))

  anchor_addr: int | None = None
  anchor_buf: bytes | None = None
  anchor_base = 0
  total_sz = 0
  hdr = 0
  kin_offset = 0
  lat_offset = 0

  for base, buf in regions:
    pos = 0
    while True:
      idx = buf.find(_PAT_CMPLI_40, pos)
      if idx < 0:
        break
      pos = idx + 2
      if idx % 2 != 0:
        continue
      for total, cur_hdr, cur_kin, cur_lat, pat in (
        (5456, 8, 18, 24, _PAT_LI_5456),
        (5464, 16, 16, 22, _PAT_LI_5464),
      ):
        sub = buf.find(pat, idx, min(len(buf), idx + 0x40))
        if sub < 0 or sub % 2 != 0:
          continue
        sub384 = buf.find(_PAT_LI_384, sub, min(len(buf), sub + 0x20))
        if sub384 >= 0 and sub384 % 2 == 0:
          anchor_addr = base + sub
          anchor_buf = buf
          anchor_base = base
          total_sz = total
          hdr = cur_hdr
          kin_offset = cur_kin
          lat_offset = cur_lat
          break
      if anchor_addr is not None:
        break
    if anchor_addr is not None:
      break

  if anchor_addr is None or anchor_buf is None:
    return None

  win_lo = max(FLASH_APP_LO, anchor_addr - 0x400)
  needed_prev = ((anchor_addr // PAGE_SIZE) * PAGE_SIZE) - PAGE_SIZE
  if win_lo < anchor_base and needed_prev >= FLASH_APP_LO and needed_prev not in pages:
    return {
      "status": "need_prev_page",
      "needed_page": needed_prev,
      "anchor_addr": hex(anchor_addr),
      "total_size": total_sz,
    }

  scan_lo = max(0, (win_lo - anchor_base)) & ~1
  scan_hi = anchor_addr - anchor_base
  counts: Counter[int] = Counter()
  for off in range(scan_lo, max(scan_lo, scan_hi - 3), 2):
    w0 = int.from_bytes(anchor_buf[off : off + 4], "big")
    if (w0 & 0xFC00F800) != 0x7000E000:
      continue
    reg = (w0 >> 21) & 0x1F
    hi16 = (((w0 >> 16) & 0x1F) << 11) | (w0 & 0x7FF)
    if hi16 not in (0x4003, 0x4004):
      continue
    for off2 in range(off + 4, min(scan_hi - 3, off + 44), 2):
      w1 = int.from_bytes(anchor_buf[off2 : off2 + 4], "big")
      if ((w1 >> 26) & 0x3F) == 7 and ((w1 >> 16) & 0x1F) == reg:
        imm = w1 & 0xFFFF
        if imm >= 0x8000:
          imm -= 0x10000
        addr = (hi16 << 16) + imm
        if 0x40030000 <= addr < 0x4003C000:
          counts[addr] += 1
        break

  if not counts:
    return {"status": "no_ram_base_found", "anchor_addr": hex(anchor_addr), "total_size": total_sz}

  best_addr, best_hits = counts.most_common(1)[0]
  return {
    "status": "ok" if best_hits >= 2 else "low_confidence",
    "array_b_base": hex(best_addr),
    "hdr": hdr,
    "rec0": hex(best_addr + hdr),
    "kin_offset": kin_offset,
    "lat_offset": lat_offset,
    "total_size": total_sz,
    "anchor_addr": hex(anchor_addr),
    "hits": best_hits,
    "candidates": [{"addr": hex(a), "hits": c} for a, c in counts.most_common(5)],
  }


def format_layout_snippet(radar_fw: str, rec: dict) -> str:
  base = rec["array_b_base"]
  rec0 = rec["rec0"]
  kin = int(rec["kin_offset"])
  lat = int(rec["lat_offset"])
  return "\n".join([
    f'  "{radar_fw}": _ArrayBLayout(',
    f"    {base}, {rec0}, {kin}, {lat},",
    f"    0x{WAYB_DEFAULT_T1_BASE:08X}, 0x{WAYB_DEFAULT_OUT18_BASE:08X}, 0x{WAYB_DEFAULT_P_BASE:08X},",
    "  ),",
  ])


def run_flash_survey(
  xcp: XcpClient,
  *,
  radar_fw: str,
  out_path: Path,
  pages_to_scan: tuple[int, ...] = SURVEY_CTOR_PAGES,
) -> dict:
  """Read banner + targeted 4 KB constructor pages via read-only XCP and reconstruct Array B.

  A per-chunk SHORT_UPLOAD timeout here is NOT fatal: the enable+flash has already
  completed before the survey runs, so a lost response deep in the ~5,800-read burst
  records the gap, saves whatever pages were captured, and returns a partial survey
  (summary["incomplete"] = True) rather than aborting the whole run with exit 1.
  """
  banner = xcp.read_flash(
    FLASH_APP_LO, BANNER_LEN, retries=SURVEY_READ_RETRIES, timeout=SURVEY_READ_TIMEOUT, pace=SURVEY_READ_PACE
  )
  banner_ascii = banner.split(b"\x00", 1)[0].decode("ascii", errors="replace")
  banner_sha = hashlib.sha256(banner).hexdigest()

  pages: dict[int, bytes] = {}
  page_records: list[dict] = []
  queue = list(pages_to_scan)
  reconstructed: dict | None = None
  survey_error: dict | None = None
  failed_pages: list[dict] = []
  failed_addrs: set[int] = set()

  consecutive_failed = 0
  while queue:
    if consecutive_failed >= SURVEY_MAX_CONSECUTIVE_FAILED_PAGES:
      skipped = [hex(a) for a in queue if a not in pages]
      if survey_error is not None:
        survey_error["stopped_early"] = True
        survey_error["pages_not_tried"] = len(skipped)
      print(
        f"WARN: {consecutive_failed} pages in a row unreadable; the XCP link looks dead. "
        + f"Stopping the survey with {len(skipped)} page(s) not tried.",
        file=sys.stderr,
      )
      break
    page_addr = queue.pop(0)
    if page_addr in pages:
      continue
    check_survey_page(page_addr)
    try:
      raw = xcp.read_flash(
        page_addr, PAGE_SIZE, retries=SURVEY_READ_RETRIES, timeout=SURVEY_READ_TIMEOUT, pace=SURVEY_READ_PACE
      )
    except (RuntimeError, TimeoutError) as exc:
      if survey_error is None:
        survey_error = {"page_addr": hex(page_addr), "detail": str(exc), "pages_captured": len(pages)}
      failed_pages.append({"page_addr": hex(page_addr), "detail": str(exc)})
      failed_addrs.add(page_addr)
      consecutive_failed += 1
      print(f"WARN: survey page 0x{page_addr:08x} unreadable ({exc}); skipping, continuing to next page", file=sys.stderr)
      continue
    pages[page_addr] = raw
    consecutive_failed = 0
    page_records.append({
      "page_addr": hex(page_addr),
      "size": len(raw),
      "sha256": hashlib.sha256(raw).hexdigest(),
      "zlib_b64": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
    })
    rec = reconstruct_array_b_layout(pages)
    reconstructed = rec
    if rec is not None:
      status = rec.get("status")
      if status == "need_prev_page":
        prev_page = int(rec["needed_page"])
        if prev_page not in pages and prev_page not in failed_addrs:
          queue.insert(0, prev_page)
        continue
      if status in ("ok", "low_confidence", "no_ram_base_found"):
        break

  summary = {
    "schema_version": 1,
    "captured_utc": datetime.now(UTC).isoformat(),
    "radar_fw": radar_fw,
    "banner_ascii": banner_ascii,
    "banner_hex": banner.hex(),
    "banner_sha256": banner_sha,
    "pages": page_records,
    "reconstructed": reconstructed,
    "incomplete": bool(failed_pages),
    "survey_error": survey_error,
    "failed_pages": failed_pages,
  }
  if reconstructed and reconstructed.get("status") in ("ok", "low_confidence"):
    summary["layout_snippet"] = format_layout_snippet(radar_fw, reconstructed)

  _atomic_write_json(out_path, summary)
  return summary


def _atomic_write_json(path: Path, payload: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f".{path.name}.tmp")
  raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
  fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
  try:
    os.write(fd, raw.encode("utf-8"))
    os.fsync(fd)
  finally:
    os.close(fd)
  os.replace(tmp, path)


def _atomic_write_bytes(path: Path, raw: bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f".{path.name}.tmp")
  fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
  try:
    os.write(fd, raw)
    os.fsync(fd)
  finally:
    os.close(fd)
  os.replace(tmp, path)


def _dump_page_path(out_dir: Path, page_addr: int) -> Path:
  return out_dir / "pages" / f"flash_{page_addr:08x}.bin"


def _xcp_relink(xcp: XcpClient) -> bool:
  """Reconnect and unlock after a page failed. False when the radar does not answer."""
  xcp.connected = False
  try:
    resp = xcp.connect()
    if resp is None or resp[0] != 0xFF:
      return False
    if xcp.get_status()[2] & 0x04:
      xcp.unlock()
  except (RuntimeError, TimeoutError):
    return False
  return True


def _load_dump_manifest(out_dir: Path, *, radar_fw: str, banner_sha: str) -> dict[int, str]:
  """Return {page_addr: sha256} for the pages an earlier run in out_dir captured and that are still intact.

  Refuses a directory that holds another radar's dump: mixing two images would give a file that looks whole.
  """
  path = out_dir / DUMP_MANIFEST_NAME
  if not path.exists():
    return {}
  prev = json.loads(path.read_text())
  if prev.get("radar_fw") != radar_fw or prev.get("banner_sha256") != banner_sha:
    raise RuntimeError(
      f"{out_dir} holds a dump of '{prev.get('radar_fw')}', not this radar ('{radar_fw}'); use another --dump-dir"
    )
  have: dict[int, str] = {}
  for addr_s, sha in (prev.get("pages") or {}).items():
    addr = int(addr_s, 16)
    page_path = _dump_page_path(out_dir, addr)
    if page_path.exists():
      raw = page_path.read_bytes()
      if len(raw) == PAGE_SIZE and hashlib.sha256(raw).hexdigest() == sha:
        have[addr] = sha
  return have


def run_flash_dump(
  xcp: XcpClient,
  *,
  radar_fw: str,
  out_dir: Path,
  lo: int = FLASH_APP_LO,
  hi: int = FLASH_APP_HI,
  verify_pages: int = DUMP_VERIFY_PAGES,
) -> dict:
  """Read application flash [lo, hi) page by page over read-only XCP into out_dir.

  Every page is written and the manifest updated as soon as the page is read, so a run that is stopped or
  loses the link keeps what it has, and running the same command again reads only the pages still missing.
  The single image file is written once every page of the range is on disk.
  """
  check_survey_page(lo)
  if hi % PAGE_SIZE != 0 or hi > FLASH_APP_HI or lo >= hi:
    raise ValueError(f"Invalid dump range: [0x{lo:08x}, 0x{hi:08x})")
  wanted = list(range(lo, hi, PAGE_SIZE))

  def read_page(addr: int) -> bytes:
    return xcp.read_flash(addr, PAGE_SIZE, retries=SURVEY_READ_RETRIES, timeout=SURVEY_READ_TIMEOUT, pace=SURVEY_READ_PACE)

  banner = xcp.read_flash(
    FLASH_APP_LO, BANNER_LEN, retries=SURVEY_READ_RETRIES, timeout=SURVEY_READ_TIMEOUT, pace=SURVEY_READ_PACE
  )
  banner_sha = hashlib.sha256(banner).hexdigest()
  have = _load_dump_manifest(out_dir, radar_fw=radar_fw, banner_sha=banner_sha)
  resumed = sum(1 for a in wanted if a in have)

  failed: dict[int, str] = {}
  verify_mismatches: list[int] = []
  manifest: dict = {
    "schema_version": DUMP_SCHEMA_VERSION,
    "radar_fw": radar_fw,
    "banner_ascii": banner.split(b"\x00", 1)[0].decode("ascii", errors="replace"),
    "banner_hex": banner.hex(),
    "banner_sha256": banner_sha,
    "page_size": PAGE_SIZE,
  }

  def save_manifest() -> None:
    missing = [a for a in wanted if a not in have]
    manifest.update({
      "updated_utc": datetime.now(UTC).isoformat(),
      "range": [hex(lo), hex(hi)],
      "pages": {hex(a): have[a] for a in sorted(have)},
      "missing_pages": [hex(a) for a in missing],
      "failed_pages": [{"page_addr": hex(a), "detail": failed[a]} for a in sorted(failed)],
      "verify_mismatches": [hex(a) for a in verify_mismatches],
      "complete": not missing,
    })
    _atomic_write_json(out_dir / DUMP_MANIFEST_NAME, manifest)

  save_manifest()
  todo = [a for a in wanted if a not in have]
  print(f"Dump [0x{lo:08x}, 0x{hi:08x}): {len(wanted)} pages, {resumed} already on disk, {len(todo)} to read -> {out_dir}")

  t_start = time.monotonic()
  read_count = 0
  link_dead = False

  def capture(addr: int) -> bool:
    nonlocal read_count
    try:
      raw = read_page(addr)
    except (RuntimeError, TimeoutError) as exc:
      failed[addr] = str(exc)
      return False
    _atomic_write_bytes(_dump_page_path(out_dir, addr), raw)
    have[addr] = hashlib.sha256(raw).hexdigest()
    failed.pop(addr, None)
    read_count += 1
    save_manifest()
    return True

  # Two passes: the second retries pages that failed while the link was otherwise alive.
  for attempt in range(2):
    queue = [a for a in todo if a not in have]
    if not queue or link_dead:
      break
    consecutive_failed = 0
    for i, addr in enumerate(queue):
      ok = capture(addr)
      if not ok and _xcp_relink(xcp):
        ok = capture(addr)
      if ok:
        consecutive_failed = 0
        elapsed = max(time.monotonic() - t_start, 1e-6)
        rate = read_count * PAGE_SIZE / elapsed
        left = len([a for a in wanted if a not in have])
        print(f"  0x{addr:08x} ok  {len(have)}/{len(wanted)} pages  {rate:,.0f} B/s  about {left * PAGE_SIZE / rate / 60:.1f} min left")
        continue
      consecutive_failed += 1
      print(f"WARN: page 0x{addr:08x} unreadable ({failed[addr]})", file=sys.stderr)
      if consecutive_failed >= SURVEY_MAX_CONSECUTIVE_FAILED_PAGES:
        link_dead = True
        print(
          f"WARN: {consecutive_failed} pages in a row unreadable; the XCP link looks dead. "
          + f"Stopping with {len(queue) - i - 1} page(s) not tried. Run the same command again to resume.",
          file=sys.stderr,
        )
        break
    save_manifest()
    if attempt == 0 and failed and not link_dead:
      print(f"Retrying {len(failed)} failed page(s)")

  # Re-read a sample and compare. A page that differs is dropped so the next run reads it again.
  verified = 0
  if verify_pages > 0 and not link_dead:
    candidates = [a for a in wanted if a in have]
    for addr in random.sample(candidates, min(verify_pages, len(candidates))):
      try:
        again = read_page(addr)
      except (RuntimeError, TimeoutError):
        break
      if hashlib.sha256(again).hexdigest() == have[addr]:
        verified += 1
      else:
        verify_mismatches.append(addr)
        del have[addr]
        with suppress(OSError):
          _dump_page_path(out_dir, addr).unlink()
    verify_mismatches.sort()
    save_manifest()

  image_path: Path | None = None
  if all(a in have for a in wanted):
    image = b"".join(_dump_page_path(out_dir, a).read_bytes() for a in wanted)
    image_path = out_dir / f"{_sanitize_fw(radar_fw)}_{lo:08x}_{hi:08x}.bin"
    _atomic_write_bytes(image_path, image)
    manifest["image"] = {"file": image_path.name, "size": len(image), "sha256": hashlib.sha256(image).hexdigest()}
    save_manifest()

  elapsed = time.monotonic() - t_start
  return {
    "out_dir": str(out_dir),
    "range": [hex(lo), hex(hi)],
    "pages_total": len(wanted),
    "pages_on_disk": sum(1 for a in wanted if a in have),
    "pages_resumed": resumed,
    "pages_read": read_count,
    "failed_pages": [hex(a) for a in sorted(failed)],
    "verified_pages": verified,
    "verify_mismatches": [hex(a) for a in verify_mismatches],
    "complete": image_path is not None,
    "image_path": str(image_path) if image_path else None,
    "image_sha256": manifest.get("image", {}).get("sha256") if image_path else None,
    "elapsed_s": round(elapsed, 2),
    "bytes_per_s": round(read_count * PAGE_SIZE / elapsed, 1) if elapsed > 0 and read_count else None,
  }


def _print_dump_summary(res: dict) -> None:
  print(f"Dump: {res['pages_on_disk']}/{res['pages_total']} pages on disk "
        + f"({res['pages_read']} read this run, {res['pages_resumed']} from an earlier run) in {res['elapsed_s']} s")
  if res["bytes_per_s"]:
    full_min = (FLASH_APP_HI - FLASH_APP_LO) / res["bytes_per_s"] / 60
    print(f"Read rate {res['bytes_per_s']:,.0f} B/s: the whole application flash would take about {full_min:.0f} min")
  if res["verify_mismatches"]:
    print(f"WARNING: {len(res['verify_mismatches'])} page(s) read differently the second time and were dropped: "
          + ", ".join(res["verify_mismatches"]))
  else:
    print(f"Re-read check: {res['verified_pages']} page(s) matched")
  if res["complete"]:
    print(f"Image: {res['image_path']}\nsha256: {res['image_sha256']}")
  else:
    print(f"INCOMPLETE: {res['pages_total'] - res['pages_on_disk']} page(s) missing. Run the same command again to resume.")


def _default_backup_dir() -> Path:
  if os.path.isdir("/data") and os.access("/data", os.W_OK):
    return Path("/data/xcp_fd07_backups")
  return Path("./xcp_fd07_backups")


def _sanitize_fw(radar_fw: str) -> str:
  cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in radar_fw.strip())
  return cleaned or "unknown_fw"


def _save_fd07_backups(backup_dir: Path, *, radar_fw: str, fd07: bytes, enable_idx: int) -> tuple[Path, Path]:
  backup_dir.mkdir(parents=True, exist_ok=True)
  fw_tag = _sanitize_fw(radar_fw)
  stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
  record = {
    "schema_version": 1,
    "captured_utc": datetime.now(UTC).isoformat(),
    "radar_fw": radar_fw,
    "fd07_len": len(fd07),
    "enable_byte_idx": enable_idx,
    "enable_byte_val": fd07[enable_idx],
    "original_hex": fd07.hex(),
    "original_sha256": hashlib.sha256(fd07).hexdigest(),
  }
  ts_path = backup_dir / f"{fw_tag}_fd07_{stamp}.json"
  _atomic_write_json(ts_path, record)

  factory_path = backup_dir / f"{fw_tag}_fd07_factory_original.json"
  try:
    fd = os.open(factory_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
  except FileExistsError:
    pass
  else:
    try:
      os.write(fd, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
      os.fsync(fd)
    finally:
      os.close(fd)
  return ts_path, factory_path


def _load_backup_file(path: Path) -> tuple[bytes, str]:
  data = json.loads(path.read_text("utf-8"))
  raw_hex = str(data["original_hex"])
  raw = bytes.fromhex(raw_hex)
  expected_sha = data.get("original_sha256")
  if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
    raise ValueError(f"Backup SHA-256 mismatch in {path}")
  fd07_enable_index(raw)
  return raw, str(data.get("radar_fw") or "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Honda Bosch-A parked-only XCP FD07 enable/restore + survey tool")
  mode = p.add_mutually_exclusive_group()
  mode.add_argument("--status", action="store_true", help="Read radar FW, XCP status, and DID 0xFD07 (default, no writes)")
  mode.add_argument("--enable", action="store_true", help="Backup DID 0xFD07 and set XCP enable byte = 0x01 (requires --parked)")
  mode.add_argument("--disable", action="store_true", help="Backup DID 0xFD07 and set XCP enable byte = 0x00 (requires --parked)")
  mode.add_argument("--restore", type=Path, help="Restore exact DID 0xFD07 bytes from backup JSON (requires --parked)")
  mode.add_argument("--survey-only", action="store_true", help="Run read-only XCP flash survey without touching DID 0xFD07")
  mode.add_argument("--dump", action="store_true",
                    help="Read-only, resumable dump of application flash to disk without touching DID 0xFD07")

  p.add_argument("--parked", action="store_true", help="Confirm vehicle is parked cleanly before any write")
  p.add_argument("--bus", type=int, default=DEFAULT_BUS, help=f"Radar CAN bus index (default {DEFAULT_BUS})")
  p.add_argument("--backup-dir", type=Path, default=None, help="Directory for durable FD07 backups")
  p.add_argument("--survey", action="store_true", help="With --enable, also capture 4 KB constructor pages for layout survey")
  p.add_argument("--survey-pages", default=None, metavar="0xADDR,0xADDR,...",
                 help="Override survey pages with explicit comma-separated 4 KB-aligned flash addresses")
  p.add_argument("--survey-scan", nargs="+", default=None, metavar=("LO", "HI"),
                 help="Override survey pages with a scan of [LO, HI) in STEP bytes (STEP defaults to 4096): LO HI [STEP]")
  p.add_argument("--survey-out", type=Path, default=None, help="Output JSON path for --survey / --survey-only")
  p.add_argument("--dump-range", nargs=2, default=None, metavar=("LO", "HI"),
                 help="With --dump, read only [LO, HI) (4 KB aligned) instead of the whole application flash")
  p.add_argument("--dump-dir", type=Path, default=None, help="Output directory for --dump (rerun with the same one to resume)")
  p.add_argument("--dump-verify", type=int, default=DUMP_VERIFY_PAGES, metavar="N",
                 help=f"With --dump, re-read N random pages and compare (default {DUMP_VERIFY_PAGES}, 0 to skip)")
  p.add_argument("--allow-ignition-off", action="store_true", help="Allow running when Panda reports ignition off (bench only)")
  p.add_argument("--allow-unknown-fw", action="store_true", help="Allow non-36802-* firmware IDs (not recommended)")
  p.add_argument("--no-disconnect", action="store_true", help="Skip XCP 0xFE disconnect at exit")
  args = p.parse_args(argv)
  if not (args.status or args.enable or args.disable or args.restore or args.survey_only or args.dump):
    args.status = True
  if args.dump_range is not None and not args.dump:
    p.error("--dump-range requires --dump")
  if args.dump:
    try:
      dump_range_from_args(args)  # fail early on bad/out-of-range/misaligned addresses
    except ValueError as exc:
      p.error(str(exc))
  if args.survey_pages is not None and args.survey_scan is not None:
    p.error("--survey-pages and --survey-scan are mutually exclusive")
  if args.survey_pages is not None or args.survey_scan is not None:
    if not (args.survey or args.survey_only):
      p.error("--survey-pages/--survey-scan require --survey or --survey-only")
    try:
      survey_pages_from_args(args)  # fail early on bad/out-of-range/misaligned addresses
    except ValueError as exc:
      p.error(str(exc))
  return args


def run(
  argv: list[str] | None = None,
  *,
  panda=None,
  skip_proc_check: bool = False,
  passive_listen_s: float = 0.35,
  post_write_wait_s: float = 0.25,
) -> dict:
  args = parse_args(argv)
  is_write = bool(args.enable or args.disable or args.restore is not None)
  if is_write and not args.parked:
    raise RuntimeError("Write operation (--enable/--disable/--restore) requires --parked")
  if args.survey and not (args.enable or args.survey_only):
    raise RuntimeError("--survey is only valid with --enable (or use --survey-only)")

  restore_bytes: bytes | None = None
  restore_fw = ""
  if args.restore is not None:
    restore_bytes, restore_fw = _load_backup_file(args.restore)

  if not skip_proc_check:
    check_pandad_stopped()

  silent_mode, alloutput_mode = _safety_modes()
  owns_panda = panda is None
  if owns_panda:
    panda = _open_panda()

  session_changed = False
  xcp = XcpClient(panda, bus=args.bus)
  uds = IsoTpUds(panda, bus=args.bus)
  backup_dir = args.backup_dir or _default_backup_dir()
  result: dict = {
    "mode": (
      "enable" if args.enable else
      "disable" if args.disable else
      "restore" if args.restore is not None else
      "survey_only" if args.survey_only else
      "dump" if args.dump else
      "status"
    ),
    "bus": args.bus,
    "wrote_fd07": False,
  }

  try:
    panda.set_safety_mode(silent_mode)
    result["standstill_check"] = check_ignition_and_passive_standstill(
      panda,
      bus=args.bus,
      listen_s=passive_listen_s,
      allow_ignition_off=args.allow_ignition_off,
    )

    panda.set_safety_mode(alloutput_mode)

    # Probe XCP first without altering UDS state
    pre_connect = xcp.connect(timeout=0.25)
    result["xcp_pre_connect"] = pre_connect.hex() if pre_connect else None
    print(f"XCP pre-check CONNECT: {pre_connect.hex() if pre_connect else 'NO REPLY (locked)'}")

    if args.survey_only or args.dump:
      if pre_connect is None or pre_connect[0] != 0xFF:
        raise RuntimeError("XCP CONNECT unavailable; run --enable --parked first")
      try:
        ident_resp = uds.expect(b"\x22\xf1\x81", 0x62)
        radar_fw = ident_resp[3:].rstrip(b"\x00").decode("ascii", errors="replace").strip()
      except (RuntimeError, TimeoutError):
        radar_fw = "unknown_fw"
      result["radar_fw"] = radar_fw
      st = xcp.get_status()
      result["xcp_status"] = st.hex()
      if st[2] & 0x04:
        xcp.unlock()
      if args.dump:
        dump_lo, dump_hi = dump_range_from_args(args)
        dump_dir = args.dump_dir or (backup_dir / f"{_sanitize_fw(radar_fw)}_flash_dump")
        dump_res = run_flash_dump(
          xcp, radar_fw=radar_fw, out_dir=dump_dir, lo=dump_lo, hi=dump_hi, verify_pages=args.dump_verify
        )
        result["dump"] = dump_res
        _print_dump_summary(dump_res)
        return result
      survey_out = args.survey_out or (backup_dir / f"{_sanitize_fw(radar_fw)}_xcp_survey.json")
      survey_res = run_flash_survey(
        xcp, radar_fw=radar_fw, out_path=survey_out, pages_to_scan=survey_pages_from_args(args)
      )
      result["survey"] = survey_res
      result["survey_out"] = str(survey_out)
      _print_survey_summary(survey_res, survey_out)
      return result

    # 1. Confirm radar identity via UDS 22 F1 81
    ident = uds.expect(b"\x22\xf1\x81", 0x62)
    radar_fw = ident[3:].rstrip(b"\x00").decode("ascii", errors="replace").strip()
    result["radar_fw"] = radar_fw
    print(f"Radar FW (22 F1 81): {radar_fw}")
    if not args.allow_unknown_fw and not radar_fw.startswith("36802-"):
      raise RuntimeError(f"Unexpected radar FW '{radar_fw}' (expected '36802-*'); refusing UDS 10 60 / FD07")
    if args.restore is not None and restore_fw and not args.allow_unknown_fw and radar_fw != restore_fw:
      raise RuntimeError(f"Backup FW '{restore_fw}' does not match live radar '{radar_fw}'")

    # 2. Enter Engineering Session (10 60) + Unlock (27 61 / 27 62)
    uds.expect(b"\x10\x60", 0x50)
    session_changed = True
    seed_resp = uds.expect(b"\x27\x61", 0x67)
    if len(seed_resp) < 6:
      raise RuntimeError(f"Unexpected 27 61 response: {seed_resp.hex()}")
    seed = seed_resp[2:6]
    if seed != b"\x00\x00\x00\x00":
      uds.expect(b"\x27\x62" + key31(seed), 0x67)

    # 3. Read DID 0xFD07
    fd07_resp = uds.expect(b"\x22\xfd\x07", 0x62)
    if fd07_resp[:3] != b"\x62\xfd\x07":
      raise RuntimeError(f"Unexpected 22 FD 07 header: {fd07_resp.hex()}")
    fd07 = fd07_resp[3:]
    enable_idx = fd07_enable_index(fd07)
    cur_val = fd07[enable_idx]
    result.update({
      "fd07_len": len(fd07),
      "enable_byte_idx": enable_idx,
      "fd07_before_val": cur_val,
      "fd07_before_hex": fd07.hex(),
    })
    print(f"DID 0xFD07 ({len(fd07)}B): {fd07.hex()}  [byte[{enable_idx}] = 0x{cur_val:02x}]")

    if args.status:
      return result

    # 4. Compute proposed FD07 payload and validate invariants before writing
    if cur_val not in (0, 1):
      raise RuntimeError(f"Unexpected FD07[{enable_idx}] = 0x{cur_val:02x} (expected 0x00 or 0x01); refusing write")

    if args.enable:
      target_bytes = bytearray(fd07)
      target_bytes[enable_idx] = 1
      proposed = bytes(target_bytes)
    elif args.disable:
      target_bytes = bytearray(fd07)
      target_bytes[enable_idx] = 0
      proposed = bytes(target_bytes)
    else:
      assert restore_bytes is not None
      if len(restore_bytes) != len(fd07):
        raise RuntimeError(f"Backup FD07 length {len(restore_bytes)}B != live length {len(fd07)}B")
      proposed = restore_bytes

    diffs = [i for i in range(len(fd07)) if fd07[i] != proposed[i]]
    if (args.enable or args.disable) and diffs and diffs != [enable_idx]:
      raise AssertionError(f"Unexpected multi-byte FD07 diff at indices {diffs}")

    ts_backup, factory_backup = _save_fd07_backups(
      backup_dir,
      radar_fw=radar_fw,
      fd07=fd07,
      enable_idx=enable_idx,
    )
    result["backup_path"] = str(ts_backup)
    result["factory_backup_path"] = str(factory_backup)
    print(f"Saved FD07 backup: {ts_backup} (factory: {factory_backup})")

    if proposed == fd07:
      print(f"DID 0xFD07[{enable_idx}] already 0x{proposed[enable_idx]:02x}; skipping NVM write.")
      result["fd07_after_hex"] = fd07.hex()
    else:
      ack = uds.expect(b"\x2e\xfd\x07" + proposed, 0x6E, timeout=2.0, pending_timeout=5.0)
      if ack[:3] != b"\x6e\xfd\x07":
        raise RuntimeError(f"Unexpected 2E FD 07 ACK: {ack.hex()}")
      readback_resp = uds.expect(b"\x22\xfd\x07", 0x62)
      readback = readback_resp[3:]
      if readback != proposed:
        raise RuntimeError(f"FD07 readback mismatch: got {readback.hex()}, expected {proposed.hex()}")
      result["wrote_fd07"] = True
      result["fd07_after_hex"] = readback.hex()
      print(f"Wrote DID 0xFD07[{enable_idx}] = 0x{proposed[enable_idx]:02x} (ACK + readback verified)")

    # Give radar scheduler a brief moment to apply NVM/RAM state
    t_wait = time.monotonic() + post_write_wait_s
    while time.monotonic() < t_wait:
      if hasattr(panda, "send_heartbeat"):
        panda.send_heartbeat(False)
      panda.can_recv()
      time.sleep(0.01)

    if args.disable or (args.restore is not None and proposed[enable_idx] == 0):
      post_conn = xcp.connect(timeout=0.3)
      result["xcp_post_connect"] = post_conn.hex() if post_conn else None
      print(f"XCP post-disable CONNECT: {post_conn.hex() if post_conn else 'NO REPLY (disabled cleanly)'}")
      return result

    # 5. Verify live XCP session + read-only 64B banner SHORT_UPLOAD
    conn = xcp.connect(timeout=0.5)
    if conn is None or conn[0] != 0xFF or len(conn) < 8 or conn[3] != 8:
      raise RuntimeError(f"XCP CONNECT still failed after enabling FD07[{enable_idx}]: {conn.hex() if conn else 'NO REPLY'}")
    result["xcp_post_connect"] = conn.hex()
    st = xcp.get_status()
    result["xcp_status"] = st.hex()
    if st[2] & 0x04:
      xcp.unlock()
    banner = xcp.read_flash(FLASH_APP_LO, BANNER_LEN)
    banner_ascii = banner.split(b"\x00", 1)[0].decode("ascii", errors="replace")
    result["banner_ascii"] = banner_ascii
    result["banner_sha256"] = hashlib.sha256(banner).hexdigest()
    print(f"XCP UNLOCK + FLASH OK: CONNECT={conn.hex()} STATUS={st.hex()} BANNER={banner_ascii!r}")

    if args.survey:
      survey_out = args.survey_out or (backup_dir / f"{_sanitize_fw(radar_fw)}_xcp_survey.json")
      survey_res = run_flash_survey(
        xcp, radar_fw=radar_fw, out_path=survey_out, pages_to_scan=survey_pages_from_args(args)
      )
      result["survey"] = survey_res
      result["survey_out"] = str(survey_out)
      _print_survey_summary(survey_res, survey_out)

    return result
  finally:
    if not args.no_disconnect:
      with suppress(RuntimeError, TimeoutError, OSError):
        xcp.disconnect()
    if session_changed:
      with suppress(RuntimeError, TimeoutError, OSError):
        uds.request(b"\x10\x01", timeout=0.6)
    with suppress(RuntimeError, OSError):
      panda.set_safety_mode(silent_mode)
    if owns_panda and hasattr(panda, "close"):
      with suppress(RuntimeError, OSError):
        panda.close()


def _print_survey_summary(survey_res: dict, out_path: Path) -> None:
  rec = survey_res.get("reconstructed")
  print(f"Survey saved ({len(survey_res.get('pages', []))} pages): {out_path}")
  if survey_res.get("incomplete"):
    err = survey_res.get("survey_error") or {}
    print(f"WARNING: survey is PARTIAL — first unreadable page {err.get('page_addr')} ({err.get('detail')}). "
          + "Enable/flash completed; re-run --survey-only to retry the readback.")
    failed = survey_res.get("failed_pages") or []
    if failed:
      print(f"WARNING: {len(failed)} page(s) unreadable and skipped: {', '.join(f['page_addr'] for f in failed)}. "
            + "The readable pages were still saved.")
  if rec and rec.get("status") in ("ok", "low_confidence"):
    print(
      f"Reconstructed Array B [{rec['status']}]: base={rec['array_b_base']} "
      + f"hdr={rec['hdr']} rec0={rec['rec0']} kin=+{rec['kin_offset']} lat=+{rec['lat_offset']} (hits={rec['hits']})"
    )
    if "layout_snippet" in survey_res:
      print("\nReady-to-paste _ArrayBLayout:\n" + survey_res["layout_snippet"])
  else:
    print(f"Reconstruction status: {rec}")


def main(argv: list[str] | None = None) -> int:
  try:
    run(argv)
    return 0
  except (RuntimeError, ValueError, TimeoutError, OSError, AssertionError, KeyError, json.JSONDecodeError) as exc:
    print(f"ERROR: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())

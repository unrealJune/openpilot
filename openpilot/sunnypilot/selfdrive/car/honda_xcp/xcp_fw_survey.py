"""Parked-only, read-only Bosch-A XCP firmware survey that logs unknown FW pages into rlogs."""
from __future__ import annotations

import atexit
import base64
from collections import Counter, deque
from collections.abc import Iterable
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import zlib

from opendbc.car.honda.values import HondaFlags
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import (
  _DEFAULT_SENDER_LOCK_PATH,
  _default_sender_lock_path,
  _extract_fwd_radar_fw,
  _resolve_array_b_layout_optional,
  F4_TIMEOUT_DRAIN_NS,
  F4_TIMEOUT_NS,
  HANDSHAKE_RETRY_NS,
  STARTUP_DELAY_NS,
  XCP_BUS,
  XCP_CTO,
  XCP_DTO,
  key_for_seed,
)

FLASH_APP_LO = 0x00030000
FLASH_APP_HI = 0x00180000
PAGE_SIZE = 4096
BANNER_ADDR = FLASH_APP_LO
BANNER_LEN = 64

# All 9 verified Bosch-A sibling flash images place the Array B constructors inside [0xA7000, 0xAF000),
# ordered so common clusters (TGG/TLA/TVA/TWA/TJB/TXM/TGH/TBA) match within the first 1-4 pages.
SURVEY_CTOR_PAGES: tuple[int, ...] = (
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

ALLOWED_SURVEY_CMDS = frozenset({0xFF, 0xFD, 0xF8, 0xF7, 0xF4})
_CMD_CONNECT = bytes([0xFF, 0x00, 0, 0, 0, 0, 0, 0])
_CMD_GET_STATUS = bytes([0xFD, 0, 0, 0, 0, 0, 0, 0])
_CMD_GET_SEED = bytes([0xF8, 0x00, 0x04, 0, 0, 0, 0, 0])

SURVEY_VERSION = 1
_MAX_CHUNK_RETRIES = 4
_MAX_HANDSHAKE_RETRIES = 6
# Every constructor page may fail once; beyond that, finalize rather than loop.
_MAX_FAILED_PAGES = len(SURVEY_CTOR_PAGES)

# VLE instruction signatures around Array B clear/constructor loop:
# - e_cmpli cr0, r31, 40        -> 18 9f a8 28
# - e_li    r4, 5456 (8B hdr)   -> 70 82 05 50
# - e_li    r4, 5464 (16B hdr)  -> 70 82 05 58
# - e_li    r4, 384             -> 70 80 01 80
_PAT_CMPLI_40 = bytes.fromhex("189fa828")
_PAT_LI_5456 = bytes.fromhex("70820550")
_PAT_LI_5464 = bytes.fromhex("70820558")
_PAT_LI_384 = bytes.fromhex("70800180")


def validate_survey_cto(payload: bytes) -> bytes:
  """Validate a read-only XCP CTO targeting application flash [0x00030000, 0x00180000)."""
  raw = bytes(payload)
  if len(raw) != 8:
    raise ValueError(f"XCP CTO must be 8 bytes, got {len(raw)}")
  cmd = raw[0]
  if cmd not in ALLOWED_SURVEY_CMDS:
    raise ValueError(f"Disallowed/non-read-only XCP opcode in survey: 0x{cmd:02x}")
  if cmd == 0xF4:
    size = raw[1]
    if not (1 <= size <= 7):
      raise ValueError(f"SHORT_UPLOAD size must be 1..7, got {size}")
    if raw[2] != 0 or raw[3] != 0:
      raise ValueError(f"SHORT_UPLOAD ext/reserved bytes must be 0, got {raw[2]:02x} {raw[3]:02x}")
    addr = int.from_bytes(raw[4:8], "big")
    if addr < FLASH_APP_LO or addr + size > FLASH_APP_HI:
      raise ValueError(
        f"SHORT_UPLOAD out of flash bounds: 0x{addr:08x}+{size} outside [0x{FLASH_APP_LO:08x}, 0x{FLASH_APP_HI:08x}]"
      )
  return raw


def build_flash_short_upload(addr: int, size: int) -> bytes:
  return validate_survey_cto(bytes([0xF4, size, 0x00, 0x00]) + addr.to_bytes(4, "big"))


def _contiguous_runs(pages: dict[int, bytes]) -> list[tuple[int, bytes]]:
  runs: list[tuple[int, bytes]] = []
  cur_start: int | None = None
  cur_buf = bytearray()
  prev_addr: int | None = None
  for addr in sorted(pages):
    raw = pages[addr]
    if len(raw) != PAGE_SIZE:
      continue
    if cur_start is None or prev_addr is None or addr != prev_addr + PAGE_SIZE:
      if cur_start is not None:
        runs.append((cur_start, bytes(cur_buf)))
      cur_start = addr
      cur_buf = bytearray(raw)
    else:
      cur_buf.extend(raw)
    prev_addr = addr
  if cur_start is not None:
    runs.append((cur_start, bytes(cur_buf)))
  return runs


def reconstruct_array_b_layout(pages: dict[int, bytes]) -> dict | None:
  """Reconstruct Array B base, bank header, REC0, and kin/lat offsets from VLE ctor pages."""
  runs = _contiguous_runs(pages)
  anchors: list[tuple[int, int, int, bytes]] = []
  for span_start, blob in runs:
    for total_sz, pat in ((5456, _PAT_LI_5456), (5464, _PAT_LI_5464)):
      idx = 0
      while (j := blob.find(pat, idx)) >= 0:
        if (j & 1) == 0:
          pre = blob[max(0, j - 0x40) : j]
          post = blob[j : j + 0x20]
          if _PAT_CMPLI_40 in pre and _PAT_LI_384 in post:
            anchors.append((span_start + j, total_sz, span_start, blob))
        idx = j + 2

  if not anchors:
    return None
  if len(anchors) > 1:
    return {
      "status": "ambiguous_anchors",
      "anchors": [hex(a[0]) for a in anchors],
    }

  anchor_addr, total_sz, span_start, blob = anchors[0]
  if anchor_addr - 0x400 < span_start:
    needed_page = ((anchor_addr // PAGE_SIZE) * PAGE_SIZE) - PAGE_SIZE
    return {
      "status": "need_prev_page",
      "needed_page": needed_page,
      "needed_page_hex": hex(needed_page),
      "anchor_addr": hex(anchor_addr),
      "total_size": total_sz,
    }

  hdr = 16 if total_sz == 5464 else 8
  kin_offset, lat_offset = (16, 22) if hdr == 16 else (18, 24)
  lo = (anchor_addr - 0x400) - span_start
  hi = anchor_addr - span_start
  sub = blob[lo:hi]
  counts: Counter[int] = Counter()
  for i in range(0, max(0, len(sub) - 4), 2):
    w0 = int.from_bytes(sub[i : i + 4], "big")
    masked = w0 & 0xFC1FFFFF
    if masked not in (0x7008E003, 0x7008E004):
      continue
    hi16 = 0x4003 if masked == 0x7008E003 else 0x4004
    rd = (w0 >> 21) & 0x1F
    for k in range(4, min(20, len(sub) - i - 3), 2):
      w1 = int.from_bytes(sub[i + k : i + k + 4], "big")
      if (w1 >> 26) == 7 and ((w1 >> 21) & 0x1F) == rd and ((w1 >> 16) & 0x1F) == rd:
        imm = struct.unpack(">h", sub[i + k + 2 : i + k + 4])[0]
        if (hi16 == 0x4003 and imm >= 0) or (hi16 == 0x4004 and imm < 0):
          addr = (hi16 << 16) + imm
          if 0x40030000 <= addr < 0x4003C000:
            counts[addr] += 1
        break

  if not counts:
    return {
      "status": "no_ram_base_found",
      "anchor_addr": hex(anchor_addr),
      "total_size": total_sz,
    }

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


def encode_page_record(
  *,
  car_fp: str,
  radar_fw: str | None,
  banner_sha256: str,
  page_addr: int,
  data: bytes,
) -> dict:
  if len(data) != PAGE_SIZE:
    raise ValueError(f"Expected {PAGE_SIZE} B page, got {len(data)}")
  compressed = zlib.compress(data, level=9)
  return {
    "survey_version": SURVEY_VERSION,
    "car_fp": car_fp,
    "radar_fw": radar_fw or "",
    "banner_sha256": banner_sha256,
    "page_addr": hex(page_addr),
    "size": len(data),
    "sha256": hashlib.sha256(data).hexdigest(),
    "zlib_b64": base64.b64encode(compressed).decode("ascii"),
  }


class XcpFwSurvey:
  """Parked-only, read-only XCP flash survey for unmapped Honda Bosch-A radars."""

  @staticmethod
  def is_eligible(CP) -> bool:
    if (
      "REPLAY" in os.environ
      or getattr(CP, "brand", None) != "honda"
      or not bool(CP.flags & HondaFlags.BOSCH)
      or bool(CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD))
      or bool(CP.passive)
    ):
      return False
    if os.environ.get("XCP_FW_SURVEY_FORCE") == "1":
      return True
    return _resolve_array_b_layout_optional(CP) is None

  def __init__(
    self,
    CP,
    *,
    sender=None,
    sender_lock_path: Path | object | None = _DEFAULT_SENDER_LOCK_PATH,
    pages_to_scan: Iterable[int] | None = None,
    survey_out_path: Path | None = None,
  ) -> None:
    self.car_fp = str(getattr(CP, "carFingerprint", "") or "")
    self.radar_fw = _extract_fwd_radar_fw(CP)
    self._sender = sender
    self._survey_out_path = Path(survey_out_path) if survey_out_path is not None else None
    self._sender_lock_fd: int | None = None
    self._closed = False

    self.enabled = False
    self.done = False
    self.state = "DISABLED"
    self.status_reason: str | None = None

    self._tx_armed = False
    self._tx_armed_ns = 0
    self._last_handshake_tx_ns = -HANDSHAKE_RETRY_NS
    self._drain_until_ns = 0
    self._in_flight: tuple[str, int, int, int] | None = None  # (kind, addr, size, sent_ns)
    self._handshake_retries = 0
    self._chunk_retries = 0

    self._last_v_ego = 0.0
    self._last_standstill: bool | None = None
    self._connect_hex = ""
    self._seed_bytes: bytes | None = None

    self._banner_buf = bytearray()
    self._banner_ascii = ""
    self._banner_hex = ""
    self._banner_sha256 = ""

    resolved_pages = SURVEY_CTOR_PAGES if pages_to_scan is None else pages_to_scan
    self._pending_pages: deque[int] = deque()
    for p in resolved_pages:
      if p < FLASH_APP_LO or p + PAGE_SIZE > FLASH_APP_HI or (p % PAGE_SIZE) != 0:
        raise ValueError(f"Invalid flash survey page address: 0x{p:08x}")
      if p not in self._pending_pages:
        self._pending_pages.append(p)
    self._cur_page: int | None = None
    self._cur_page_buf = bytearray()
    self._failed_pages: list[int] = []
    self._pages: dict[int, bytes] = {}
    self.reconstructed: dict | None = None

    self._lock = threading.RLock()

    if not self.is_eligible(CP):
      return

    if sender_lock_path is _DEFAULT_SENDER_LOCK_PATH:
      resolved_lock_path = _default_sender_lock_path() if self._sender is not None else None
    else:
      resolved_lock_path = Path(sender_lock_path) if isinstance(sender_lock_path, (str, Path)) else None

    if resolved_lock_path is not None:
      fd = os.open(resolved_lock_path, os.O_CREAT | os.O_RDWR, 0o644)
      try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
      except BlockingIOError:
        os.close(fd)
        cloudlog.warning("xcp_fw_survey: sender lock held by another process, refusing second sender")
        return
      self._sender_lock_fd = fd

    self.enabled = True
    self.state = "NEED_CONNECT"
    atexit.register(self.close)

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    lock_fd = self._sender_lock_fd
    self._sender_lock_fd = None
    if lock_fd is not None:
      try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
      except OSError:
        pass
      try:
        os.close(lock_fd)
      except OSError:
        pass

  def arm_tx(self, now_ns: int) -> None:
    with self._lock:
      if self.enabled and not self._tx_armed:
        self._tx_armed = True
        self._tx_armed_ns = int(now_ns)

  def _is_parked_locked(self) -> bool:
    return abs(self._last_v_ego) < 0.1 and (self._last_standstill is not False)

  def _send_cto(self, pkt: bytes) -> None:
    if self._sender is None:
      return
    self._sender.send(XCP_CTO, validate_survey_cto(pkt), XCP_BUS)

  def _reset_wait_state_locked(self) -> None:
    if self.state == "WAIT_PAGE":
      self.state = "READ_PAGES"
    elif self.state == "WAIT_BANNER":
      self.state = "NEED_BANNER"
    elif self.state in ("WAIT_CONNECT", "WAIT_STATUS", "WAIT_SEED", "WAIT_UNLOCK"):
      self.state = "NEED_CONNECT"

  def _abort_survey_locked(self, reason: str) -> None:
    self.done = True
    self.state = "DONE"
    self.status_reason = reason
    self._in_flight = None
    cloudlog.event(
      "xcp_fw_survey_done",
      survey_version=SURVEY_VERSION,
      status=reason,
      car_fp=self.car_fp,
      radar_fw=self.radar_fw or "",
      banner_ascii=self._banner_ascii,
      banner_sha256=self._banner_sha256,
      pages_captured=[hex(a) for a in sorted(self._pages)],
      failed_pages=[hex(a) for a in self._failed_pages],
      reconstructed=self.reconstructed,
    )
    self._write_backup_json_locked()

  def _abandon_current_page_locked(self, reason: str) -> None:
    """Give up on the in-progress page (unreadable region) and continue with the remaining pages.

    Pages already captured are kept. Only when nothing is left to scan (or the failure cap is hit)
    does the survey finalize, writing whatever was captured as a partial result.
    """
    abandoned = self._cur_page
    if abandoned is not None and abandoned not in self._failed_pages:
      self._failed_pages.append(abandoned)
    cloudlog.warning(f"xcp_fw_survey: abandoning page {hex(abandoned) if abandoned is not None else None} ({reason})")
    self._cur_page = None
    self._cur_page_buf.clear()
    self._chunk_retries = 0
    self._in_flight = None
    if self._pending_pages and len(self._failed_pages) <= _MAX_FAILED_PAGES:
      self.state = "READ_PAGES"
      return
    self.done = True
    self.state = "DONE"
    self.status_reason = "complete_partial"
    cloudlog.event(
      "xcp_fw_survey_done",
      survey_version=SURVEY_VERSION,
      status="complete_partial",
      car_fp=self.car_fp,
      radar_fw=self.radar_fw or "",
      banner_ascii=self._banner_ascii,
      banner_sha256=self._banner_sha256,
      pages_captured=[hex(a) for a in sorted(self._pages)],
      failed_pages=[hex(a) for a in self._failed_pages],
      reconstructed=self.reconstructed,
    )
    self._write_backup_json_locked()

  def _handle_dto_locked(self, dat: bytes, now_ns: int) -> None:
    if self._in_flight is None or not dat:
      return
    if now_ns < self._drain_until_ns and self.state != "WAIT_CONNECT":
      return
    kind, _addr, size, _sent_ns = self._in_flight
    pid = dat[0]

    if pid == 0xFE:
      self._in_flight = None
      self._drain_until_ns = now_ns + F4_TIMEOUT_DRAIN_NS
      if kind in ("BANNER", "PAGE"):
        self._chunk_retries += 1
        if self._chunk_retries > _MAX_CHUNK_RETRIES:
          if kind == "PAGE":
            self._abandon_current_page_locked("error_xcp_fe_limit")
          else:
            self._abort_survey_locked("error_xcp_fe_limit")
          return
        # Session lock/reset: re-unlock while keeping page progress
        self.state = "NEED_CONNECT"
        self._handshake_retries = 0
      else:
        self._handshake_retries += 1
        if self._handshake_retries > _MAX_HANDSHAKE_RETRIES:
          self._abort_survey_locked("error_handshake_fe_limit")
          return
        self.state = "NEED_CONNECT"
        self.last_handshake_tx_ns_reset(now_ns)
      return

    if pid != 0xFF:
      return

    if kind == "CONNECT" and self.state == "WAIT_CONNECT":
      self._in_flight = None
      self._connect_hex = dat.hex()
      self.state = "NEED_STATUS"
      self._handshake_retries = 0
      return
    if kind == "STATUS" and self.state == "WAIT_STATUS":
      self._in_flight = None
      locked = len(dat) >= 3 and bool(dat[2] & 0x04)
      self.state = "NEED_SEED" if locked else "NEED_BANNER"
      return
    if kind == "SEED" and self.state == "WAIT_SEED":
      self._in_flight = None
      if len(dat) < 2:
        self.state = "NEED_CONNECT"
        return
      seed_len = dat[1]
      if seed_len == 0:
        self.state = "NEED_BANNER"
      elif len(dat) >= 6:
        self._seed_bytes = bytes(dat[2:6])
        self.state = "NEED_UNLOCK"
      else:
        self.state = "NEED_CONNECT"
      return
    if kind == "UNLOCK" and self.state == "WAIT_UNLOCK":
      self._in_flight = None
      self.state = "NEED_BANNER"
      self._chunk_retries = 0
      return

    if kind == "BANNER" and self.state == "WAIT_BANNER":
      if len(dat) != 1 + size:
        self._in_flight = None
        self._drain_until_ns = now_ns + F4_TIMEOUT_DRAIN_NS
        self._chunk_retries += 1
        if self._chunk_retries > _MAX_CHUNK_RETRIES:
          self._abort_survey_locked("error_banner_len_mismatch")
        else:
          self.state = "NEED_BANNER"
        return
      self._in_flight = None
      self._chunk_retries = 0
      self._banner_buf.extend(dat[1 : 1 + size])
      if len(self._banner_buf) >= BANNER_LEN:
        banner_bytes = bytes(self._banner_buf[:BANNER_LEN])
        raw_txt = banner_bytes[4:64].split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()
        self._banner_ascii = raw_txt
        self._banner_hex = banner_bytes.hex()
        self._banner_sha256 = hashlib.sha256(banner_bytes).hexdigest()
        cloudlog.event(
          "xcp_fw_survey_meta",
          survey_version=SURVEY_VERSION,
          car_fp=self.car_fp,
          radar_fw=self.radar_fw or "",
          banner_ascii=self._banner_ascii,
          banner_hex=self._banner_hex,
          banner_sha256=self._banner_sha256,
          connect_hex=self._connect_hex,
          ctor_pages_planned=[hex(p) for p in self._pending_pages],
        )
        self.state = "READ_PAGES"
      else:
        self.state = "NEED_BANNER"
      return

    if kind == "PAGE" and self.state == "WAIT_PAGE":
      if len(dat) != 1 + size:
        self._in_flight = None
        self._drain_until_ns = now_ns + F4_TIMEOUT_DRAIN_NS
        self._chunk_retries += 1
        if self._chunk_retries > _MAX_CHUNK_RETRIES:
          self._abandon_current_page_locked("error_page_len_mismatch")
        else:
          self.state = "READ_PAGES"
        return
      self._in_flight = None
      self._chunk_retries = 0
      self._cur_page_buf.extend(dat[1 : 1 + size])
      if len(self._cur_page_buf) >= PAGE_SIZE and self._cur_page is not None:
        page_addr = self._cur_page
        page_bytes = bytes(self._cur_page_buf[:PAGE_SIZE])
        self._pages[page_addr] = page_bytes
        self._cur_page = None
        self._cur_page_buf.clear()

        rec = encode_page_record(
          car_fp=self.car_fp,
          radar_fw=self.radar_fw,
          banner_sha256=self._banner_sha256,
          page_addr=page_addr,
          data=page_bytes,
        )
        cloudlog.event("xcp_fw_survey_page", **rec)

        reconstructed = reconstruct_array_b_layout(self._pages)
        self.reconstructed = reconstructed
        if reconstructed is not None:
          status = reconstructed.get("status")
          if status == "need_prev_page":
            needed = int(reconstructed["needed_page"])
            if needed >= FLASH_APP_LO and needed not in self._pages and needed not in self._pending_pages and needed not in self._failed_pages:
              self._pending_pages.appendleft(needed)
          elif status in ("ok", "low_confidence", "ambiguous_anchors"):
            self.done = True
            self.state = "DONE"
            self.status_reason = "complete"
            cloudlog.event(
              "xcp_fw_survey_done",
              survey_version=SURVEY_VERSION,
              status="complete",
              car_fp=self.car_fp,
              radar_fw=self.radar_fw or "",
              banner_ascii=self._banner_ascii,
              banner_sha256=self._banner_sha256,
              pages_captured=[hex(a) for a in sorted(self._pages)],
              failed_pages=[hex(a) for a in self._failed_pages],
              reconstructed=reconstructed,
            )
            self._write_backup_json_locked()
            return

        if not self._pending_pages:
          self.done = True
          self.state = "DONE"
          self.status_reason = "complete_no_anchor"
          cloudlog.event(
            "xcp_fw_survey_done",
            survey_version=SURVEY_VERSION,
            status="complete_no_anchor",
            car_fp=self.car_fp,
            radar_fw=self.radar_fw or "",
            banner_ascii=self._banner_ascii,
            banner_sha256=self._banner_sha256,
            pages_captured=[hex(a) for a in sorted(self._pages)],
            failed_pages=[hex(a) for a in self._failed_pages],
            reconstructed=self.reconstructed,
          )
          self._write_backup_json_locked()
          return
      self.state = "READ_PAGES"

  def last_handshake_tx_ns_reset(self, now_ns: int) -> None:
    self._last_handshake_tx_ns = now_ns

  def _write_backup_json_locked(self) -> None:
    if self._survey_out_path is None:
      return
    payload = {
      "survey_version": SURVEY_VERSION,
      "status": self.status_reason,
      "car_fp": self.car_fp,
      "radar_fw": self.radar_fw or "",
      "banner_ascii": self._banner_ascii,
      "banner_hex": self._banner_hex,
      "banner_sha256": self._banner_sha256,
      "reconstructed": self.reconstructed,
      "failed_pages": [hex(a) for a in self._failed_pages],
      "pages": [
        encode_page_record(
          car_fp=self.car_fp,
          radar_fw=self.radar_fw,
          banner_sha256=self._banner_sha256,
          page_addr=addr,
          data=self._pages[addr],
        )
        for addr in sorted(self._pages)
      ],
    }
    self._survey_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = self._survey_out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, self._survey_out_path)

  def _build_next_cto_locked(self, now_ns: int) -> bytes | None:
    if self.done or not self._tx_armed or now_ns - self._tx_armed_ns < STARTUP_DELAY_NS:
      return None
    if not self._is_parked_locked():
      return None
    if self._in_flight is not None or now_ns < self._drain_until_ns:
      return None

    if self.state == "NEED_CONNECT":
      if now_ns - self._last_handshake_tx_ns < HANDSHAKE_RETRY_NS:
        return None
      self._last_handshake_tx_ns = now_ns
      self._in_flight = ("CONNECT", 0, 0, now_ns)
      self.state = "WAIT_CONNECT"
      return _CMD_CONNECT
    if self.state == "NEED_STATUS":
      self._in_flight = ("STATUS", 0, 0, now_ns)
      self.state = "WAIT_STATUS"
      return _CMD_GET_STATUS
    if self.state == "NEED_SEED":
      self._in_flight = ("SEED", 0, 0, now_ns)
      self.state = "WAIT_SEED"
      return _CMD_GET_SEED
    if self.state == "NEED_UNLOCK":
      if self._seed_bytes is None:
        self.state = "NEED_CONNECT"
        return None
      key = key_for_seed(self._seed_bytes)
      pkt = bytes([0xF7, 0x04]) + key + bytes(2)
      self._in_flight = ("UNLOCK", 0, 0, now_ns)
      self.state = "WAIT_UNLOCK"
      return pkt

    if self.state == "NEED_BANNER" and len(self._banner_buf) >= BANNER_LEN:
      self.state = "READ_PAGES"

    if self.state == "NEED_BANNER":
      off = len(self._banner_buf)
      sz = min(7, BANNER_LEN - off)
      addr = BANNER_ADDR + off
      self._in_flight = ("BANNER", addr, sz, now_ns)
      self.state = "WAIT_BANNER"
      return build_flash_short_upload(addr, sz)

    if self.state == "READ_PAGES":
      if self._cur_page is None:
        while self._pending_pages:
          cand = self._pending_pages.popleft()
          if cand not in self._pages:
            self._cur_page = cand
            self._cur_page_buf.clear()
            break
      if self._cur_page is None:
        self.done = True
        self.state = "DONE"
        return None
      off = len(self._cur_page_buf)
      sz = min(7, PAGE_SIZE - off)
      addr = self._cur_page + off
      self._in_flight = ("PAGE", addr, sz, now_ns)
      self.state = "WAIT_PAGE"
      return build_flash_short_upload(addr, sz)

    return None

  def step_io(
    self,
    can_strs: list[bytes],
    now_ns: int,
    *,
    v_ego: float | None = None,
    standstill: bool | None = None,
  ) -> bool:
    """Process one messaging cycle of CAN DTO frames and emit at most one read-only CTO while parked."""
    if not self.enabled or self.done:
      return False
    from openpilot.selfdrive.pandad import can_capnp_to_list

    can_list = can_capnp_to_list(can_strs) if can_strs else []
    pkt: bytes | None = None
    with self._lock:
      if v_ego is not None:
        self._last_v_ego = float(v_ego)
      if standstill is not None:
        self._last_standstill = bool(standstill)
      if not self._tx_armed:
        self._tx_armed = True
        self._tx_armed_ns = int(now_ns)

      if not self._is_parked_locked():
        self._in_flight = None
        self._reset_wait_state_locked()
        self._drain_until_ns = now_ns + F4_TIMEOUT_DRAIN_NS
        return False

      for _, packet in can_list:
        for addr, dat, src in packet:
          if src == XCP_BUS and addr == XCP_DTO:
            self._handle_dto_locked(bytes(dat), now_ns)

      if self._in_flight is not None:
        kind, _addr, _size, sent_ns = self._in_flight
        if now_ns - sent_ns >= F4_TIMEOUT_NS:
          self._in_flight = None
          self._drain_until_ns = now_ns + F4_TIMEOUT_DRAIN_NS
          if kind in ("BANNER", "PAGE"):
            self._chunk_retries += 1
            if self._chunk_retries > _MAX_CHUNK_RETRIES:
              if kind == "PAGE":
                self._abandon_current_page_locked("error_timeout_limit")
              else:
                self._abort_survey_locked("error_timeout_limit")
                return False
            else:
              self.state = "NEED_BANNER" if kind == "BANNER" else "READ_PAGES"
          else:
            self._handshake_retries += 1
            if self._handshake_retries > _MAX_HANDSHAKE_RETRIES:
              self._abort_survey_locked("error_handshake_timeout_limit")
              return False
            self.state = "NEED_CONNECT"

      pkt = self._build_next_cto_locked(now_ns)
    if pkt is not None:
      self._send_cto(pkt)
    return bool(can_strs) or (pkt is not None)

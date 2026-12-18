#!/usr/bin/env python3
"""Extract Honda Bosch-A XCP firmware survey pages from shared route rlogs and reconstruct Array B layout."""
from __future__ import annotations

import argparse
import base64
import bz2
from collections.abc import Iterable, Iterator
import hashlib
import json
from pathlib import Path
import re
import sys
import zlib

from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_fw_survey import PAGE_SIZE, reconstruct_array_b_layout
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger import (
  WAYB_DEFAULT_OUT18_BASE,
  WAYB_DEFAULT_P_BASE,
  WAYB_DEFAULT_T1_BASE,
)

SURVEY_EVENTS = frozenset({"xcp_fw_survey_meta", "xcp_fw_survey_page", "xcp_fw_survey_done"})


def _decompress_log_bytes(raw: bytes, suffix: str) -> bytes:
  if suffix == ".zst" or raw.startswith(b"\x28\xb5\x2f\xfd"):
    import zstandard as zstd
    with zstd.ZstdDecompressor().stream_reader(raw) as reader:
      return reader.read()
  if suffix == ".bz2" or raw.startswith(b"BZh9"):
    return bz2.decompress(raw)
  return raw


def _segment_sort_key(path: Path) -> tuple[int, str]:
  m = re.search(r"--(\d+)(?:/|$)", str(path))
  return (int(m.group(1)) if m else 0, str(path))


def _expand_local_paths(targets: Iterable[str]) -> tuple[list[Path], list[str]]:
  local_files: list[Path] = []
  remote_ids: list[str] = []
  for item in targets:
    p = Path(item)
    if p.is_file():
      local_files.append(p)
    elif p.is_dir():
      found: list[Path] = []
      for pat in ("rlog", "rlog.zst", "rlog.bz2", "qlog", "qlog.zst", "qlog.bz2", "*.jsonl"):
        found.extend(p.rglob(pat))
      local_files.extend(sorted(set(found), key=_segment_sort_key))
    else:
      remote_ids.append(item)
  return local_files, remote_ids


def _iter_log_messages_from_file(path: Path) -> Iterator[tuple[str, str]]:
  """Yield (kind, payload) pairs where kind is 'logMessage' or 'carFw' summary JSON."""
  if path.suffix == ".jsonl":
    for line in path.read_text("utf-8", errors="replace").splitlines():
      if line.strip():
        yield ("logMessage", line)
    return

  from openpilot.cereal import log as capnp_log

  raw = _decompress_log_bytes(path.read_bytes(), path.suffix)
  for evt in capnp_log.Event.read_multiple_bytes(raw):
    which = evt.which()
    if which == "logMessage":
      yield ("logMessage", str(evt.logMessage))
    elif which == "carParams":
      cp = evt.carParams
      for fw in getattr(cp, "carFw", ()) or ():
        if str(getattr(fw, "ecu", "")).lower() == "fwdradar":
          ver = bytes(fw.fwVersion).split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
          yield ("carParams", json.dumps({
            "car_fp": str(cp.carFingerprint),
            "radar_fw": ver,
          }))


def _iter_log_messages_from_route(route_id: str) -> Iterator[tuple[str, str]]:
  from openpilot.tools.lib.logreader import LogReader

  for evt in LogReader(route_id):
    which = evt.which()
    if which == "logMessage":
      yield ("logMessage", str(evt.logMessage))
    elif which == "carParams":
      cp = evt.carParams
      for fw in getattr(cp, "carFw", ()) or ():
        if str(getattr(fw, "ecu", "")).lower() == "fwdradar":
          ver = bytes(fw.fwVersion).split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
          yield ("carParams", json.dumps({
            "car_fp": str(cp.carFingerprint),
            "radar_fw": ver,
          }))


def _unwrap_swaglog_event(record_text: str) -> dict | None:
  try:
    outer = json.loads(record_text)
  except json.JSONDecodeError:
    return None
  if not isinstance(outer, dict):
    return None
  if outer.get("event") in SURVEY_EVENTS:
    return outer
  msg = outer.get("msg")
  if isinstance(msg, dict) and msg.get("event") in SURVEY_EVENTS:
    return msg
  msg_s = outer.get("msg$s")
  if isinstance(msg_s, str):
    try:
      inner = json.loads(msg_s)
      if isinstance(inner, dict) and inner.get("event") in SURVEY_EVENTS:
        return inner
    except json.JSONDecodeError:
      return None
  return None


def extract_survey_from_targets(
  targets: Iterable[str],
  *,
  export_dir: Path | None = None,
) -> dict:
  """Read survey events from rlogs/directories/route IDs, verify SHA-256, and reconstruct Array B."""
  local_files, remote_ids = _expand_local_paths(targets)
  streams: list[Iterator[tuple[str, str]]] = [_iter_log_messages_from_file(p) for p in local_files]
  streams.extend(_iter_log_messages_from_route(r) for r in remote_ids)

  meta: dict | None = None
  done_event: dict | None = None
  rlog_car_fp = ""
  rlog_radar_fw = ""
  pages: dict[int, bytes] = {}
  page_sha256: dict[int, str] = {}

  for stream in streams:
    for kind, text in stream:
      if kind == "carParams":
        info = json.loads(text)
        rlog_car_fp = rlog_car_fp or str(info.get("car_fp") or "")
        rlog_radar_fw = rlog_radar_fw or str(info.get("radar_fw") or "")
        continue
      ev = _unwrap_swaglog_event(text)
      if ev is None:
        continue
      ev_name = ev.get("event")
      if ev_name == "xcp_fw_survey_meta":
        meta = ev
      elif ev_name == "xcp_fw_survey_done":
        done_event = ev
      elif ev_name == "xcp_fw_survey_page":
        addr = int(str(ev["page_addr"]), 16)
        raw = zlib.decompress(base64.b64decode(str(ev["zlib_b64"])))
        if len(raw) != PAGE_SIZE:
          raise ValueError(f"Page {hex(addr)} decompressed to {len(raw)} B (expected {PAGE_SIZE})")
        got_sha = hashlib.sha256(raw).hexdigest()
        want_sha = str(ev["sha256"])
        if got_sha != want_sha:
          raise ValueError(f"SHA256 mismatch on page {hex(addr)}: got={got_sha} want={want_sha}")
        if addr in pages and pages[addr] != raw:
          raise ValueError(f"Conflicting bytes for duplicate page {hex(addr)}")
        pages[addr] = raw
        page_sha256[addr] = got_sha

  reconstructed = reconstruct_array_b_layout(pages) if pages else None
  car_fp = str((meta or done_event or {}).get("car_fp") or rlog_car_fp)
  radar_fw = str((meta or done_event or {}).get("radar_fw") or rlog_radar_fw)

  layout_snippet = None
  if reconstructed and reconstructed.get("status") in ("ok", "low_confidence") and radar_fw:
    layout_snippet = (
      f'  "{radar_fw}": _ArrayBLayout(\n'
      + f'    {reconstructed["array_b_base"].upper().replace("0X", "0x")}, '
      + f'{reconstructed["rec0"].upper().replace("0X", "0x")}, '
      + f'{reconstructed["kin_offset"]}, {reconstructed["lat_offset"]}, '
      + f'0x{WAYB_DEFAULT_T1_BASE:08X}, 0x{WAYB_DEFAULT_OUT18_BASE:08X}, 0x{WAYB_DEFAULT_P_BASE:08X},\n'
      + '  ),'
    )

  summary = {
    "car_fp": car_fp,
    "radar_fw": radar_fw,
    "banner_ascii": (meta or done_event or {}).get("banner_ascii", ""),
    "banner_hex": (meta or {}).get("banner_hex", ""),
    "banner_sha256": (meta or done_event or {}).get("banner_sha256", ""),
    "pages_count": len(pages),
    "pages_sha256": {hex(a): page_sha256[a] for a in sorted(pages)},
    "device_done_status": (done_event or {}).get("status"),
    "reconstructed": reconstructed,
    "layout_snippet": layout_snippet,
  }

  if export_dir is not None:
    export_dir.mkdir(parents=True, exist_ok=True)
    for addr in sorted(pages):
      (export_dir / f"flash_{addr:08x}.bin").write_bytes(pages[addr])
    (export_dir / "survey_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

  return summary


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("targets", nargs="+", help="Local rlog(.zst/.bz2), route directory, .jsonl, or route ID")
  ap.add_argument("--export-pages", type=Path, default=None, help="Directory to write raw 4 KB pages + summary JSON")
  ap.add_argument("--json", action="store_true", help="Print full JSON summary")
  args = ap.parse_args(argv)

  summary = extract_survey_from_targets(args.targets, export_dir=args.export_pages)
  if args.json:
    print(json.dumps(summary, indent=2))
  else:
    print(f"car_fp={summary['car_fp']!r} radar_fw={summary['radar_fw']!r} banner={summary['banner_ascii']!r}")
    print(f"pages_verified={summary['pages_count']} device_status={summary['device_done_status']!r}")
    print(f"reconstructed={json.dumps(summary['reconstructed'])}")
    if summary["layout_snippet"]:
      print("\nReady for _ARRAY_B_LAYOUT_BY_FW:\n" + summary["layout_snippet"])
  return 0


if __name__ == "__main__":
  sys.exit(main())

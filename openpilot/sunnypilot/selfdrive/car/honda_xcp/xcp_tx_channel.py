"""Local non-cereal channel that carries xcpd's XCP request frames to pandad.

msgq allows one publisher per endpoint and card already publishes `sendcan`, so xcpd cannot publish there.
xcpd instead sends each frame as one AF_UNIX datagram; pandad (selfdrive/pandad/xcp_tx_channel.h) receives it
and sends it to the panda at once, so XCP timing does not depend on card's loop. XcpTxReceiver is the Python
reference decoder used by tests; production never imports it. Stdlib only on purpose: no cereal/capnp import.
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
import stat
import struct
import time

# Must equal XCP_CTO / XCP_BUS in xcp_radar_logger.py (a test asserts it).
XCP_CTO = 0x1EC00079
XCP_BUS = 1

_MAGIC = b"XTX1"
_FMT = "<4sQIBB8s"
_SIZE = struct.calcsize(_FMT)
_STALE_NS = 1_000_000_000
_FUTURE_NS = 100_000_000


def default_xcp_tx_path() -> Path:
  if os.path.isdir("/dev/shm"):
    return Path("/dev/shm/honda_xcp_tx.sock")
  return Path("/tmp/honda_xcp_tx.sock")


class XcpTxSender:
  def __init__(self, path: Path | None = None):
    self._path = str(path if path is not None else default_xcp_tx_path())
    self._sock: socket.socket | None = None

  def _ensure(self) -> socket.socket:
    if self._sock is None:
      s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
      s.setblocking(False)
      self._sock = s
    return self._sock

  def send(self, addr: int, data: bytes, bus: int) -> bool:
    try:
      data = bytes(data)
      if len(data) > 8:
        return False
      pkt = struct.pack(_FMT, _MAGIC, time.monotonic_ns(), int(addr), int(bus), len(data), data.ljust(8, b"\0"))
      self._ensure().sendto(pkt, self._path)
      return True
    except Exception:
      return False

  def close(self) -> None:
    sock, self._sock = self._sock, None
    if sock is not None:
      try:
        sock.close()
      except OSError:
        pass


class XcpTxReceiver:
  def __init__(self, path: Path | None = None):
    self._path = str(path if path is not None else default_xcp_tx_path())
    self.dropped = 0
    try:
      if stat.S_ISSOCK(os.lstat(self._path).st_mode):
        os.unlink(self._path)
    except OSError:
      pass
    self._sock: socket.socket | None = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
      self._sock.bind(self._path)
      self._sock.setblocking(False)
    except BaseException:
      self._sock.close()
      self._sock = None
      raise

  def drain(self, now_ns: int | None = None, max_frames: int = 16) -> list[tuple[int, bytes, int]]:
    out: list[tuple[int, bytes, int]] = []
    sock = self._sock
    if sock is None:
      return out
    try:
      now = time.monotonic_ns() if now_ns is None else int(now_ns)
      while len(out) < max_frames:
        try:
          pkt = sock.recv(256)
        except (BlockingIOError, InterruptedError):
          break
        if len(pkt) != _SIZE:
          self.dropped += 1
          continue
        magic, mono_ns, addr, bus, dlen, data = struct.unpack(_FMT, pkt)
        if magic != _MAGIC or dlen > 8 or (addr, bus) != (XCP_CTO, XCP_BUS) or now - mono_ns > _STALE_NS or mono_ns - now > _FUTURE_NS:
          self.dropped += 1
          continue
        out.append((addr, data[:dlen], bus))
    except Exception:
      pass
    return out

  def close(self) -> None:
    sock, self._sock = self._sock, None
    if sock is not None:
      try:
        sock.close()
      except OSError:
        pass
    try:
      if stat.S_ISSOCK(os.lstat(self._path).st_mode):
        os.unlink(self._path)
    except OSError:
      pass

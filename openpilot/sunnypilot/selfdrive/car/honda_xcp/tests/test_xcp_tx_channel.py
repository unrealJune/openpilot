"""Tests for the local xcpd -> pandad XCP tx channel. Stdlib + pytest only (no cereal)."""
from __future__ import annotations

import shutil
import socket
import struct
import tempfile
import time
from pathlib import Path

import pytest

from openpilot.sunnypilot.selfdrive.car.honda_xcp import xcp_tx_channel as ch
from openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_tx_channel import XcpTxReceiver, XcpTxSender

CTO, BUS = ch.XCP_CTO, ch.XCP_BUS


@pytest.fixture
def sock_path():
  d = tempfile.mkdtemp(dir="/tmp", prefix="xtx")
  try:
    yield Path(d) / "t.sock"
  finally:
    shutil.rmtree(d, ignore_errors=True)


def _raw(sock_path, magic=b"XTX1", mono_ns=None, addr=CTO, bus=BUS, dlen=8, data=b"\x01" * 8):
  mono_ns = time.monotonic_ns() if mono_ns is None else mono_ns
  s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  s.sendto(struct.pack("<4sQIBB8s", magic, mono_ns, addr, bus, dlen, data), str(sock_path))
  s.close()


def test_constants_match_logger():
  logger = pytest.importorskip("openpilot.sunnypilot.selfdrive.car.honda_xcp.xcp_radar_logger")
  assert (ch.XCP_CTO, ch.XCP_BUS) == (logger.XCP_CTO, logger.XCP_BUS)


def test_default_path():
  assert ch.default_xcp_tx_path().name == "honda_xcp_tx.sock"


def test_roundtrip_in_order_and_short_data(sock_path):
  rx = XcpTxReceiver(sock_path)
  tx = XcpTxSender(sock_path)
  assert tx.send(CTO, b"\xff\x00", BUS)
  assert tx.send(CTO, bytes(range(8)), BUS)
  assert rx.drain() == [(CTO, b"\xff\x00", BUS), (CTO, bytes(range(8)), BUS)]
  assert rx.drain() == []
  assert rx.dropped == 0
  tx.close()
  rx.close()
  assert not sock_path.exists()


def test_oversize_data_returns_false(sock_path):
  rx = XcpTxReceiver(sock_path)
  tx = XcpTxSender(sock_path)
  assert tx.send(CTO, bytes(9), BUS) is False
  assert rx.drain() == []
  rx.close()


def test_allowlist_drop(sock_path):
  rx = XcpTxReceiver(sock_path)
  _raw(sock_path, addr=0x123)
  _raw(sock_path, bus=0)
  _raw(sock_path, data=b"\xaa" * 8)
  assert rx.drain() == [(CTO, b"\xaa" * 8, BUS)]
  assert rx.dropped == 2
  rx.close()


def test_stale_and_future_drop(sock_path):
  rx = XcpTxReceiver(sock_path)
  now = 10_000_000_000
  _raw(sock_path, mono_ns=now - 1_000_000_001)
  _raw(sock_path, mono_ns=now + 100_000_001)
  _raw(sock_path, mono_ns=now - 1_000_000_000, dlen=1)
  _raw(sock_path, mono_ns=now + 100_000_000, dlen=2)
  assert rx.drain(now_ns=now) == [(CTO, b"\x01", BUS), (CTO, b"\x01\x01", BUS)]
  assert rx.dropped == 2
  rx.close()


def test_bad_magic_size_dlen_drop(sock_path):
  rx = XcpTxReceiver(sock_path)
  _raw(sock_path, magic=b"NOPE")
  _raw(sock_path, dlen=9)
  s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  s.sendto(b"short", str(sock_path))
  s.sendto(b"\0" * 40, str(sock_path))
  s.close()
  _raw(sock_path)
  assert rx.drain() == [(CTO, b"\x01" * 8, BUS)]
  assert rx.dropped == 4
  rx.close()


def test_max_frames_cap(sock_path):
  rx = XcpTxReceiver(sock_path)
  tx = XcpTxSender(sock_path)
  for i in range(5):
    assert tx.send(CTO, bytes([i]), BUS)
  assert [d[0] for _, d, _ in rx.drain(max_frames=2)] == [0, 1]
  assert [d[0] for _, d, _ in rx.drain(max_frames=2)] == [2, 3]
  assert [d[0] for _, d, _ in rx.drain()] == [4]
  rx.close()


def test_sender_false_without_receiver(sock_path):
  tx = XcpTxSender(sock_path)
  assert tx.send(CTO, b"\x01", BUS) is False  # ENOENT
  rx = XcpTxReceiver(sock_path)
  rx.close()
  assert tx.send(CTO, b"\x01", BUS) is False  # socket file gone
  tx.close()
  assert tx.send(CTO, b"\x01", BUS) is False  # nothing listening, still no raise


def test_receiver_never_raises_after_close(sock_path):
  rx = XcpTxReceiver(sock_path)
  rx.close()
  assert rx.drain() == []
  rx.close()


def test_receiver_replaces_stale_socket_file(sock_path):
  rx1 = XcpTxReceiver(sock_path)
  assert rx1._sock is not None
  rx1._sock.close()  # leave a stale socket file behind, as after a crash
  assert sock_path.exists()
  rx2 = XcpTxReceiver(sock_path)
  assert XcpTxSender(sock_path).send(CTO, b"\x07", BUS)
  assert rx2.drain() == [(CTO, b"\x07", BUS)]
  rx2.close()


# Shared with openpilot/selfdrive/pandad/tests/test_xcp_tx_parse.cc, which decodes the same bytes in C++.
GOLDEN_HEX = "5854583108070605040302017900c01e0103aabbcc0000000000"


def test_wire_format_matches_pandad_golden_vector(monkeypatch, sock_path):
  monkeypatch.setattr(ch.time, "monotonic_ns", lambda: 0x0102030405060708)
  rx = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
  rx.bind(str(sock_path))
  try:
    assert XcpTxSender(sock_path).send(CTO, b"\xaa\xbb\xcc", BUS) is True
    assert rx.recv(64).hex() == GOLDEN_HEX
  finally:
    rx.close()

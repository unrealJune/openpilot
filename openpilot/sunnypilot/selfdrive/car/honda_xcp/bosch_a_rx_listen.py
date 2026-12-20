#!/usr/bin/env python3
"""Parked-only test: let a silenced Honda Bosch-A radar hear the car again (36802-TGV-A060 only).

Why. openpilot longitudinal silences the radar with UDS CommunicationControl 28 83 03, and this firmware accepts
no other control type (the byte at flash 0x163408 is 03; anything else answers NRC 0x12). That request stops the
radar's transmit groups AND its receive group, so for the rest of the drive the radar keeps the car state it last
heard: an engine that was not running yet stays "not running" (no targets at all), and the speed stays at the
value it had (normally 0), so cars travelling at our speed are classed stationary.

What this does. The receive side is one bit: group 7 in the Com group mask, a big-endian u32 at RAM 0x4001E81C
(cleared at flash 0x14de28, tested by the receive path at 0x14e4c8 and by every signal read at 0x160020). The
radar's XCP DOWNLOAD handler (flash 0xa0eda) writes RAM once resource 0x01 is unlocked, with the same key as the
read unlock. So: silence the radar exactly as openpilot does, then set that one bit back with one single-byte
write. Transmit stays off. Nothing is written to flash or NVM; an ignition cycle, or leaving the diagnostic
session (which this tool does on exit), undoes it.

All of the above is from static analysis of the flash dump. This tool is how it gets checked on the car.

Run on the comma device over SSH, car parked, openpilot stopped:
  tmux kill-server && sleep 2
  cd /data/openpilot/openpilot/sunnypilot/selfdrive/car/honda_xcp
  export PYTHONPATH=/data/pythonpath:/data/openpilot    # an SSH command without a login shell has neither this
  PY=/usr/local/venv/bin/python3                        # nor the venv that carries the panda library
  $PY bosch_a_rx_listen.py --status             # read-only: group mask, target count, radar frames
  $PY bosch_a_rx_listen.py --test --parked      # silence, hold, turn receive back on, watch

While the radar is silenced nothing replaces its ACC messages, so the dash will show ACC / collision-mitigation
warnings. They are expected and should clear after the tool exits and the ignition is cycled.
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from contextlib import suppress

try:
  from openpilot.sunnypilot.selfdrive.car.honda_xcp import enable_bosch_a_xcp as tool
except ImportError:  # run as a script from this directory on the device
  import enable_bosch_a_xcp as tool

RADAR_FW = "36802-TGV-A060"

GROUP_MASK_ADDR = 0x4001E81C  # big-endian u32, bit n = Com I-PDU group n running
GROUP_MASK_LOW_BYTE_ADDR = GROUP_MASK_ADDR + 3  # groups 0..7; the only address this tool ever writes
RX_GROUP_BIT = 0x80  # group 7, the receive group that 28 03 stops
TX_GROUP_BITS = 0x7D  # groups 0 and 2..6, the transmit groups that 28 03 stops
DEADLINE_MASK_ADDR = 0x4001E21C  # receive deadline monitoring per group; read for information, never written

ARRAY_B_REC0 = 0x400381BC
ARRAY_B_STRIDE = 136
ARRAY_B_KIN_OFFSET = 16
ARRAY_B_SLOTS = 40

RAM_LO = 0x40000000
RAM_HI = 0x40080000

# crc32 of the code and tables this test relies on, so a different build of the same part number is refused.
FLASH_CHECKS = (
  (0x0014DE28, 48, 0xFC5A3475, "receive group stop"),
  (0x000A0EDA, 48, 0x54B77262, "XCP DOWNLOAD handler"),
  (0x000A15A0, 28, 0xF1072DBD, "XCP SET_MTA handler"),
  (0x00153B50, 40, 0xE6C3477D, "CommunicationControl action"),
  (0x00163350, 18, 0x90E3A012, "group direction table"),
)

ENGINE_RUNNING_RPM = 400
POWERTRAIN_DATA_ID = 0x17C  # ENGINE_RPM is big-endian uint16 at bytes 2..3
RADAR_TX_IDS = frozenset({0x1DF, 0x1EF, 0x30C, 0x33D, 0x39F})  # frames the radar itself sends on its bus
TESTER_PRESENT_INTERVAL_S = 1.0  # the diagnostic session lapses after 5 s without one

ALLOWED_CMDS = frozenset({0xFF, 0xFE, 0xFD, 0xF8, 0xF7, 0xF4, 0xF6, 0xF0})


def validate_cto(pkt: bytes) -> bytes:
  """The whole write surface of this tool: SET_MTA to one address, DOWNLOAD of one byte."""
  raw = bytes(pkt)
  if len(raw) != 8:
    raise ValueError(f"XCP CTO must be 8 bytes, got {len(raw)}")
  cmd = raw[0]
  if cmd not in ALLOWED_CMDS:
    raise ValueError(f"Disallowed XCP opcode in tool: 0x{cmd:02x}")
  if cmd == 0xF4:
    size, addr = raw[1], int.from_bytes(raw[4:8], "big")
    if not (1 <= size <= 7) or raw[2] != 0 or raw[3] != 0:
      raise ValueError("Malformed SHORT_UPLOAD")
    in_flash = tool.FLASH_APP_LO <= addr and addr + size <= tool.FLASH_APP_HI
    in_ram = RAM_LO <= addr and addr + size <= RAM_HI
    if not (in_flash or in_ram):
      raise ValueError(f"SHORT_UPLOAD outside flash and RAM: 0x{addr:08x}+{size}")
  elif cmd == 0xF6:
    if raw[1:4] != bytes(3) or int.from_bytes(raw[4:8], "big") != GROUP_MASK_LOW_BYTE_ADDR:
      raise ValueError("SET_MTA is only allowed to the group mask low byte")
  elif cmd == 0xF0:
    if raw[1] != 1 or raw[3:8] != bytes(5):
      raise ValueError("DOWNLOAD is only allowed for one byte")
  return raw


class RadarXcp(tool.XcpClient):
  def __init__(self, panda, *, bus: int = tool.DEFAULT_BUS) -> None:
    super().__init__(panda, bus=bus)
    self.on_idle = None  # called before every request; keeps the diagnostic session alive

  def txrx(self, cto: bytes, *, timeout: float = 0.4) -> bytes | None:
    pkt = validate_cto(cto)
    if self.on_idle is not None:
      self.on_idle()
    self._heartbeat()
    self.p.can_recv()
    self.p.can_send(self.tx_id, pkt, self.bus)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
      for msg in self.p.can_recv():
        addr, data, rx_bus = tool._unpack_can_frame(msg)
        if rx_bus == self.bus and addr == self.rx_id and data:
          return data
      time.sleep(0.002)
    return None

  def read(self, addr: int, size: int) -> bytes:
    last = None
    for _ in range(3):
      last = self.txrx(bytes([0xF4, size, 0, 0]) + addr.to_bytes(4, "big"), timeout=0.25)
      if last is not None and last[0] == 0xFF and len(last) >= 1 + size:
        return last[1 : 1 + size]
    raise RuntimeError(f"XCP read failed @ 0x{addr:08x}+{size}: {last.hex() if last else 'timeout'}")

  def read_block(self, addr: int, length: int) -> bytes:
    out = bytearray()
    while len(out) < length:
      out.extend(self.read(addr + len(out), min(7, length - len(out))))
    return bytes(out)

  def unlock_resource(self, resource: int) -> bool:
    """True if a key was needed. One key algorithm serves every resource on this firmware (flash 0xa1d12)."""
    seed = self.txrx(bytes([0xF8, 0x00, resource]) + bytes(5))
    if seed is None or seed[0] != 0xFF or len(seed) < 2:
      raise RuntimeError(f"XCP GET_SEED(0x{resource:02x}) failed: {seed.hex() if seed else 'timeout'}")
    if seed[1] == 0:
      return False  # already unlocked
    if seed[1] != 4 or len(seed) < 6:
      raise RuntimeError(f"XCP GET_SEED(0x{resource:02x}) unexpected reply: {seed.hex()}")
    resp = self.txrx(b"\xf7\x04" + tool.key_for_seed(seed[2:6]) + bytes(2))
    if resp is None or resp[0] != 0xFF:
      raise RuntimeError(f"XCP UNLOCK(0x{resource:02x}) failed: {resp.hex() if resp else 'timeout'}")
    return True

  def write_group_low_byte(self, old: int, new: int) -> None:
    """Set or clear the receive group bit and nothing else, then read it back."""
    if new not in (old | RX_GROUP_BIT, old & ~RX_GROUP_BIT) or new == old:
      raise ValueError(f"Refusing to write 0x{new:02x} over 0x{old:02x}: only the receive group bit may change")
    now = self.read(GROUP_MASK_LOW_BYTE_ADDR, 1)[0]
    if now != old:
      raise RuntimeError(f"Group mask changed under us (0x{old:02x} -> 0x{now:02x}); not writing")
    resp = self.txrx(b"\xf6\x00\x00\x00" + GROUP_MASK_LOW_BYTE_ADDR.to_bytes(4, "big"))
    if resp is None or resp[0] != 0xFF:
      raise RuntimeError(f"XCP SET_MTA failed: {resp.hex() if resp else 'timeout'}")
    resp = self.txrx(bytes([0xF0, 1, new]) + bytes(5))
    if resp is None or resp[0] != 0xFF:
      raise RuntimeError(f"XCP DOWNLOAD failed: {resp.hex() if resp else 'timeout'}")
    back = self.read(GROUP_MASK_LOW_BYTE_ADDR, 1)[0]
    if back != new:
      raise RuntimeError(f"Read back 0x{back:02x} after writing 0x{new:02x}")


def verify_flash(xcp: RadarXcp) -> None:
  for addr, length, crc, what in FLASH_CHECKS:
    got = zlib.crc32(xcp.read_block(addr, length))
    if got != crc:
      raise RuntimeError(f"Flash at 0x{addr:06x} ({what}) is not the analysed build: crc 0x{got:08x}")


def read_group_mask(xcp: RadarXcp) -> int:
  return int.from_bytes(xcp.read(GROUP_MASK_ADDR, 4), "big")


def count_targets(xcp: RadarXcp) -> int:
  """Array B slots whose kinematics are not all zero."""
  n = 0
  for slot in range(ARRAY_B_SLOTS):
    n += any(xcp.read(ARRAY_B_REC0 + ARRAY_B_STRIDE * slot + ARRAY_B_KIN_OFFSET, 6))
  return n


def listen(panda, bus: int, seconds: float, on_idle=None) -> tuple[int, int | None]:
  """Radar frames seen, and the last engine speed on the bus (None if POWERTRAIN_DATA was not seen)."""
  n = 0
  rpm = None
  deadline = time.monotonic() + seconds
  last_hb = 0.0
  panda.can_recv()
  while time.monotonic() < deadline:
    if on_idle is not None:
      on_idle()
    if time.monotonic() - last_hb >= tool.HEARTBEAT_INTERVAL_S and hasattr(panda, "send_heartbeat"):
      panda.send_heartbeat(False)
      last_hb = time.monotonic()
    for msg in panda.can_recv():
      addr, data, rx_bus = tool._unpack_can_frame(msg)
      n += rx_bus == bus and addr in RADAR_TX_IDS
      if rx_bus == bus and addr == POWERTRAIN_DATA_ID and len(data) >= 4:
        rpm = int.from_bytes(data[2:4], "big")
    time.sleep(0.005)
  return n, rpm


def snapshot(xcp: RadarXcp, panda, bus: int, on_idle=None, listen_s: float = 1.0) -> dict:
  mask = read_group_mask(xcp)
  targets = count_targets(xcp)
  frames, rpm = listen(panda, bus, listen_s, on_idle)
  return {
    "group_mask": mask,
    "receive_on": bool(mask & RX_GROUP_BIT),
    "transmit_groups_on": mask & TX_GROUP_BITS,
    "deadline_mask": int.from_bytes(xcp.read(DEADLINE_MASK_ADDR, 4), "big"),
    "targets": targets,
    "radar_frames_per_s": round(frames / listen_s),
    "engine_rpm": rpm,
  }


def show(label: str, snap: dict) -> None:
  print(f"{label}: group mask 0x{snap['group_mask']:08x} (receive {'ON' if snap['receive_on'] else 'off'}, "
        + f"transmit groups 0x{snap['transmit_groups_on']:02x}), deadline mask 0x{snap['deadline_mask']:08x}, "
        + f"targets {snap['targets']}/{ARRAY_B_SLOTS}, radar frames {snap['radar_frames_per_s']}/s, engine {snap['engine_rpm']} rpm", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  mode = ap.add_mutually_exclusive_group(required=True)
  mode.add_argument("--status", action="store_true", help="Read-only: print the group mask, target count and radar frame rate")
  mode.add_argument("--test", action="store_true", help="Silence the radar, then turn its receive group back on and watch")
  ap.add_argument("--parked", action="store_true", help="Required with --test: confirms the car is parked")
  ap.add_argument("--hold", type=float, default=20.0, help="Seconds to stay silenced before the write (start the engine here)")
  ap.add_argument("--wait-engine", type=float, default=0.0, metavar="SECONDS",
                  help="Engine-off repro: silence with the engine off, wait up to this long for it to start, then --hold, then write")
  ap.add_argument("--watch", type=float, default=30.0, help="Seconds to watch after the write")
  ap.add_argument("--bus", type=int, default=tool.DEFAULT_BUS)
  return ap.parse_args(argv)


def run(argv: list[str] | None = None, *, panda=None, skip_proc_check: bool = False, period_s: float = 2.0,
        listen_s: float = 1.0, settle_s: float = 0.5, passive_listen_s: float = 0.35) -> dict:
  args = parse_args(argv)
  if args.test and not args.parked:
    raise RuntimeError("--test requires --parked")
  if not skip_proc_check:
    tool.check_pandad_stopped()

  silent_mode, alloutput_mode = tool._safety_modes()
  owns_panda = panda is None
  if owns_panda:
    panda = tool._open_panda()
  xcp = RadarXcp(panda, bus=args.bus)
  uds = tool.IsoTpUds(panda, bus=args.bus)
  result: dict = {"mode": "test" if args.test else "status", "wrote": False}
  session_changed = False
  last_tp = [0.0]

  def tester_present() -> None:
    if session_changed and time.monotonic() - last_tp[0] >= TESTER_PRESENT_INTERVAL_S:
      uds._send_frame(b"\x02\x3e\x80")
      last_tp[0] = time.monotonic()

  try:
    panda.set_safety_mode(silent_mode)
    result["standstill_check"] = tool.check_ignition_and_passive_standstill(panda, bus=args.bus, listen_s=passive_listen_s)
    panda.set_safety_mode(alloutput_mode)

    ident = uds.expect(b"\x22\xf1\x81", 0x62)
    radar_fw = ident[3:].rstrip(b"\x00").decode("ascii", errors="replace").strip()
    result["radar_fw"] = radar_fw
    print(f"Radar FW: {radar_fw}")
    if radar_fw != RADAR_FW:
      raise RuntimeError(f"This test only knows {RADAR_FW}; the addresses are specific to that firmware")

    resp = xcp.connect()
    if resp is None or resp[0] != 0xFF:
      raise RuntimeError("XCP CONNECT unavailable; enable XCP first (enable_bosch_a_xcp.py --enable --parked)")
    xcp.unlock_resource(0x04)
    verify_flash(xcp)
    print("Flash matches the analysed build")

    result["before"] = snapshot(xcp, panda, args.bus, None, listen_s)
    show("Before", result["before"])
    if args.status:
      return result
    if args.wait_engine and (result["before"]["engine_rpm"] or 0) > ENGINE_RUNNING_RPM:
      raise RuntimeError("--wait-engine needs the engine off at the start; it is already running")

    uds.expect(b"\x10\x03", 0x50)
    session_changed = True
    xcp.on_idle = tester_present
    uds.expect(b"\x28\x03\x03", 0x68)
    print("Radar silenced (10 03, 28 03 03)")
    time.sleep(settle_s)

    result["silenced"] = []
    waiting_for_engine = args.wait_engine > 0
    deadline = time.monotonic() + (args.wait_engine if waiting_for_engine else args.hold)
    if waiting_for_engine:
      print(f"START THE ENGINE NOW (waiting up to {args.wait_engine:.0f} s)", flush=True)
    while True:
      snap = snapshot(xcp, panda, args.bus, tester_present, listen_s)
      result["silenced"].append(snap)
      show("Silenced", snap)
      if waiting_for_engine and (snap["engine_rpm"] or 0) > ENGINE_RUNNING_RPM:
        waiting_for_engine = False
        deadline = time.monotonic() + args.hold
        print(f"Engine running; holding {args.hold:.0f} s more while still silenced", flush=True)
      if time.monotonic() >= deadline:
        if waiting_for_engine:
          raise RuntimeError("The engine did not start in time; not writing")
        break
      time.sleep(max(0.0, period_s - listen_s))

    if snap["receive_on"] or snap["transmit_groups_on"]:
      raise RuntimeError("Group mask is not what a silenced radar should show; not writing")

    xcp.unlock_resource(0x01)
    old = snap["group_mask"] & 0xFF
    xcp.write_group_low_byte(old, old | RX_GROUP_BIT)
    result["wrote"] = True
    print(f"Receive group turned back on: low byte 0x{old:02x} -> 0x{old | RX_GROUP_BIT:02x}")

    result["listening"] = []
    deadline = time.monotonic() + args.watch
    while True:
      snap = snapshot(xcp, panda, args.bus, tester_present, listen_s)
      result["listening"].append(snap)
      show("Listening", snap)
      if time.monotonic() >= deadline:
        break
      time.sleep(max(0.0, period_s - listen_s))

    last = result["listening"][-1]
    result["receive_stayed_on"] = all(s["receive_on"] for s in result["listening"])
    result["radar_stayed_quiet"] = all(s["radar_frames_per_s"] == 0 and not s["transmit_groups_on"] for s in result["listening"])
    print(f"Result: receive stayed on: {result['receive_stayed_on']}; radar stayed quiet: {result['radar_stayed_quiet']}; "
          + f"targets {result['silenced'][-1]['targets']} -> {last['targets']}")
    return result
  finally:
    with suppress(RuntimeError, TimeoutError, OSError, ValueError):
      xcp.disconnect()
    if session_changed:
      # Back to the default session: the radar restarts its own receive and transmit groups (flash 0xb6b38).
      with suppress(RuntimeError, TimeoutError, OSError):
        uds.request(b"\x10\x01", timeout=0.6)
    with suppress(RuntimeError, OSError):
      panda.set_safety_mode(silent_mode)
    if owns_panda and hasattr(panda, "close"):
      with suppress(RuntimeError, OSError):
        panda.close()


def main(argv: list[str] | None = None) -> int:
  try:
    run(argv)
  except (RuntimeError, TimeoutError, ValueError) as e:
    print(f"ERROR: {e}", file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main())

#pragma once

// Decoder for the datagrams xcpd sends to pandad (openpilot/sunnypilot/selfdrive/car/honda/xcp/xcp_tx_channel.py).
// msgq allows one publisher per endpoint and card owns `sendcan`, so XCP request frames travel over a
// local AF_UNIX datagram socket instead of a cereal service. pandad sends each accepted frame to the
// panda as soon as it arrives, so the XCP round trip is not tied to card's 100 Hz loop.
//
// Wire format, little-endian, 26 bytes ('<4sQIBB8s'): magic "XTX1", mono_ns (CLOCK_MONOTONIC, the
// clock Python's time.monotonic_ns() reads), addr u32, bus u8, len u8, data[8] zero-padded.
// No cereal/capnp includes: the decoder is unit-tested standalone.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <sys/stat.h>

constexpr uint32_t XCP_TX_CTO = 0x1EC00079;  // must equal XCP_CTO in xcp_radar_logger.py
constexpr uint8_t XCP_TX_BUS = 1;            // must equal XCP_BUS in xcp_radar_logger.py
constexpr size_t XCP_TX_SIZE = 26;
constexpr uint64_t XCP_TX_STALE_NS = 1000000000ULL;  // same 1 s cutoff the sendcan path uses
constexpr uint64_t XCP_TX_FUTURE_NS = 100000000ULL;

struct XcpTxFrame {
  uint32_t addr;
  uint8_t bus;
  uint8_t len;
  uint8_t data[8];
};

inline bool parse_xcp_tx(const uint8_t *buf, size_t n, uint64_t now_mono_ns, XcpTxFrame *out) {
  if (buf == nullptr || out == nullptr || n != XCP_TX_SIZE) return false;
  if (std::memcmp(buf, "XTX1", 4) != 0) return false;
  uint64_t mono_ns = 0;
  uint32_t addr = 0;
  for (int i = 7; i >= 0; i--) mono_ns = (mono_ns << 8) | buf[4 + i];
  for (int i = 3; i >= 0; i--) addr = (addr << 8) | buf[12 + i];
  const uint8_t bus = buf[16];
  const uint8_t len = buf[17];
  if (len > 8) return false;
  if (addr != XCP_TX_CTO || bus != XCP_TX_BUS) return false;
  if (now_mono_ns > mono_ns && now_mono_ns - mono_ns > XCP_TX_STALE_NS) return false;
  if (mono_ns > now_mono_ns && mono_ns - now_mono_ns > XCP_TX_FUTURE_NS) return false;
  out->addr = addr;
  out->bus = bus;
  out->len = len;
  std::memcpy(out->data, buf + 18, 8);
  return true;
}

inline const char *xcp_tx_default_path() {
  struct stat st;
  if (stat("/dev/shm", &st) == 0 && S_ISDIR(st.st_mode)) return "/dev/shm/honda_xcp_tx.sock";
  return "/tmp/honda_xcp_tx.sock";
}

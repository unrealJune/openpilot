// Standalone test for the xcpd -> pandad datagram decoder. No cereal/capnp: builds with plain clang++/g++.
// The golden vector is shared with openpilot/starpilot/car/honda/tests/test_xcp_tx_channel.py.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "selfdrive/pandad/xcp_tx_channel.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

// struct.pack("<4sQIBB8s", b"XTX1", 0x0102030405060708, 0x1EC00079, 1, 3, b"\xaa\xbb\xcc")
static const char *GOLDEN_HEX = "5854583108070605040302017900c01e0103aabbcc0000000000";

static std::vector<uint8_t> golden() {
  std::vector<uint8_t> v;
  for (size_t i = 0; i < std::strlen(GOLDEN_HEX); i += 2) v.push_back(static_cast<uint8_t>(std::strtoul(std::string(GOLDEN_HEX + i, 2).c_str(), nullptr, 16)));
  return v;
}

int main() {
  const uint64_t T = 0x0102030405060708ULL;
  std::vector<uint8_t> g = golden();
  CHECK(g.size() == XCP_TX_SIZE);
  XcpTxFrame f;

  CHECK(parse_xcp_tx(g.data(), g.size(), T, &f));
  CHECK(f.addr == 0x1EC00079 && f.bus == 1 && f.len == 3);
  CHECK(f.data[0] == 0xaa && f.data[1] == 0xbb && f.data[2] == 0xcc);

  // freshness window: 1 s stale, 100 ms future
  CHECK(parse_xcp_tx(g.data(), g.size(), T + XCP_TX_STALE_NS, &f));
  CHECK(!parse_xcp_tx(g.data(), g.size(), T + XCP_TX_STALE_NS + 1, &f));
  CHECK(parse_xcp_tx(g.data(), g.size(), T - XCP_TX_FUTURE_NS, &f));
  CHECK(!parse_xcp_tx(g.data(), g.size(), T - XCP_TX_FUTURE_NS - 1, &f));

  // size
  CHECK(!parse_xcp_tx(g.data(), g.size() - 1, T, &f));
  std::vector<uint8_t> big = g; big.push_back(0);
  CHECK(!parse_xcp_tx(big.data(), big.size(), T, &f));
  CHECK(!parse_xcp_tx(nullptr, 26, T, &f));

  std::vector<uint8_t> b;
  b = g; b[0] = 'Y'; CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));       // magic
  b = g; b[17] = 9;  CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));       // len > 8
  b = g; b[17] = 8;  CHECK(parse_xcp_tx(b.data(), b.size(), T, &f) && f.len == 8);
  b = g; b[17] = 0;  CHECK(parse_xcp_tx(b.data(), b.size(), T, &f) && f.len == 0);
  b = g; b[16] = 0;  CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));       // bus 0
  b = g; b[16] = 2;  CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));       // bus 2
  b = g; b[12] = 0x7a; CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));     // 0x1EC0007A
  b = g; b[13] = 0x01; CHECK(!parse_xcp_tx(b.data(), b.size(), T, &f));     // 0x1EC00179 (DTO)

  CHECK(std::strstr(xcp_tx_default_path(), "honda_xcp_tx.sock") != nullptr);
  std::printf("test_xcp_tx_parse: all checks passed\n");
  return 0;
}

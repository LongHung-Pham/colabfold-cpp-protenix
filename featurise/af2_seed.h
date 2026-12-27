// One decimal --seed per fold or server job. The AF2 exporter and ports folding
// prepared inputs must agree on the seed even when the MSA is already fixed.
#pragma once
#include <charconv>
#include <cstdint>
#include <cstring>

namespace lf {
inline bool parseAf2DropoutSeed(const char* text, long long& seed) {
  if (seed >= 0) return false;
  uint32_t value;
  const char* end = text + std::strlen(text);
  auto result = std::from_chars(text, end, value);
  if (result.ec != std::errc{} || result.ptr != end) return false;
  seed = value;
  return true;
}
}  // namespace lf

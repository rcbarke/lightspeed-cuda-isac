// SRS as a sensing source, staged (workshop step I-07, selector channel_sources). Host-free core.
// See srs_core.h. ASCII only.

#include "srs_core.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace isac_srs {

namespace {

struct row {
  unsigned m_srs;
  unsigned count;
};

// TS 38.211 Table 6.4.1.4.3-1 as the pin holds it in lib/ran/srs/srs_bandwidth_configuration.cpp.
const row TABLE[4][64] = {
    // B_SRS 0
    {{4, 1}, {8, 1}, {12, 1}, {16, 1}, {16, 1}, {20, 1}, {24, 1}, {24, 1}, {28, 1}, {32, 1}, {36, 1}, {40, 1},
     {48, 1}, {48, 1}, {52, 1}, {56, 1}, {60, 1}, {64, 1}, {72, 1}, {72, 1}, {76, 1}, {80, 1}, {88, 1},
     {96, 1}, {96, 1}, {104, 1}, {112, 1}, {120, 1}, {120, 1}, {120, 1}, {128, 1}, {128, 1}, {128, 1},
     {132, 1}, {136, 1}, {144, 1}, {144, 1}, {144, 1}, {144, 1}, {152, 1}, {160, 1}, {160, 1}, {160, 1},
     {168, 1}, {176, 1}, {184, 1}, {192, 1}, {192, 1}, {192, 1}, {192, 1}, {208, 1}, {216, 1}, {224, 1},
     {240, 1}, {240, 1}, {240, 1}, {240, 1}, {256, 1}, {256, 1}, {256, 1}, {264, 1}, {272, 1}, {272, 1},
     {272, 1}},
    // B_SRS 1
    {{4, 1}, {4, 2}, {4, 3}, {4, 4}, {8, 2}, {4, 5}, {4, 6}, {12, 2}, {4, 7}, {16, 2}, {12, 3}, {20, 2},
     {16, 3}, {24, 2}, {4, 13}, {28, 2}, {20, 3}, {32, 2}, {24, 3}, {36, 2}, {4, 19}, {40, 2}, {44, 2},
     {32, 3}, {48, 2}, {52, 2}, {56, 2}, {60, 2}, {40, 3}, {24, 5}, {64, 2}, {64, 2}, {16, 8}, {44, 3},
     {68, 2}, {72, 2}, {48, 3}, {48, 3}, {16, 9}, {76, 2}, {80, 2}, {80, 2}, {32, 5}, {84, 2}, {88, 2},
     {92, 2}, {96, 2}, {96, 2}, {64, 3}, {24, 8}, {104, 2}, {108, 2}, {112, 2}, {120, 2}, {80, 3}, {48, 5},
     {24, 10}, {128, 2}, {128, 2}, {16, 16}, {132, 2}, {136, 2}, {68, 4}, {16, 17}},
    // B_SRS 2
    {{4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 2}, {4, 1}, {4, 1}, {4, 3}, {4, 1}, {8, 2}, {4, 3}, {4, 5}, {8, 2},
     {12, 2}, {4, 1}, {4, 7}, {4, 5}, {16, 2}, {12, 2}, {12, 3}, {4, 1}, {20, 2}, {4, 11}, {16, 2}, {24, 2},
     {4, 13}, {28, 2}, {20, 3}, {8, 5}, {12, 2}, {32, 2}, {16, 4}, {8, 2}, {4, 11}, {4, 17}, {36, 2}, {24, 2},
     {16, 3}, {8, 2}, {4, 19}, {40, 2}, {20, 4}, {16, 2}, {28, 3}, {44, 2}, {4, 23}, {48, 2}, {24, 4}, {16, 4},
     {8, 3}, {52, 2}, {36, 3}, {56, 2}, {60, 2}, {20, 4}, {16, 3}, {12, 2}, {64, 2}, {32, 4}, {8, 2}, {44, 3},
     {68, 2}, {4, 17}, {8, 2}},
    // B_SRS 3
    {{4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 1}, {4, 2}, {4, 1}, {4, 1}, {4, 2},
     {4, 3}, {4, 1}, {4, 1}, {4, 1}, {4, 4}, {4, 3}, {4, 3}, {4, 1}, {4, 5}, {4, 1}, {4, 4}, {4, 6}, {4, 1},
     {4, 7}, {4, 5}, {4, 2}, {4, 3}, {4, 8}, {4, 4}, {4, 2}, {4, 1}, {4, 1}, {4, 9}, {12, 2}, {4, 4}, {4, 2},
     {4, 1}, {4, 10}, {4, 5}, {4, 4}, {4, 7}, {4, 11}, {4, 1}, {4, 12}, {4, 6}, {4, 4}, {4, 2}, {4, 13},
     {4, 9}, {4, 14}, {4, 15}, {4, 5}, {8, 2}, {4, 3}, {4, 16}, {4, 8}, {4, 2}, {4, 11}, {4, 17}, {4, 1},
     {4, 2}}};

bool is_prime(unsigned number)
{
  if (number < 2) {
    return false;
  }
  for (unsigned divisor = 2; divisor * divisor <= number; ++divisor) {
    if (number % divisor == 0) {
      return false;
    }
  }
  return true;
}

void range(unsigned value, unsigned low, unsigned high, const char* name)
{
  if (value < low || value > high) {
    throw input_error(std::string(name) + " must be from " + std::to_string(low) + " to " + std::to_string(high));
  }
}

} // namespace

void bandwidth(unsigned c_srs, unsigned b_srs, unsigned& m_srs, unsigned& count)
{
  range(c_srs, 0, 63, "C_SRS");
  range(b_srs, 0, 3, "B_SRS");
  m_srs = TABLE[b_srs][c_srs].m_srs;
  count = TABLE[b_srs][c_srs].count;
}

unsigned zadoff_chu_length(unsigned length)
{
  if (length < 36) {
    throw input_error("a sequence below 36 elements is read from a table of phases, which no SRS comb needs");
  }
  unsigned candidate = length - 1;
  while (!is_prime(candidate)) {
    --candidate;
  }
  return candidate;
}

void check(const resource& item)
{
  if (item.antenna_ports != 1 && item.antenna_ports != 2 && item.antenna_ports != 4) {
    throw input_error("an SRS resource has one, two or four antenna ports");
  }
  if (item.symbols != 1 && item.symbols != 2 && item.symbols != 4) {
    throw input_error("an SRS resource has one, two or four symbols");
  }
  range(item.start_symbol, 0, SYMBOLS_PER_SLOT - 1, "the start symbol");
  if (item.start_symbol + item.symbols > SYMBOLS_PER_SLOT) {
    throw input_error("the symbols of an SRS resource leave the slot");
  }
  range(item.c_srs, 0, 63, "C_SRS");
  range(item.sequence_id, 0, 1023, "the sequence identity");
  range(item.b_srs, 0, 3, "B_SRS");
  if (item.comb_size != 2 && item.comb_size != 4) {
    throw input_error("the comb of an SRS resource is 2 or 4");
  }
  range(item.comb_offset, 0, item.comb_size - 1, "the comb offset");
  range(item.cyclic_shift, 0, item.comb_size == 2 ? 7 : 11, "the cyclic shift");
  range(item.freq_position, 0, 67, "n_RRC");
  range(item.freq_shift, 0, 268, "n_shift");
  range(item.b_hop, 0, 3, "b_hop");
  if (item.hopping != "neither" && item.hopping != "group_hopping" && item.hopping != "sequence_hopping") {
    throw input_error("the hopping of the sequence is neither, group_hopping or sequence_hopping");
  }
}

bool hops(const resource& item)
{
  check(item);
  return item.b_hop < item.b_srs || item.hopping != "neither";
}

information derive(const resource& item, unsigned port)
{
  check(item);
  if (port >= item.antenna_ports) {
    throw input_error("the antenna port is not one of the resource");
  }
  if (hops(item)) {
    throw input_error("the estimator of the pin executes no entry whose band or sequence hops: "
                      "get_srs_information asserts both");
  }
  unsigned m_srs = 0;
  unsigned count = 0;
  bandwidth(item.c_srs, item.b_srs, m_srs, count);
  information made;
  made.comb_size       = item.comb_size;
  made.sounding_blocks = m_srs;
  made.sequence_length = m_srs * SUBCARRIERS_PER_RB / item.comb_size;
  made.sequence_group  = item.sequence_id % SEQUENCE_GROUPS;
  made.sequence_number = 0;
  made.n_cs_max        = item.comb_size == 4 ? 12 : 8;
  made.n_cs            = (item.cyclic_shift + (made.n_cs_max * port) / item.antenna_ports) % made.n_cs_max;
  unsigned offset      = item.comb_offset;
  if (item.cyclic_shift >= made.n_cs_max / 2 && item.cyclic_shift < made.n_cs_max && item.antenna_ports == 4 &&
      (port == 1 || port == 3)) {
    offset = (offset + item.comb_size / 2) % item.comb_size;
  }
  unsigned first = item.freq_shift * SUBCARRIERS_PER_RB + offset;
  for (unsigned index = 0; index <= item.b_srs; ++index) {
    bandwidth(item.c_srs, index, m_srs, count);
    const unsigned length = m_srs * SUBCARRIERS_PER_RB / item.comb_size;
    first += item.comb_size * length * (((4 * item.freq_position) / m_srs) % count);
  }
  made.initial_subcarrier = first;
  made.zadoff_chu_length  = zadoff_chu_length(made.sequence_length);
  return made;
}

std::vector<element> mask(const resource& item, unsigned port)
{
  const information    info = derive(item, port);
  std::vector<element> made;
  made.reserve(static_cast<std::size_t>(item.symbols) * info.sequence_length);
  for (unsigned symbol = item.start_symbol; symbol != item.start_symbol + item.symbols; ++symbol) {
    for (unsigned index = 0; index != info.sequence_length; ++index) {
      made.push_back({symbol, info.initial_subcarrier + info.comb_size * index});
    }
  }
  return made;
}

std::string mask_sha256(const std::vector<element>& elements)
{
  std::string lines;
  lines.reserve(elements.size() * 8);
  for (const element& item : elements) {
    lines += std::to_string(item.symbol) + ":" + std::to_string(item.subcarrier) + "\n";
  }
  return isac_replay::sha256_hex(lines.data(), lines.size());
}

void least_squares(const cf32* received, const cf32* reference, std::size_t count, cf32* estimate, std::uint8_t* valid)
{
  for (std::size_t index = 0; index != count; ++index) {
    const double yr = received[index].real();
    const double yi = received[index].imag();
    const double xr = reference[index].real();
    const double xi = reference[index].imag();
    const double d  = xr * xr + xi * xi;
    if (d == 0.0) {
      throw input_error("a configured pilot has zero reference power");
    }
    const float hr = static_cast<float>((yr * xr + yi * xi) / d);
    const float hi = static_cast<float>((yi * xr - yr * xi) / d);
    const bool  ok = std::isfinite(hr) && std::isfinite(hi);
    estimate[index] = ok ? cf32(hr, hi) : cf32(0.0F, 0.0F);
    valid[index]    = ok ? 1 : 0;
  }
}

double noise_deviation(const estimate& result)
{
  const double pairs = static_cast<double>(result.coefficients.size());
  // The RSRP of the pin is the summed coefficient power over the port pairs, before the division.
  const double summed = std::pow(10.0, result.rsrp_db / 10.0) * pairs;
  const double noise  = result.noise_variance > 0.0 ? std::sqrt(result.noise_variance) : 0.0;
  return std::max(noise, std::sqrt(summed) * NOISE_FLOOR_RATIO);
}

std::vector<cf32> denormalized(const estimate& result)
{
  const double      deviation = noise_deviation(result);
  std::vector<cf32> made;
  made.reserve(result.coefficients.size());
  for (const cf32& value : result.coefficients) {
    made.emplace_back(static_cast<float>(value.real() * deviation), static_cast<float>(value.imag() * deviation));
  }
  return made;
}

unity_verdict unity(const estimate& result, double tolerance)
{
  unity_verdict verdict;
  verdict.alignment_s  = result.time_alignment_s;
  verdict.resolution_s = result.resolution_s;
  if (!result.produced || result.coefficients.empty()) {
    verdict.reason = "the estimator produced no estimate";
    return verdict;
  }
  if (!(result.resolution_s > 0.0) || !std::isfinite(result.time_alignment_s)) {
    verdict.reason = "the estimator reports no resolution of its time alignment";
    return verdict;
  }
  if (std::fabs(result.time_alignment_s) > result.resolution_s) {
    verdict.reason = "the time alignment is not zero within its resolution";
    return verdict;
  }
  const double reference = std::abs(result.coefficients.front());
  if (!(reference > 0.0) || !std::isfinite(reference)) {
    verdict.reason = "the coefficient of the first receive port is zero or not finite";
    return verdict;
  }
  for (const cf32& value : result.coefficients) {
    const double difference = std::abs(value - result.coefficients.front()) / reference;
    if (!std::isfinite(difference)) {
      verdict.reason = "a coefficient is not finite";
      return verdict;
    }
    verdict.largest_difference = std::max(verdict.largest_difference, difference);
  }
  if (verdict.largest_difference > tolerance) {
    verdict.reason = "the coefficients of the receive ports differ";
    return verdict;
  }
  verdict.passed = true;
  return verdict;
}

spread summary(std::vector<double> values)
{
  spread made;
  made.count = values.size();
  if (values.empty()) {
    return made;
  }
  std::sort(values.begin(), values.end());
  double sum = 0.0;
  for (double value : values) {
    sum += value;
  }
  const auto rank = [&values](double quantile) {
    const std::size_t index = static_cast<std::size_t>(std::ceil(quantile * static_cast<double>(values.size())));
    return values[std::min(values.size() - 1, index == 0 ? 0 : index - 1)];
  };
  made.mean = sum / static_cast<double>(values.size());
  made.p50  = rank(0.50);
  made.p99  = rank(0.99);
  made.max  = values.back();
  return made;
}

} // namespace isac_srs

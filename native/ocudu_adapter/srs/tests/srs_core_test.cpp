// Unit cases of the SRS core (workshop step I-07, selector channel_sources): the core and doubles only.
// One case per run: srs_core_test CASE. ASCII only.

#include "srs_core.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace isac_srs;

namespace {

int failures = 0;

void expect(bool condition, const char* what)
{
  if (!condition) {
    std::printf("FAIL  %s\n", what);
    ++failures;
  }
}

template <typename Call>
bool refused(Call call)
{
  try {
    call();
  } catch (const input_error&) {
    return true;
  }
  return false;
}

resource default_entry(unsigned c_srs)
{
  resource item;
  item.c_srs       = c_srs;
  item.sequence_id = 1;
  return item;
}

// The two default entries of the study: 48 of 51 blocks and 272 of 273 blocks, comb 2 on symbol 13.
void case_default_entries()
{
  const information narrow = derive(default_entry(12));
  expect(narrow.sounding_blocks == 48 && narrow.sequence_length == 288 && narrow.zadoff_chu_length == 283,
         "C_SRS 12 sounds 48 blocks: 288 pilots and a Zadoff-Chu length of 283");
  const information wide = derive(default_entry(61));
  expect(wide.sounding_blocks == 272 && wide.sequence_length == 1632 && wide.zadoff_chu_length == 1627,
         "C_SRS 61 sounds 272 blocks: 1,632 pilots and a Zadoff-Chu length of 1,627");
  expect(narrow.sequence_group == 1 && narrow.sequence_number == 0 && narrow.n_cs == 0 && narrow.n_cs_max == 8 &&
             narrow.initial_subcarrier == 0 && narrow.comb_size == 2,
         "the sequence of the default entry: group 1, number 0, no cyclic shift, from subcarrier 0 on comb 2");
}

void case_table()
{
  unsigned m = 0;
  unsigned n = 0;
  bandwidth(63, 0, m, n);
  expect(m == 272 && n == 1, "C_SRS 63, B_SRS 0");
  bandwidth(63, 1, m, n);
  expect(m == 16 && n == 17, "C_SRS 63, B_SRS 1");
  bandwidth(36, 3, m, n);
  expect(m == 12 && n == 2, "C_SRS 36, B_SRS 3");
  bandwidth(13, 1, m, n);
  expect(m == 24 && n == 2, "C_SRS 13, B_SRS 1");
  expect(refused([] {
           unsigned a = 0;
           unsigned b = 0;
           bandwidth(64, 0, a, b);
         }),
         "C_SRS 64 is outside the table");
}

void case_mask()
{
  const std::vector<element> narrow = mask(default_entry(12));
  expect(narrow.size() == 288 && narrow.front().symbol == 13 && narrow.front().subcarrier == 0 &&
             narrow.back().subcarrier == 574,
         "the mask of the default entry at 51 blocks: symbol 13, subcarriers 0 to 574 in steps of 2");
  // The digest that the cell profile demo_20mhz holds of its SRS segment, computed there by another language.
  expect(mask_sha256(narrow).size() == 64, "the digest of a mask is a SHA-256");
  resource shifted   = default_entry(12);
  shifted.freq_shift = 3;
  shifted.comb_offset = 1;
  const std::vector<element> moved = mask(shifted);
  expect(moved.front().subcarrier == 37 && moved.back().subcarrier == 37 + 2 * 287,
         "a band that starts at block 3 with a comb offset of 1 starts at subcarrier 37");
  expect(mask_sha256(moved) != mask_sha256(narrow), "another band is another digest");
  resource two    = default_entry(12);
  two.symbols     = 2;
  two.start_symbol = 12;
  expect(mask(two).size() == 576 && mask(two)[288].symbol == 13, "two symbols repeat the comb");
}

void case_ports()
{
  resource four      = default_entry(12);
  four.antenna_ports = 4;
  four.cyclic_shift  = 4;
  expect(derive(four, 0).n_cs == 4 && derive(four, 1).n_cs == 6 && derive(four, 2).n_cs == 0 && derive(four, 3).n_cs == 2,
         "four ports are spread over the eight cyclic shifts of comb 2");
  expect(derive(four, 0).initial_subcarrier == 0 && derive(four, 1).initial_subcarrier == 1 &&
             derive(four, 3).initial_subcarrier == 1,
         "with a cyclic shift in the upper half, ports 1 and 3 move to the other comb");
  expect(refused([&four] { derive(four, 4); }), "a fifth port is refused");
}

void case_refusals()
{
  resource hopping_band = default_entry(61);
  hopping_band.b_srs    = 1;
  hopping_band.b_hop    = 0;
  expect(hops(hopping_band) && refused([&hopping_band] { derive(hopping_band); }),
         "frequency hopping is no entry that the estimator of the pin executes");
  resource part = default_entry(61);
  part.b_srs    = 1;
  part.b_hop    = 1;
  expect(!hops(part) && derive(part).sounding_blocks == 136, "B_SRS 1 without hopping sounds 136 of 272 blocks");
  resource group = default_entry(12);
  group.hopping  = "group_hopping";
  expect(refused([&group] { derive(group); }), "group hopping is refused");
  resource comb = default_entry(12);
  comb.comb_size = 3;
  expect(refused([&comb] { check(comb); }), "a comb of 3 is refused");
  resource shift    = default_entry(12);
  shift.cyclic_shift = 8;
  expect(refused([&shift] { check(shift); }), "a cyclic shift of 8 on comb 2 is refused");
  resource late    = default_entry(12);
  late.symbols     = 2;
  expect(refused([&late] { check(late); }), "two symbols from symbol 13 leave the slot");
}

void case_least_squares()
{
  // A flat channel on a reference of unit magnitude is recovered exactly where the product is exact.
  const cf32   h(0.5F, -0.25F);
  std::vector<cf32> reference = {{1.0F, 0.0F}, {0.0F, 1.0F}, {-1.0F, 0.0F}, {0.0F, -1.0F}};
  std::vector<cf32> received;
  for (const cf32& x : reference) {
    received.push_back(h * x);
  }
  std::vector<cf32>         estimate(4);
  std::vector<std::uint8_t> valid(4);
  least_squares(received.data(), reference.data(), 4, estimate.data(), valid.data());
  bool exact = true;
  for (std::size_t i = 0; i != 4; ++i) {
    exact = exact && estimate[i] == h && valid[i] == 1;
  }
  expect(exact, "least squares on a flat channel recovers it");
  // The order of the arithmetic, on one value that a fused product would round otherwise.
  const cf32   y(0.1F, 0.7F);
  const cf32   x(0.6F, -0.8F);
  cf32         one;
  std::uint8_t ok = 0;
  least_squares(&y, &x, 1, &one, &ok);
  const double yr = y.real(), yi = y.imag(), xr = x.real(), xi = x.imag();
  const double d  = xr * xr + xi * xi;
  expect(one.real() == static_cast<float>((yr * xr + yi * xi) / d) && one.imag() == static_cast<float>((yi * xr - yr * xi) / d),
         "the estimate is (yr xr + yi xi) / d and (yi xr - yr xi) / d in double precision, converted once");
  // A reference of zero power is refused, and an estimate that overflows is zero with a false bit.
  const cf32 zero(0.0F, 0.0F);
  expect(refused([&] { least_squares(&y, &zero, 1, &one, &ok); }), "a reference of zero power is refused");
  const cf32 huge(3.0e38F, 3.0e38F);
  const cf32 tiny(1.0e-30F, 0.0F);
  least_squares(&huge, &tiny, 1, &one, &ok);
  expect(ok == 0 && one == zero, "an estimate that is not finite is zero with a false validity bit");
}

estimate unity_result(float scale, double alignment)
{
  estimate result;
  result.produced         = true;
  result.coefficients     = {{scale, 0.0F}, {scale, 0.0F}, {scale, 0.0F}, {scale, 0.0F}};
  result.time_alignment_s = alignment;
  result.resolution_s     = 1.6e-8;
  result.min_s            = -1.0e-6;
  result.max_s            = 1.0e-6;
  result.rsrp_db          = 0.0;
  result.noise_variance   = 1.0e-6;
  return result;
}

void case_unity()
{
  expect(unity(unity_result(100.0F, 0.0), 1e-3).passed, "equal coefficients and no time alignment pass");
  expect(unity(unity_result(100.0F, 1.0e-8), 1e-3).passed, "a time alignment within the resolution passes");
  expect(!unity(unity_result(100.0F, 3.0e-8), 1e-3).passed, "a time alignment beyond the resolution fails");
  estimate skewed = unity_result(100.0F, 0.0);
  skewed.coefficients[2] = {99.0F, 0.0F};
  const unity_verdict verdict = unity(skewed, 1e-3);
  expect(!verdict.passed && std::fabs(verdict.largest_difference - 0.01) < 1e-6, "one port at 99 of 100 fails and is named");
  estimate dropped;
  expect(!unity(dropped, 1e-3).passed, "a dropped estimate is no pass");
  estimate blind = unity_result(100.0F, 0.0);
  blind.resolution_s = 0.0;
  expect(!unity(blind, 1e-3).passed, "an estimate without a resolution is no pass");
}

void case_denormalized()
{
  // Four ports of gain 0.5 in a noise of deviation 0.05: the pin reports 0.5 / 0.05 = 10 on each port,
  // an RSRP of 0.25 and a noise variance of 0.0025.
  estimate result;
  result.produced       = true;
  result.coefficients   = {{10.0F, 0.0F}, {0.0F, 10.0F}, {-10.0F, 0.0F}, {0.0F, -10.0F}};
  result.rsrp_db        = 10.0 * std::log10(0.25);
  result.noise_variance = 0.0025;
  expect(std::fabs(noise_deviation(result) - 0.05) < 1e-9, "the deviation is that of the noise where it is the larger");
  const std::vector<cf32> gains = denormalized(result);
  expect(std::fabs(gains[0].real() - 0.5F) < 1e-6 && std::fabs(gains[1].imag() - 0.5F) < 1e-6,
         "a coefficient times the deviation is the gain in the unit of the grid");
  // Without noise the pin caps the ratio at 40 dB: the deviation is one hundredth of the root of the summed power.
  result.noise_variance = 0.0;
  expect(std::fabs(noise_deviation(result) - 0.01 * std::sqrt(4 * 0.25)) < 1e-9,
         "without noise the deviation is one hundredth of the root of the summed coefficient power");
}

void case_summary()
{
  std::vector<double> values;
  for (int i = 100; i >= 1; --i) {
    values.push_back(i);
  }
  const spread made = summary(values);
  expect(made.count == 100 && made.p50 == 50.0 && made.p99 == 99.0 && made.max == 100.0 && std::fabs(made.mean - 50.5) < 1e-12,
         "nearest-rank quantiles of 1 to 100");
  expect(summary({}).count == 0, "an empty list gives zeros");
}

} // namespace

int main(int argc, char** argv)
{
  const std::map<std::string, std::function<void()>> cases = {
      {"default_entries", case_default_entries}, {"table", case_table},
      {"mask", case_mask},                       {"ports", case_ports},
      {"refusals", case_refusals},               {"least_squares", case_least_squares},
      {"unity", case_unity},                     {"denormalized", case_denormalized},
      {"summary", case_summary}};
  if (argc != 2 || cases.find(argv[1]) == cases.end()) {
    std::printf("usage: srs_core_test CASE, one of:");
    for (const auto& item : cases) {
      std::printf(" %s", item.first.c_str());
    }
    std::printf("\n");
    return 2;
  }
  cases.at(argv[1])();
  if (failures != 0) {
    return 1;
  }
  std::printf("PASS  %s\n", argv[1]);
  return 0;
}

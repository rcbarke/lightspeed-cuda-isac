// SRS as a sensing source, staged (workshop step I-07, selector channel_sources). Host-free core.
//
// One occasion of a sounding reference signal is one resource of an SRS configuration in one
// slot: a low-PAPR sequence on a comb of the carrier grid (TS 38.211 6.4.1.4). This core holds
// what the staged tool srs_stage needs beside the pinned receiver, and nothing of the receiver:
//
//   derive          what the pin derives of a resource for one antenna port, written a second
//                   time, so that the tool compares it with get_srs_information of the pin
//   mask            the elements of an occasion and their digest, as a cell profile digests them
//   least_squares   H = Y conj(X) / |X|^2 on the comb: the stage O2 of an occasion
//   denormalized    the wideband coefficient of the pin's estimator in the unit of the grid
//   unity           the verdict of the unit vector: a time alignment of zero within its
//                   resolution and equal coefficients on every receive port
//   summary         the distribution of a list of call times
//
// The estimator itself is the pin's, on the host and on the device, and is called by the tool.
// Order of the arithmetic of least_squares, so that a reference in another language reproduces
// every bit: the operands are single-precision values, d = xr xr + xi xi, the real part is
// (yr xr + yi xi) / d and the imaginary part (yi xr - yr xi) / d, each in double precision and
// converted to single precision once. It is compiled without contraction.
//
// This file includes the channel application core of replay/ for its hash and nothing of OCUDU.
// All text in this directory is ASCII.

#pragma once

#include "replay_core.h"
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace isac_srs {

using cf32 = isac_replay::cf32;
using isac_replay::input_error;

constexpr unsigned SUBCARRIERS_PER_RB = 12;
constexpr unsigned SYMBOLS_PER_SLOT   = 14;
constexpr unsigned SEQUENCE_GROUPS    = 30;
/// The cap of the pin's estimator on the ratio of a coefficient to the noise deviation: 40 dB.
constexpr double NOISE_FLOOR_RATIO = 0.01;

/// The fields of an SRS resource, as srs_resource_configuration of the pin holds them.
struct resource {
  unsigned    antenna_ports = 1;
  unsigned    symbols       = 1;
  unsigned    start_symbol  = 13;
  unsigned    c_srs         = 0;
  unsigned    sequence_id   = 0;
  unsigned    b_srs         = 0;
  unsigned    comb_size     = 2;
  unsigned    comb_offset   = 0;
  unsigned    cyclic_shift  = 0;
  unsigned    freq_position = 0;
  unsigned    freq_shift    = 0;
  unsigned    b_hop         = 0;
  std::string hopping       = "neither";
};

/// What the pin derives of a resource for one antenna port (srs_information of the pin).
struct information {
  unsigned sequence_length    = 0;
  unsigned sequence_group     = 0;
  unsigned sequence_number    = 0;
  unsigned n_cs               = 0;
  unsigned n_cs_max           = 0;
  unsigned initial_subcarrier = 0;
  unsigned comb_size          = 0;
  unsigned sounding_blocks    = 0;
  unsigned zadoff_chu_length  = 0;
};

/// m_SRS and N of TS 38.211 Table 6.4.1.4.3-1 for one C_SRS and one B_SRS. Throws input_error outside the table.
void bandwidth(unsigned c_srs, unsigned b_srs, unsigned& m_srs, unsigned& count);

/// The largest prime below a length of 36 or more.
unsigned zadoff_chu_length(unsigned length);

/// Checks the ranges of a resource. Throws input_error with the field.
void check(const resource& item);

/// True where the band or the sequence of a resource hops: the estimator of the pin executes no such entry.
bool hops(const resource& item);

/// get_srs_information of the pin, value for value. Throws input_error for a resource that hops.
information derive(const resource& item, unsigned port = 0);

struct element {
  unsigned symbol     = 0;
  unsigned subcarrier = 0;
};

/// The elements of one occasion of one port, by symbol and then by subcarrier, in carrier coordinates.
std::vector<element> mask(const resource& item, unsigned port = 0);

/// SHA-256 of the elements as "symbol:subcarrier" lines: the digest a cell profile holds of its segments.
std::string mask_sha256(const std::vector<element>& elements);

/// The pilot least squares of one row. valid[i] is 0 where an estimate is not finite as single
/// precision, and the estimate is then zero. Throws input_error for a reference of zero power.
void least_squares(const cf32* received, const cf32* reference, std::size_t count, cf32* estimate, std::uint8_t* valid);

/// One result of the pin's estimator, as it returns it.
struct estimate {
  bool              produced = false; ///< False where the forced device path dropped the estimate.
  std::vector<cf32> coefficients;     ///< One wideband coefficient for each port pair, over the noise deviation.
  double            epre_db        = 0.0;
  double            rsrp_db        = 0.0;
  double            noise_variance = 0.0;
  double            time_alignment_s = 0.0;
  double            resolution_s     = 0.0;
  double            min_s            = 0.0;
  double            max_s            = 0.0;
};

/// The deviation the pin divided its coefficients by: the larger of the noise deviation and one
/// hundredth of the root of the summed coefficient power, which its RSRP states per port pair.
double noise_deviation(const estimate& result);

/// The coefficients in the unit of the grid: each multiplied by noise_deviation.
std::vector<cf32> denormalized(const estimate& result);

struct unity_verdict {
  bool        passed             = false;
  double      largest_difference = 0.0; ///< Largest |c[rx] - c[0]| / |c[0]|.
  double      alignment_s        = 0.0;
  double      resolution_s       = 0.0;
  std::string reason;
};

/// The unit vector of the card: on the unity channel the time alignment is zero within its
/// resolution, and the coefficients of the receive ports are equal within the tolerance.
unity_verdict unity(const estimate& result, double tolerance);

struct spread {
  std::size_t count = 0;
  double      mean  = 0.0;
  double      p50   = 0.0;
  double      p99   = 0.0;
  double      max   = 0.0;
};

/// Nearest-rank quantiles of a list of values. An empty list gives zeros.
spread summary(std::vector<double> values);

} // namespace isac_srs

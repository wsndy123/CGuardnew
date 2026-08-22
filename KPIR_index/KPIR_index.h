#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef KPIR_INDEX_PYTHON_HOME
#define KPIR_INDEX_PYTHON_HOME \
    "C:\\Users\\DELL\\AppData\\Local\\Programs\\Python\\Python313"
#endif

#ifndef KPIR_INDEX_PYTHON_SITE_PACKAGES
#define KPIR_INDEX_PYTHON_SITE_PACKAGES \
    "C:\\Users\\DELL\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages"
#endif

namespace kpir_index {

constexpr std::uint32_t kPlaintextModulus = 1U << 8;      // p = 2^8
constexpr std::uint64_t kCiphertextModulus = 1ULL << 32;  // q = 2^32
constexpr std::uint32_t kLweDimension = 1U << 10;         // n = 1024
constexpr double kGaussianSigma = 6.4;
constexpr std::uint32_t kApproximationError = 4;          // epsilon = 4

// Communication entries are in KiB (1024 bytes).
enum CommunicationIndex : std::size_t {
    COMM_OFFLINE_SERVER_TO_CLIENT = 0,
    COMM_ONLINE_QUERY_CLIENT_TO_SERVER,
    COMM_ONLINE_ANSWER_SERVER_TO_CLIENT,
    COMM_COUNT
};

// Timing entries are in milliseconds.
enum TimingIndex : std::size_t {
    TIME_OFFLINE_SERVER = 0,
    TIME_OFFLINE_CLIENT,
    TIME_ONLINE_CLIENT_QUERY,
    TIME_ONLINE_SERVER_ANSWER,
    TIME_ONLINE_CLIENT_RECOVER,
    TIME_COUNT
};

const char* communication_label(std::size_t index) noexcept;
const char* timing_label(std::size_t index) noexcept;

} // namespace kpir_index

// Simulates the paper's third construction, KPIR_index, instantiated with
// SimplePIR-based Row-KOPIR.
//
// N         : number of key/value pairs
// key_len   : key length in bytes; the benchmark uses 8
// value_len : value length in bytes
// comm      : communication statistics in KiB, indexed by CommunicationIndex
// time      : timing statistics in ms, indexed by TimingIndex
//
// Parameters:
//   p = 2^8, q = 2^32, n = 2^10, s <- Z_q^n, epsilon = 4.
//
// The server sorts key||value records.  Each encoded row contains a central
// block of records plus four repeated records before and four repeated records
// after that block.  The client uses an epsilon-approximate piecewise-linear
// key-to-index mapping, retrieves one complete encoded row with SimplePIR, and
// performs local key matching.
//
// Only the offline H=A*DB computation converts its NumPy operands to
// float64 and permits the linked BLAS backend to use multiple threads.
// Query, Answer, Recover, sorting, mapping, and all other stages remain
// ordinary single-threaded C++ operations.  The original all-zero padding
// row used for power-of-two dimensions is retained.
//
// Returns true only when the mapping error, selected row, complete recovered
// row, local keyword match, and recovered value all pass strict checks.
bool simulate_KPIR_index(std::uint64_t N,
                         std::size_t key_len,
                         std::size_t value_len,
                         std::vector<double>& comm,
                         std::vector<double>& time);

int KPIR_indexmain();

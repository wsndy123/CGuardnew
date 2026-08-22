#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef SORTPIR_SIMPLEPIR_PYTHON_HOME
#define SORTPIR_SIMPLEPIR_PYTHON_HOME \
    "C:\\Users\\DELL\\AppData\\Local\\Programs\\Python\\Python313"
#endif

#ifndef SORTPIR_SIMPLEPIR_PYTHON_SITE_PACKAGES
#define SORTPIR_SIMPLEPIR_PYTHON_SITE_PACKAGES \
    "C:\\Users\\DELL\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages"
#endif

namespace sortpir_simplepir {

    constexpr std::uint32_t kPlaintextModulus = 1U << 8;      // p = 2^8
    constexpr std::uint64_t kCiphertextModulus = 1ULL << 32;  // q = 2^32
    constexpr std::uint32_t kLweDimension = 1U << 10;         // n = 1024
    constexpr double kGaussianSigma = 6.4;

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

} // namespace sortpir_simplepir

// Simulates SortPIR instantiated with row-query SimplePIR.
//
// N         : number of key/value pairs
// key_len   : key length in bytes; the supplied benchmark uses 8
// value_len : value length in bytes
// comm      : communication statistics in KiB, indexed by CommunicationIndex
// time      : timing statistics in ms, indexed by TimingIndex
//
// The implementation uses
//   p = 2^8, q = 2^32, n = 2^10,
//   s <- Z_q^n,
// and retrieves one complete sorted database row.  The client then performs
// local keyword matching and returns the value paired with the selected key.
//
// Returns true only when the flag-selected row, complete SimplePIR row, local
// keyword match, and recovered value all pass strict correctness checks.
bool simulate_sortPIR_SimplePIR(std::uint64_t N,
    std::size_t key_len,
    std::size_t value_len,
    std::vector<double>& comm,
    std::vector<double>& time);

int sortPIR_SimplePIRmain();

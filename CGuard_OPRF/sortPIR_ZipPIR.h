#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <limits>

namespace sortpir_zippir {

constexpr std::uint32_t kPlaintextModulus = 1U << 8;      // p = 2^8
constexpr std::uint64_t kCiphertextModulus = 1ULL << 32;  // q = 2^32
constexpr std::uint32_t kLweDimension = 1400U;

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

} // namespace sortpir_zippir

// Simulates SortPIR instantiated with the row-query ZipPIR implementation.
//
// N         : number of key/value pairs
// key_len   : key length in bytes
// value_len : value length in bytes
// comm      : communication statistics in KiB, indexed by CommunicationIndex
// time      : timing statistics in ms, indexed by TimingIndex
//
// Returns true only when all of the following checks pass:
// 1. the flags locate the correct sorted row;
// 2. every byte returned by ZipPIR equals the corresponding database row;
// 3. local keyword matching finds the requested key;
// 4. the recovered value equals the original value.
bool simulate_sortPIR_ZipPIR(
    std::uint64_t N,
    std::size_t key_len,
    std::size_t value_len,
    std::vector<double>& comm,
    std::vector<double>& time,
    std::uint64_t forced_row = UINT64_MAX,
    bool cguard_measurement_mode = false);

// CGuard-only value-only database mode. The standalone test driver calls
// only this entry; the generic PIR benchmark entry is retained solely as an
// internal compatibility helper and is never executed by CGuard_OPRF_test.cpp.
// The PIR database stores exactly N records
// of value_len bytes; no sorting key is stored in the matrix. The caller
// supplies the already sorted values, the row selected from its external
// 64-bit flag hint, and the query fingerprint used for local comparison.
//
// Only the first (leaked) invocation should be used for performance. The
// function keeps the original ZipPIR optimization and immutable first-run
// caches under C:\Users\DELL\Desktop\code\newdata\CGuard_OPRF.
bool simulate_value_only_ZipPIR(
    std::uint64_t N,
    std::size_t value_len,
    const std::vector<unsigned char>& sorted_values,
    std::uint64_t selected_row,
    const unsigned char* query_value,
    std::vector<double>& comm,
    std::vector<double>& time,
    bool& reported_leaked);

int sortPIR_ZipPIRmain();

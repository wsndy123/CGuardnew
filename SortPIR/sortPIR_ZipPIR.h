#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sortpir_zippir {

constexpr std::uint32_t kPlaintextModulus = 1U << 8;      // p = 2^8
constexpr std::uint64_t kCiphertextModulus = 1ULL << 32;  // q = 2^32
constexpr std::uint32_t kLweDimension = 1400;            // n = 1400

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
bool simulate_sortPIR_ZipPIR(std::uint64_t N,
                             std::size_t key_len,
                             std::size_t value_len,
                             std::vector<double>& comm,
                             std::vector<double>& time);

int sortPIR_ZipPIRmain();

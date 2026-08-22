#include "sortPIR_ZipPIR.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <openssl/bn.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/sha.h>

#include "paillier_my.h"

// ZipPIR.h exposes the benchmark persistence state through a documented
// adapter surface.  This avoids the non-portable '#define private public'
// technique, which changes MSVC member-function name decoration and causes
// LNK2001 errors.
#include "ZipPIR.h"

namespace sortpir_zippir {
namespace {

using Clock = std::chrono::steady_clock;
using ByteVector = std::vector<unsigned char>;

static_assert(zippir::kPlaintextModulus == kPlaintextModulus,
              "SortPIR and ZipPIR plaintext moduli differ");
static_assert(zippir::kCiphertextModulus == kCiphertextModulus,
              "SortPIR and ZipPIR ciphertext moduli differ");
static_assert(zippir::kLweDimension == kLweDimension,
              "SortPIR and ZipPIR LWE dimensions differ");

constexpr const char* kDatasetMagic = "SORTPIR_ZIPPIR_BIN_V2_SORTED";
constexpr const char* kClientStateMagic = "SORTPIR_ZIPPIR_CLIENT_BINARY_N1400_VALUEONLY_V6";
constexpr const char* kServerStateMagic = "SORTPIR_ZIPPIR_SERVER_BINARY_N1400_VALUEONLY_V6";
constexpr const char* kPerformanceMagic = "SORTPIR_ZIPPIR_PERF_BINARY_N1400_VALUEONLY_V6";
constexpr char kRnsMagic[8] = {'S','P','F','R','N','S','0','6'};

struct OfflineMetrics {
    double server_ms = 0.0;
    double client_ms = 0.0;
    double server_to_client_kib = 0.0;
};

struct CasePaths {
    std::filesystem::path directory;
    std::filesystem::path database;
    std::filesystem::path client_state;
    std::filesystem::path server_state;
    std::filesystem::path performance;
    std::filesystem::path rns_hint;
};

struct LoadedDatabase {
    zippir::ZipPIRParameters params;
    ByteVector arranged;
    std::array<unsigned char, 32> hash{};
};

struct OfflineSeeds {
    std::array<unsigned char, 32> client{};
    std::array<unsigned char, 32> server{};
};

struct BNCTXDeleter {
    void operator()(BN_CTX* value) const noexcept { BN_CTX_free(value); }
};
using BNCTXPtr = std::unique_ptr<BN_CTX, BNCTXDeleter>;

BNCTXPtr make_bn_ctx() {
    BN_CTX* raw = BN_CTX_new();
    if (raw == nullptr) {
        throw paillier_my::OpenSSLError("BN_CTX_new failed");
    }
    return BNCTXPtr(raw);
}

void require_bn(int ok, const char* message) {
    if (ok != 1) {
        throw paillier_my::OpenSSLError(message);
    }
}

double elapsed_ms(const Clock::time_point& begin) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - begin).count();
}

double round_six(double value) {
    return std::round(value * 1000000.0) / 1000000.0;
}

std::filesystem::path root_directory() {
#ifdef _WIN32
    return std::filesystem::path(
        "C:\\Users\\DELL\\Desktop\\code\\newdata\\CGuard_OPRF");
#else
    // Only used for non-Windows smoke tests.
    return std::filesystem::path("/tmp/CGuard_OPRF");
#endif
}

CasePaths make_case_paths(std::uint64_t N,
                          std::size_t key_len,
                          std::size_t value_len) {
    std::ostringstream n_dir;
    n_dir << "N_" << N;
    std::ostringstream case_dir;
    case_dir << "K" << key_len << "_V" << value_len;

    CasePaths paths;
    paths.directory = root_directory() / n_dir.str() / case_dir.str();

    // The requested database file name is preserved exactly.  The N-specific
    // parent directory prevents the four database sizes from overwriting one
    // another even though N is not part of the requested file name.
    std::ostringstream db_name;
    db_name << "sortPIR_ZipPIR_" << key_len << '_' << value_len << ".txt";
    paths.database = paths.directory / db_name.str();
    paths.client_state = paths.directory / "sortPIR_ZipPIR_client_offline_value_only_v6.txt";
    paths.server_state = paths.directory / "sortPIR_ZipPIR_server_offline_value_only_v6.txt";
    paths.performance = paths.directory / "sortPIR_ZipPIR_offline_performance_value_only_v6.txt";
    paths.rns_hint = paths.directory / "sortPIR_ZipPIR_hint_rns_value_only_v6.bin";
    return paths;
}


CasePaths make_value_only_case_paths(std::uint64_t N,
                                     std::size_t value_len) {
    std::ostringstream n_dir;
    n_dir << "N_" << N;
    std::ostringstream t_dir;
    t_dir << "T_" << value_len;

    CasePaths paths;
    paths.directory = root_directory() / n_dir.str() / t_dir.str()
        / "PIR_CGUARD_ONLY_U256_FLOAT64_V3";
    paths.database = paths.directory / "CGuard_OPRF_value_only_database_u256_f64_v3.bin";
    paths.client_state = paths.directory
        / "CGuard_OPRF_value_only_client_state_u256_f64_v3.txt";
    paths.server_state = paths.directory
        / "CGuard_OPRF_value_only_server_state_u256_f64_v3.txt";
    paths.performance = paths.directory
        / "CGuard_OPRF_value_only_performance_u256_f64_v3.txt";
    paths.rns_hint = paths.directory
        / "CGuard_OPRF_value_only_hint_rns_u256_f64_v3.bin";
    return paths;
}

void create_directories_or_throw(const std::filesystem::path& directory) {
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to create SortPIR-ZipPIR directory: " + ec.message());
    }
}

void random_bytes(unsigned char* output, std::size_t count) {
    constexpr std::size_t kChunk = 1U << 20;
    std::size_t offset = 0;
    while (offset < count) {
        const std::size_t take = std::min(kChunk, count - offset);
        if (RAND_bytes(output + offset, static_cast<int>(take)) != 1) {
            throw paillier_my::OpenSSLError("RAND_bytes failed");
        }
        offset += take;
    }
}

std::string hex_encode(const unsigned char* data, std::size_t size) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string result(size * 2U, '0');
    for (std::size_t i = 0; i < size; ++i) {
        result[2U * i] = kHex[data[i] >> 4U];
        result[2U * i + 1U] = kHex[data[i] & 0x0FU];
    }
    return result;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

ByteVector hex_decode(const std::string& text) {
    if ((text.size() & 1U) != 0U) {
        throw std::runtime_error("Invalid odd-length hexadecimal field");
    }
    ByteVector result(text.size() / 2U);
    for (std::size_t i = 0; i < result.size(); ++i) {
        const int hi = hex_nibble(text[2U * i]);
        const int lo = hex_nibble(text[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            throw std::runtime_error("Invalid hexadecimal field");
        }
        result[i] = static_cast<unsigned char>((hi << 4) | lo);
    }
    return result;
}

std::string digest_hex(const std::array<unsigned char, 32>& digest) {
    return hex_encode(digest.data(), digest.size());
}

std::array<unsigned char, 32> parse_digest(const std::string& text) {
    const ByteVector bytes = hex_decode(text);
    if (bytes.size() != 32U) {
        throw std::runtime_error("SHA-256 field has the wrong length");
    }
    std::array<unsigned char, 32> result{};
    std::copy(bytes.begin(), bytes.end(), result.begin());
    return result;
}

void write_u32(std::ostream& out, std::uint32_t value) {
    unsigned char bytes[4];
    for (int i = 0; i < 4; ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xFFU);
    }
    out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void write_u64(std::ostream& out, std::uint64_t value) {
    unsigned char bytes[8];
    for (int i = 0; i < 8; ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xFFU);
    }
    out.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

bool read_u32(std::istream& in, std::uint32_t& value) {
    unsigned char bytes[4];
    if (!in.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) {
        return false;
    }
    value = 0;
    for (int i = 0; i < 4; ++i) {
        value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return true;
}

bool read_u64(std::istream& in, std::uint64_t& value) {
    unsigned char bytes[8];
    if (!in.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) {
        return false;
    }
    value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
    }
    return true;
}

std::string read_line_or_throw(std::istream& in, const char* description) {
    std::string line;
    if (!std::getline(in, line)) {
        throw std::runtime_error(std::string("Missing ") + description);
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    return line;
}

std::pair<std::string, std::string> split_key_value(const std::string& line) {
    const std::size_t position = line.find('=');
    if (position == std::string::npos) {
        throw std::runtime_error("Malformed offline-state line: " + line);
    }
    return {line.substr(0, position), line.substr(position + 1U)};
}

std::string read_expected_value(std::istream& in, const std::string& key) {
    const auto pair = split_key_value(read_line_or_throw(in, key.c_str()));
    if (pair.first != key) {
        throw std::runtime_error(
            "Expected field " + key + " but read " + pair.first);
    }
    return pair.second;
}

void write_field(std::ostream& out,
                 const std::string& key,
                 const std::string& value) {
    out << key << '=' << value << '\n';
}

void write_field(std::ostream& out,
                 const std::string& key,
                 std::uint64_t value) {
    out << key << '=' << value << '\n';
}

void write_field(std::ostream& out,
                 const std::string& key,
                 double value) {
    out << key << '=' << std::fixed << std::setprecision(6) << value << '\n';
}

std::uint64_t parse_u64(const std::string& text, const char* field) {
    std::size_t used = 0;
    const unsigned long long value = std::stoull(text, &used, 10);
    if (used != text.size()) {
        throw std::runtime_error(std::string("Invalid integer field: ") + field);
    }
    return static_cast<std::uint64_t>(value);
}

double parse_double(const std::string& text, const char* field) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) {
        throw std::runtime_error(std::string("Invalid floating field: ") + field);
    }
    return value;
}

void atomic_replace(const std::filesystem::path& temporary,
                    const std::filesystem::path& final_path) {
    std::error_code ec;
    std::filesystem::remove(final_path, ec);
    ec.clear();
    std::filesystem::rename(temporary, final_path, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to finalize offline cache: " + ec.message());
    }
}

int compare_key(const unsigned char* lhs,
                const unsigned char* rhs,
                std::size_t key_len) noexcept {
    return std::memcmp(lhs, rhs, key_len);
}

bool keyspace_can_hold(std::uint64_t N, std::size_t key_len) {
    if (key_len >= 8U) {
        return true;
    }
    const unsigned bits = static_cast<unsigned>(key_len * 8U);
    const std::uint64_t capacity = 1ULL << bits;
    return N <= capacity;
}

void generate_sorted_database(const CasePaths& paths,
                              std::uint64_t N,
                              std::size_t key_len,
                              std::size_t value_len) {
    if (!keyspace_can_hold(N, key_len)) {
        throw std::invalid_argument(
            "The key space is too small to generate N unique keys");
    }
    create_directories_or_throw(paths.directory);

    if (N > std::numeric_limits<std::size_t>::max() / key_len) {
        throw std::overflow_error("N*key_len overflows size_t");
    }
    ByteVector keys(static_cast<std::size_t>(N) * key_len);
    std::vector<std::uint64_t> order(static_cast<std::size_t>(N));
    std::iota(order.begin(), order.end(), 0ULL);

    std::cout << "Generating " << N << " unique random keys and sorting them...\n";
    for (;;) {
        random_bytes(keys.data(), keys.size());
        std::sort(order.begin(), order.end(),
            [&](std::uint64_t a, std::uint64_t b) {
                return compare_key(
                    keys.data() + static_cast<std::size_t>(a) * key_len,
                    keys.data() + static_cast<std::size_t>(b) * key_len,
                    key_len) < 0;
            });
        bool duplicate = false;
        for (std::size_t i = 1; i < order.size(); ++i) {
            const unsigned char* previous = keys.data()
                + static_cast<std::size_t>(order[i - 1U]) * key_len;
            const unsigned char* current = keys.data()
                + static_cast<std::size_t>(order[i]) * key_len;
            if (compare_key(previous, current, key_len) == 0) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            break;
        }
        std::cout << "A duplicate random key occurred; regenerating the key set...\n";
    }

    const std::filesystem::path temporary = paths.database.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create SortPIR database file");
    }
    std::vector<char> io_buffer(1U << 20);
    out.rdbuf()->pubsetbuf(io_buffer.data(),
                           static_cast<std::streamsize>(io_buffer.size()));
    out << kDatasetMagic << ' ' << N << ' ' << key_len << ' ' << value_len << '\n';

    constexpr std::size_t kBlockRecords = 4096;
    const std::size_t record_len = key_len + value_len;
    ByteVector record_block(kBlockRecords * record_len);
    ByteVector value_block(kBlockRecords * value_len);

    for (std::uint64_t base = 0; base < N; base += kBlockRecords) {
        const std::size_t count = static_cast<std::size_t>(
            std::min<std::uint64_t>(kBlockRecords, N - base));
        if (value_len != 0) {
            random_bytes(value_block.data(), count * value_len);
        }
        for (std::size_t j = 0; j < count; ++j) {
            const std::uint64_t original_index = order[
                static_cast<std::size_t>(base) + j];
            unsigned char* destination = record_block.data() + j * record_len;
            const unsigned char* key = keys.data()
                + static_cast<std::size_t>(original_index) * key_len;
            std::memcpy(destination, key, key_len);
            if (value_len != 0) {
                std::memcpy(destination + key_len,
                            value_block.data() + j * value_len,
                            value_len);
            }
        }
        out.write(reinterpret_cast<const char*>(record_block.data()),
                  static_cast<std::streamsize>(count * record_len));
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("Writing SortPIR database failed");
    }
    out.close();
    atomic_replace(temporary, paths.database);
}

void ensure_database_exists(const CasePaths& paths,
                            std::uint64_t N,
                            std::size_t key_len,
                            std::size_t value_len) {
    if (std::filesystem::exists(paths.database)) {
        return;
    }
    std::cout << "Database does not exist. Random generation time is excluded "
                 "from the offline server timing.\n";
    generate_sorted_database(paths, N, key_len, value_len);
}

LoadedDatabase load_sorted_database(const CasePaths& paths,
                                    std::uint64_t N,
                                    std::size_t key_len,
                                    std::size_t value_len) {
    const std::size_t record_len = key_len + value_len;
    zippir::ZipPIRParameters params = zippir::ZipPIRParameters::create(
        N, record_len, zippir::kPaillierBits);

    if (params.row_count > std::numeric_limits<std::size_t>::max()
        / params.row_bytes) {
        throw std::overflow_error("Sorted database matrix is too large");
    }
    ByteVector arranged(static_cast<std::size_t>(
        params.row_count * params.row_bytes), 0U);

    std::ifstream in(paths.database, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open SortPIR database file");
    }
    std::vector<char> io_buffer(1U << 20);
    in.rdbuf()->pubsetbuf(io_buffer.data(),
                          static_cast<std::streamsize>(io_buffer.size()));

    const std::string header = read_line_or_throw(in, "database header");
    std::istringstream parser(header);
    std::string magic;
    std::uint64_t file_N = 0;
    std::size_t file_key_len = 0;
    std::size_t file_value_len = 0;
    parser >> magic >> file_N >> file_key_len >> file_value_len;
    if (magic != kDatasetMagic || file_N != N
        || file_key_len != key_len || file_value_len != value_len) {
        throw std::runtime_error(
            "SortPIR database header does not match this simulation case");
    }

    ByteVector record(record_len);
    ByteVector previous_key(key_len);
    bool have_previous = false;
    for (std::uint64_t index = 0; index < N; ++index) {
        if (!in.read(reinterpret_cast<char*>(record.data()),
                     static_cast<std::streamsize>(record.size()))) {
            throw std::runtime_error(
                "SortPIR database ended before N records were read");
        }
        if (have_previous
            && compare_key(previous_key.data(), record.data(), key_len) >= 0) {
            throw std::runtime_error(
                "Database keys must be strictly increasing and unique");
        }
        std::memcpy(previous_key.data(), record.data(), key_len);
        have_previous = true;

        const std::uint64_t row = index / params.elements_per_row;
        const std::uint64_t position = index % params.elements_per_row;
        const std::uint64_t destination = row * params.row_bytes
            + position * static_cast<std::uint64_t>(record_len);
        std::memcpy(arranged.data() + static_cast<std::size_t>(destination),
                    record.data(), record_len);
    }

    LoadedDatabase result;
    result.params = params;
    result.hash = zippir::sha256_bytes(arranged);
    result.arranged = std::move(arranged);
    return result;
}

std::array<unsigned char, 32> derive_digest(
    const std::array<unsigned char, 32>& seed,
    const char* domain,
    std::uint64_t counter) {
    EVP_MD_CTX* raw = EVP_MD_CTX_new();
    if (raw == nullptr) {
        throw paillier_my::OpenSSLError("EVP_MD_CTX_new failed");
    }
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(
        raw, EVP_MD_CTX_free);
    if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1
        || EVP_DigestUpdate(ctx.get(), seed.data(), seed.size()) != 1
        || EVP_DigestUpdate(ctx.get(), domain, std::strlen(domain)) != 1) {
        throw paillier_my::OpenSSLError("EVP SHA-256 initialization failed");
    }
    unsigned char counter_bytes[8];
    for (int i = 0; i < 8; ++i) {
        counter_bytes[i] = static_cast<unsigned char>(
            (counter >> (56 - 8 * i)) & 0xFFU);
    }
    if (EVP_DigestUpdate(ctx.get(), counter_bytes, sizeof(counter_bytes)) != 1) {
        throw paillier_my::OpenSSLError("EVP SHA-256 update failed");
    }
    std::array<unsigned char, 32> digest{};
    unsigned int digest_size = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest.data(), &digest_size) != 1
        || digest_size != digest.size()) {
        throw paillier_my::OpenSSLError("EVP SHA-256 final failed");
    }
    return digest;
}

ByteVector deterministic_bytes(const std::array<unsigned char, 32>& seed,
                               const char* domain,
                               std::uint64_t item,
                               std::size_t count) {
    ByteVector output(count);
    std::size_t offset = 0;
    std::uint64_t block = 0;
    while (offset < count) {
        const std::uint64_t combined = item * 0x9E3779B97F4A7C15ULL + block;
        const auto digest = derive_digest(seed, domain, combined);
        const std::size_t take = std::min(digest.size(), count - offset);
        std::memcpy(output.data() + offset, digest.data(), take);
        offset += take;
        ++block;
    }
    return output;
}

ByteVector sample_upper_flag(const unsigned char* row_max,
                             const unsigned char* next_row_min,
                             bool has_next_row,
                             std::size_t key_len,
                             const std::array<unsigned char, 32>& server_seed,
                             std::uint64_t row_index) {
    BNCTXPtr ctx = make_bn_ctx();
    paillier_my::BigNum low = paillier_my::BigNum::from_bytes(row_max, key_len);
    paillier_my::BigNum upper_exclusive;
    if (has_next_row) {
        upper_exclusive = paillier_my::BigNum::from_bytes(
            next_row_min, key_len);
    } else {
        require_bn(BN_one(upper_exclusive.get()), "BN_one(flag upper) failed");
        require_bn(BN_lshift(upper_exclusive.get(), upper_exclusive.get(),
                             static_cast<int>(key_len * 8U)),
                   "BN_lshift(flag upper) failed");
    }

    if (BN_cmp(low.get(), upper_exclusive.get()) >= 0) {
        throw std::runtime_error("Invalid sorted-row key interval for flag");
    }

    paillier_my::BigNum range;
    require_bn(BN_sub(range.get(), upper_exclusive.get(), low.get()),
               "BN_sub(flag range) failed");

    // Sample in [row_max, next_row_min) (or [last_max, 2^(8k)) for
    // the final row).  This always exists, even when two adjacent keys are
    // consecutive.  Hence first flag >= key identifies the unique row.
    ByteVector random_material = deterministic_bytes(
        server_seed, "sortpir-flag", row_index, key_len + 16U);
    paillier_my::BigNum random_value = paillier_my::BigNum::from_bytes(
        random_material.data(), random_material.size());
    paillier_my::BigNum offset;
    require_bn(BN_nnmod(offset.get(), random_value.get(), range.get(), ctx.get()),
               "BN_nnmod(flag sample) failed");
    paillier_my::BigNum flag;
    require_bn(BN_add(flag.get(), low.get(), offset.get()),
               "BN_add(flag) failed");
    return flag.to_fixed_bytes(key_len);
}

ByteVector generate_flags(const ByteVector& arranged,
                          const zippir::ZipPIRParameters& params,
                          std::uint64_t N,
                          std::size_t key_len,
                          std::size_t record_len,
                          const std::array<unsigned char, 32>& server_seed) {
    ByteVector flags(static_cast<std::size_t>(params.row_count) * key_len);
    for (std::uint64_t row = 0; row < params.row_count; ++row) {
        const std::uint64_t first = row * params.elements_per_row;
        const std::uint64_t count = std::min<std::uint64_t>(
            params.elements_per_row, N - first);
        if (count == 0) {
            throw std::runtime_error("An allocated SortPIR row has no record");
        }
        const std::uint64_t max_position = count - 1ULL;
        const unsigned char* row_base = arranged.data()
            + static_cast<std::size_t>(row * params.row_bytes);
        const unsigned char* row_max = row_base
            + static_cast<std::size_t>(max_position * record_len);

        const bool has_next = row + 1ULL < params.row_count;
        const unsigned char* next_min = nullptr;
        if (has_next) {
            next_min = arranged.data()
                + static_cast<std::size_t>((row + 1ULL) * params.row_bytes);
        }
        ByteVector flag = sample_upper_flag(
            row_max, next_min, has_next, key_len, server_seed, row);
        std::memcpy(flags.data() + static_cast<std::size_t>(row) * key_len,
                    flag.data(), key_len);
    }
    return flags;
}

std::uint64_t locate_row_by_flags(const ByteVector& flags,
                                  const unsigned char* key,
                                  std::size_t key_len,
                                  std::uint64_t row_count) {
    std::uint64_t left = 0;
    std::uint64_t right = row_count;
    while (left < right) {
        const std::uint64_t middle = left + (right - left) / 2ULL;
        const unsigned char* flag = flags.data()
            + static_cast<std::size_t>(middle) * key_len;
        if (compare_key(flag, key, key_len) < 0) {
            left = middle + 1ULL;
        } else {
            right = middle;
        }
    }
    if (left >= row_count) {
        throw std::runtime_error("The flag hint did not locate a valid row");
    }
    return left;
}

std::uint64_t choose_query_index(const std::array<unsigned char, 32>& client_seed,
                                 std::uint64_t N) {
    const auto digest = derive_digest(client_seed, "sortpir-query-index", N);
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value = (value << 8U) | digest[static_cast<std::size_t>(i)];
    }
    return value % N;
}

void write_big_num(std::ostream& out,
                   const std::string& name,
                   const paillier_my::BigNum& value,
                   std::size_t byte_count) {
    const ByteVector bytes = value.to_fixed_bytes(byte_count);
    write_field(out, name, hex_encode(bytes.data(), bytes.size()));
}

paillier_my::BigNum read_big_num(std::istream& in,
                                 const std::string& name,
                                 std::size_t byte_count) {
    const ByteVector bytes = hex_decode(read_expected_value(in, name));
    if (bytes.size() != byte_count) {
        throw std::runtime_error(name + " has the wrong byte length");
    }
    return paillier_my::BigNum::from_bytes(bytes.data(), bytes.size());
}

void write_common_metadata(std::ostream& out,
                           std::uint64_t N,
                           std::size_t key_len,
                           std::size_t value_len,
                           const zippir::ZipPIRParameters& params,
                           const std::array<unsigned char, 32>& hash) {
    write_field(out, "N", N);
    write_field(out, "KEY_LEN", static_cast<std::uint64_t>(key_len));
    write_field(out, "VALUE_LEN", static_cast<std::uint64_t>(value_len));
    write_field(out, "ROW_COUNT", params.row_count);
    write_field(out, "ROW_BYTES", params.row_bytes);
    write_field(out, "ELEMENTS_PER_ROW", params.elements_per_row);
    write_field(out, "LWE_N", static_cast<std::uint64_t>(params.lwe_n));
    write_field(out, "PAILLIER_BITS", static_cast<std::uint64_t>(params.paillier_bits));
    write_field(out, "PACKED_RESPONSE_COUNT", params.packed_response_count);
    write_field(out, "DB_HASH", digest_hex(hash));
}

void read_and_validate_common_metadata(
    std::istream& in,
    std::uint64_t N,
    std::size_t key_len,
    std::size_t value_len,
    const zippir::ZipPIRParameters& params,
    const std::array<unsigned char, 32>& hash) {
    const std::uint64_t file_N = parse_u64(read_expected_value(in, "N"), "N");
    const std::uint64_t file_key_len = parse_u64(
        read_expected_value(in, "KEY_LEN"), "KEY_LEN");
    const std::uint64_t file_value_len = parse_u64(
        read_expected_value(in, "VALUE_LEN"), "VALUE_LEN");
    const std::uint64_t row_count = parse_u64(
        read_expected_value(in, "ROW_COUNT"), "ROW_COUNT");
    const std::uint64_t row_bytes = parse_u64(
        read_expected_value(in, "ROW_BYTES"), "ROW_BYTES");
    const std::uint64_t elements_per_row = parse_u64(
        read_expected_value(in, "ELEMENTS_PER_ROW"), "ELEMENTS_PER_ROW");
    const std::uint64_t lwe_n = parse_u64(
        read_expected_value(in, "LWE_N"), "LWE_N");
    const std::uint64_t paillier_bits = parse_u64(
        read_expected_value(in, "PAILLIER_BITS"), "PAILLIER_BITS");
    const std::uint64_t packed_count = parse_u64(
        read_expected_value(in, "PACKED_RESPONSE_COUNT"),
        "PACKED_RESPONSE_COUNT");
    const auto stored_hash = parse_digest(read_expected_value(in, "DB_HASH"));

    if (file_N != N || file_key_len != key_len || file_value_len != value_len
        || row_count != params.row_count || row_bytes != params.row_bytes
        || elements_per_row != params.elements_per_row
        || lwe_n != params.lwe_n
        || paillier_bits != static_cast<std::uint64_t>(params.paillier_bits)
        || packed_count != params.packed_response_count
        || stored_hash != hash) {
        throw std::runtime_error("Offline-state metadata does not match the database");
    }
}

void save_client_state(const CasePaths& paths,
                       std::uint64_t N,
                       std::size_t key_len,
                       std::size_t value_len,
                       const zippir::ZipPIRProtocol& protocol,
                       const std::array<unsigned char, 32>& hash,
                       const OfflineSeeds& seeds,
                       const ByteVector& flags) {
    const std::filesystem::path temporary = paths.client_state.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create client offline-state file");
    }
    out << kClientStateMagic << '\n';
    write_common_metadata(out, N, key_len, value_len, protocol.params_, hash);
    write_field(out, "CLIENT_SEED", hex_encode(seeds.client.data(), seeds.client.size()));

    const std::size_t plain_bytes = protocol.paillier_plaintext_bytes();
    const std::size_t cipher_bytes = protocol.paillier_ciphertext_bytes();
    write_big_num(out, "PK_N", protocol.paillier_keys_.public_key.n, plain_bytes);
    write_big_num(out, "PK_N2", protocol.paillier_keys_.public_key.n_squared, cipher_bytes);
    write_big_num(out, "PK_G", protocol.paillier_keys_.public_key.g, plain_bytes);
    write_big_num(out, "SK_LAMBDA", protocol.paillier_keys_.private_key.lambda, plain_bytes);
    write_big_num(out, "SK_MU", protocol.paillier_keys_.private_key.mu, plain_bytes);

    write_field(out, "BECK_PLAINTEXT_COUNT",
                static_cast<std::uint64_t>(protocol.beck_plaintexts_.size()));
    for (std::size_t i = 0; i < protocol.beck_plaintexts_.size(); ++i) {
        write_big_num(out, "BECK_PLAINTEXT_" + std::to_string(i),
                      protocol.beck_plaintexts_[i], plain_bytes);
    }

    write_field(out, "DECRYPTED_HINT_COUNT",
                static_cast<std::uint64_t>(protocol.decrypted_hint_plaintexts_.size()));
    for (std::size_t i = 0; i < protocol.decrypted_hint_plaintexts_.size(); ++i) {
        write_big_num(out, "DECRYPTED_HINT_" + std::to_string(i),
                      protocol.decrypted_hint_plaintexts_[i], plain_bytes);
    }

    if (key_len == 0U) {
        write_field(out, "FLAG_COUNT", static_cast<std::uint64_t>(0));
    } else {
        write_field(out, "FLAG_COUNT", protocol.params_.row_count);
        for (std::uint64_t row = 0; row < protocol.params_.row_count; ++row) {
            const unsigned char* flag = flags.data()
                + static_cast<std::size_t>(row) * key_len;
            write_field(out, "FLAG_" + std::to_string(row),
                        hex_encode(flag, key_len));
        }
    }
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.flush();
    if (!out) {
        throw std::runtime_error("Writing client offline-state failed");
    }
    out.close();
    atomic_replace(temporary, paths.client_state);
}

void save_server_state(const CasePaths& paths,
                       std::uint64_t N,
                       std::size_t key_len,
                       std::size_t value_len,
                       const zippir::ZipPIRProtocol& protocol,
                       const std::array<unsigned char, 32>& hash,
                       const OfflineSeeds& seeds) {
    const std::filesystem::path temporary = paths.server_state.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create server offline-state file");
    }
    out << kServerStateMagic << '\n';
    write_common_metadata(out, N, key_len, value_len, protocol.params_, hash);
    write_field(out, "SERVER_SEED", hex_encode(seeds.server.data(), seeds.server.size()));

    const std::size_t plain_bytes = protocol.paillier_plaintext_bytes();
    const std::size_t cipher_bytes = protocol.paillier_ciphertext_bytes();
    write_big_num(out, "PK_N", protocol.paillier_keys_.public_key.n, plain_bytes);

    write_field(out, "BECK_CIPHERTEXT_COUNT",
                static_cast<std::uint64_t>(protocol.beck_ciphertexts_.size()));
    for (std::size_t i = 0; i < protocol.beck_ciphertexts_.size(); ++i) {
        write_big_num(out, "BECK_CIPHERTEXT_" + std::to_string(i),
                      protocol.beck_ciphertexts_[i], cipher_bytes);
    }

    write_field(out, "COMPRESSED_HINT_COUNT",
                static_cast<std::uint64_t>(protocol.compressed_hint_ciphertexts_.size()));
    for (std::size_t i = 0; i < protocol.compressed_hint_ciphertexts_.size(); ++i) {
        write_big_num(out, "COMPRESSED_HINT_" + std::to_string(i),
                      protocol.compressed_hint_ciphertexts_[i], cipher_bytes);
    }
    write_field(out, "GLOBAL_HINT_CACHE", protocol.global_hint_cache_path().filename().string());
    write_field(out, "RNS_HINT_CACHE", paths.rns_hint.filename().string());
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.flush();
    if (!out) {
        throw std::runtime_error("Writing server offline-state failed");
    }
    out.close();
    atomic_replace(temporary, paths.server_state);
}

void load_client_state(const CasePaths& paths,
                       std::uint64_t N,
                       std::size_t key_len,
                       std::size_t value_len,
                       zippir::ZipPIRProtocol& protocol,
                       const std::array<unsigned char, 32>& hash,
                       OfflineSeeds& seeds,
                       ByteVector& flags) {
    std::ifstream in(paths.client_state, std::ios::binary);
    if (!in || read_line_or_throw(in, "client magic") != kClientStateMagic) {
        throw std::runtime_error("Invalid client offline-state file");
    }
    read_and_validate_common_metadata(
        in, N, key_len, value_len, protocol.params_, hash);
    const ByteVector client_seed = hex_decode(read_expected_value(in, "CLIENT_SEED"));
    if (client_seed.size() != seeds.client.size()) {
        throw std::runtime_error("Client seed has the wrong length");
    }
    std::copy(client_seed.begin(), client_seed.end(), seeds.client.begin());

    const std::size_t plain_bytes = protocol.paillier_plaintext_bytes();
    const std::size_t cipher_bytes = protocol.paillier_ciphertext_bytes();
    protocol.paillier_keys_.public_key.n = read_big_num(in, "PK_N", plain_bytes);
    protocol.paillier_keys_.public_key.n_squared = read_big_num(in, "PK_N2", cipher_bytes);
    protocol.paillier_keys_.public_key.g = read_big_num(in, "PK_G", plain_bytes);
    protocol.paillier_keys_.public_key.modulus_bits = protocol.params_.paillier_bits;
    protocol.paillier_keys_.private_key.lambda = read_big_num(in, "SK_LAMBDA", plain_bytes);
    protocol.paillier_keys_.private_key.mu = read_big_num(in, "SK_MU", plain_bytes);
    protocol.paillier_ready_ = true;

    const std::uint64_t beck_count = parse_u64(
        read_expected_value(in, "BECK_PLAINTEXT_COUNT"),
        "BECK_PLAINTEXT_COUNT");
    if (beck_count != protocol.params_.lwe_n) {
        throw std::runtime_error("Beck plaintext count mismatch");
    }
    protocol.beck_plaintexts_.clear();
    protocol.beck_plaintexts_.reserve(static_cast<std::size_t>(beck_count));
    for (std::uint64_t i = 0; i < beck_count; ++i) {
        protocol.beck_plaintexts_.push_back(read_big_num(
            in, "BECK_PLAINTEXT_" + std::to_string(i), plain_bytes));
    }

    const std::uint64_t hint_count = parse_u64(
        read_expected_value(in, "DECRYPTED_HINT_COUNT"),
        "DECRYPTED_HINT_COUNT");
    if (hint_count != protocol.params_.packed_response_count) {
        throw std::runtime_error("Decrypted hint count mismatch");
    }
    protocol.decrypted_hint_plaintexts_.clear();
    protocol.decrypted_hint_plaintexts_.reserve(static_cast<std::size_t>(hint_count));
    for (std::uint64_t i = 0; i < hint_count; ++i) {
        protocol.decrypted_hint_plaintexts_.push_back(read_big_num(
            in, "DECRYPTED_HINT_" + std::to_string(i), plain_bytes));
    }

    const std::uint64_t flag_count = parse_u64(
        read_expected_value(in, "FLAG_COUNT"), "FLAG_COUNT");
    const std::uint64_t expected_flag_count =
        key_len == 0U ? 0ULL : protocol.params_.row_count;
    if (flag_count != expected_flag_count) {
        throw std::runtime_error("Flag count mismatch");
    }
    flags.resize(static_cast<std::size_t>(flag_count) * key_len);
    for (std::uint64_t row = 0; row < flag_count; ++row) {
        const ByteVector flag = hex_decode(
            read_expected_value(in, "FLAG_" + std::to_string(row)));
        if (flag.size() != key_len) {
            throw std::runtime_error("A flag has the wrong key length");
        }
        std::memcpy(flags.data() + static_cast<std::size_t>(row) * key_len,
                    flag.data(), key_len);
    }
    if (parse_u64(read_expected_value(in, "COMPLETE"), "COMPLETE") != 1ULL) {
        throw std::runtime_error("Client offline-state is incomplete");
    }
}

void load_server_state(const CasePaths& paths,
                       std::uint64_t N,
                       std::size_t key_len,
                       std::size_t value_len,
                       zippir::ZipPIRProtocol& protocol,
                       const std::array<unsigned char, 32>& hash,
                       OfflineSeeds& seeds) {
    std::ifstream in(paths.server_state, std::ios::binary);
    if (!in || read_line_or_throw(in, "server magic") != kServerStateMagic) {
        throw std::runtime_error("Invalid server offline-state file");
    }
    read_and_validate_common_metadata(
        in, N, key_len, value_len, protocol.params_, hash);
    const ByteVector server_seed = hex_decode(read_expected_value(in, "SERVER_SEED"));
    if (server_seed.size() != seeds.server.size()) {
        throw std::runtime_error("Server seed has the wrong length");
    }
    std::copy(server_seed.begin(), server_seed.end(), seeds.server.begin());

    const std::size_t plain_bytes = protocol.paillier_plaintext_bytes();
    const std::size_t cipher_bytes = protocol.paillier_ciphertext_bytes();
    const paillier_my::BigNum server_n = read_big_num(in, "PK_N", plain_bytes);
    if (BN_cmp(server_n.get(), protocol.paillier_keys_.public_key.n.get()) != 0) {
        throw std::runtime_error("Client and server Paillier public keys differ");
    }

    const std::uint64_t beck_count = parse_u64(
        read_expected_value(in, "BECK_CIPHERTEXT_COUNT"),
        "BECK_CIPHERTEXT_COUNT");
    if (beck_count != protocol.params_.lwe_n) {
        throw std::runtime_error("Beck ciphertext count mismatch");
    }
    protocol.beck_ciphertexts_.clear();
    protocol.beck_ciphertexts_.reserve(static_cast<std::size_t>(beck_count));
    for (std::uint64_t i = 0; i < beck_count; ++i) {
        protocol.beck_ciphertexts_.push_back(read_big_num(
            in, "BECK_CIPHERTEXT_" + std::to_string(i), cipher_bytes));
    }

    const std::uint64_t hint_count = parse_u64(
        read_expected_value(in, "COMPRESSED_HINT_COUNT"),
        "COMPRESSED_HINT_COUNT");
    if (hint_count != protocol.params_.packed_response_count) {
        throw std::runtime_error("Compressed hint count mismatch");
    }
    protocol.compressed_hint_ciphertexts_.clear();
    protocol.compressed_hint_ciphertexts_.reserve(static_cast<std::size_t>(hint_count));
    for (std::uint64_t i = 0; i < hint_count; ++i) {
        protocol.compressed_hint_ciphertexts_.push_back(read_big_num(
            in, "COMPRESSED_HINT_" + std::to_string(i), cipher_bytes));
    }

    const std::string global_name = read_expected_value(in, "GLOBAL_HINT_CACHE");
    const std::string rns_name = read_expected_value(in, "RNS_HINT_CACHE");
    if (global_name != protocol.global_hint_cache_path().filename().string()
        || rns_name != paths.rns_hint.filename().string()) {
        throw std::runtime_error("Server offline cache file name mismatch");
    }
    if (parse_u64(read_expected_value(in, "COMPLETE"), "COMPLETE") != 1ULL) {
        throw std::runtime_error("Server offline-state is incomplete");
    }
}

void save_performance(const CasePaths& paths,
                      std::uint64_t N,
                      std::size_t key_len,
                      std::size_t value_len,
                      const zippir::ZipPIRParameters& params,
                      const std::array<unsigned char, 32>& hash,
                      const OfflineMetrics& metrics) {
    // The performance file is the immutable completion marker.  Once it exists,
    // this function is never called again for that test case.
    const std::filesystem::path temporary = paths.performance.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create offline-performance file");
    }
    out << kPerformanceMagic << '\n';
    write_common_metadata(out, N, key_len, value_len, params, hash);
    write_field(out, "OFFLINE_SERVER_MS", round_six(metrics.server_ms));
    write_field(out, "OFFLINE_CLIENT_MS", round_six(metrics.client_ms));
    write_field(out, "OFFLINE_SERVER_TO_CLIENT_KIB",
                round_six(metrics.server_to_client_kib));
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.flush();
    if (!out) {
        throw std::runtime_error("Writing offline-performance file failed");
    }
    out.close();
    atomic_replace(temporary, paths.performance);
}

OfflineMetrics load_performance(const CasePaths& paths,
                                std::uint64_t N,
                                std::size_t key_len,
                                std::size_t value_len,
                                const zippir::ZipPIRParameters& params,
                                const std::array<unsigned char, 32>& hash) {
    std::ifstream in(paths.performance, std::ios::binary);
    if (!in || read_line_or_throw(in, "performance magic") != kPerformanceMagic) {
        throw std::runtime_error("Invalid offline-performance file");
    }
    read_and_validate_common_metadata(
        in, N, key_len, value_len, params, hash);
    OfflineMetrics metrics;
    metrics.server_ms = parse_double(
        read_expected_value(in, "OFFLINE_SERVER_MS"), "OFFLINE_SERVER_MS");
    metrics.client_ms = parse_double(
        read_expected_value(in, "OFFLINE_CLIENT_MS"), "OFFLINE_CLIENT_MS");
    metrics.server_to_client_kib = parse_double(
        read_expected_value(in, "OFFLINE_SERVER_TO_CLIENT_KIB"),
        "OFFLINE_SERVER_TO_CLIENT_KIB");
    if (parse_u64(read_expected_value(in, "COMPLETE"), "COMPLETE") != 1ULL) {
        throw std::runtime_error("Offline-performance file is incomplete");
    }
    return metrics;
}

bool complete_offline_cache_exists(const CasePaths& paths) {
    return std::filesystem::exists(paths.performance);
}

ByteVector find_value_in_row(const ByteVector& recovered_row,
                             const unsigned char* query_key,
                             std::size_t key_len,
                             std::size_t value_len,
                             std::uint64_t elements_per_row,
                             std::uint64_t real_elements_in_row,
                             std::uint64_t& matches) {
    const std::size_t record_len = key_len + value_len;
    if (recovered_row.size() != elements_per_row * record_len) {
        throw std::invalid_argument("Recovered SortPIR row has wrong length");
    }
    ByteVector value;
    matches = 0;
    for (std::uint64_t position = 0;
         position < real_elements_in_row; ++position) {
        const unsigned char* record = recovered_row.data()
            + static_cast<std::size_t>(position) * record_len;
        if (compare_key(record, query_key, key_len) == 0) {
            ++matches;
            value.assign(record + key_len, record + record_len);
        }
    }
    return value;
}

void assign_communication(const zippir::ZipPIRProtocol& protocol,
                          const ByteVector& flags,
                          const OfflineMetrics& offline,
                          std::vector<double>& comm) {
    comm.assign(COMM_COUNT, 0.0);
    const double plain_bytes = static_cast<double>(
        protocol.paillier_plaintext_bytes());
    comm[COMM_OFFLINE_SERVER_TO_CLIENT] = offline.server_to_client_kib;
    comm[COMM_ONLINE_QUERY_CLIENT_TO_SERVER] =
        (static_cast<double>(protocol.params_.lwe_n) * plain_bytes
         + static_cast<double>(protocol.params_.row_count)
             * sizeof(std::uint32_t)) / 1024.0;
    comm[COMM_ONLINE_ANSWER_SERVER_TO_CLIENT] =
        (static_cast<double>(protocol.params_.packed_response_count)
         * plain_bytes) / 1024.0;
    for (double& value : comm) value = round_six(value);

    const double expected_offline =
        (static_cast<double>(flags.size())
         + static_cast<double>(protocol.params_.packed_response_count)
             * protocol.paillier_ciphertext_bytes()) / 1024.0;
    if (std::fabs(expected_offline - offline.server_to_client_kib) > 0.0000015) {
        throw std::runtime_error(
            "Stored offline communication does not match flags and compressed hint");
    }
}


constexpr const char* kValueOnlyDatasetMagic =
    "CGUARD_OPRF_CGUARD_ONLY_U256_F64_DB_V3";

void save_value_only_database(
    const CasePaths& paths,
    std::uint64_t N,
    std::size_t value_len,
    const ByteVector& sorted_values) {
    create_directories_or_throw(paths.directory);
    if (value_len == 0U
        || N > std::numeric_limits<std::size_t>::max() / value_len
        || sorted_values.size() != static_cast<std::size_t>(N) * value_len) {
        throw std::invalid_argument(
            "Value-only database has an invalid byte length");
    }
    const std::filesystem::path temporary = paths.database.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error(
            "Unable to create the CGuard_OPRF value-only database");
    }
    std::vector<char> io_buffer(1U << 20U);
    out.rdbuf()->pubsetbuf(
        io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));
    out << kValueOnlyDatasetMagic << ' ' << N << ' ' << value_len << '\n';
    out.write(reinterpret_cast<const char*>(sorted_values.data()),
              static_cast<std::streamsize>(sorted_values.size()));
    out.flush();
    if (!out) {
        throw std::runtime_error(
            "Writing the CGuard_OPRF value-only database failed");
    }
    out.close();
    atomic_replace(temporary, paths.database);
}

LoadedDatabase load_value_only_database(
    const CasePaths& paths,
    std::uint64_t N,
    std::size_t value_len,
    const ByteVector& expected_sorted_values) {
    if (value_len == 0U
        || N > std::numeric_limits<std::size_t>::max() / value_len
        || expected_sorted_values.size()
            != static_cast<std::size_t>(N) * value_len) {
        throw std::invalid_argument(
            "Expected value-only database has an invalid byte length");
    }

    zippir::ZipPIRParameters params = zippir::ZipPIRParameters::create(
        N, value_len, zippir::kPaillierBits);
    if (params.row_count > std::numeric_limits<std::size_t>::max()
        / params.row_bytes) {
        throw std::overflow_error("Value-only matrix is too large");
    }

    std::ifstream in(paths.database, std::ios::binary);
    if (!in) {
        throw std::runtime_error(
            "Unable to open the CGuard_OPRF value-only database");
    }
    std::vector<char> io_buffer(1U << 20U);
    in.rdbuf()->pubsetbuf(
        io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));

    const std::string header = read_line_or_throw(in, "value-only database header");
    std::istringstream parser(header);
    std::string magic;
    std::uint64_t file_N = 0ULL;
    std::size_t file_value_len = 0U;
    parser >> magic >> file_N >> file_value_len;
    if (magic != kValueOnlyDatasetMagic || file_N != N
        || file_value_len != value_len) {
        throw std::runtime_error(
            "Value-only database header does not match this case");
    }

    ByteVector raw(expected_sorted_values.size());
    if (!in.read(reinterpret_cast<char*>(raw.data()),
                 static_cast<std::streamsize>(raw.size()))) {
        throw std::runtime_error(
            "Value-only database ended before N records were read");
    }
    if (raw != expected_sorted_values) {
        throw std::runtime_error(
            "The saved value-only database differs from the current sorted "
            "fingerprints. Delete this case directory and rebuild it.");
    }

    ByteVector arranged(static_cast<std::size_t>(
        params.row_count * params.row_bytes), 0U);
    for (std::uint64_t index = 0ULL; index < N; ++index) {
        const std::uint64_t row = index / params.elements_per_row;
        const std::uint64_t position = index % params.elements_per_row;
        const std::uint64_t destination = row * params.row_bytes
            + position * static_cast<std::uint64_t>(value_len);
        std::memcpy(
            arranged.data() + static_cast<std::size_t>(destination),
            raw.data() + static_cast<std::size_t>(index) * value_len,
            value_len);
    }

    LoadedDatabase result;
    result.params = params;
    result.hash = zippir::sha256_bytes(arranged);
    result.arranged = std::move(arranged);
    return result;
}

LoadedDatabase ensure_value_only_database(
    const CasePaths& paths,
    std::uint64_t N,
    std::size_t value_len,
    const ByteVector& sorted_values) {
    if (!std::filesystem::exists(paths.database)) {
        std::cout << "Value-only PIR database is absent; saving exactly "
                  << N << " records of " << value_len
                  << " byte(s), without the 8-byte sorting key.\n";
        save_value_only_database(paths, N, value_len, sorted_values);
    }
    return load_value_only_database(
        paths, N, value_len, sorted_values);
}

} // namespace

const char* communication_label(std::size_t index) noexcept {
    static const char* labels[COMM_COUNT] = {
        "offline server -> client",
        "online query client -> server",
        "online answer server -> client"
    };
    return index < COMM_COUNT ? labels[index] : "unknown";
}

const char* timing_label(std::size_t index) noexcept {
    static const char* labels[TIME_COUNT] = {
        "offline server (first-run recorded)",
        "offline client (first-run recorded)",
        "online client query",
        "online server answer",
        "online client recover"
    };
    return index < TIME_COUNT ? labels[index] : "unknown";
}

} // namespace sortpir_zippir

bool simulate_sortPIR_ZipPIR(
    std::uint64_t N,
    std::size_t key_len,
    std::size_t value_len,
    std::vector<double>& comm,
    std::vector<double>& time,
    std::uint64_t forced_row,
    bool cguard_measurement_mode) {
    using namespace sortpir_zippir;

    comm.assign(COMM_COUNT, 0.0);
    time.assign(TIME_COUNT, 0.0);

    try {
        if (N == 0 || key_len == 0 || value_len == 0) {
            throw std::invalid_argument(
                "N, key_len, and value_len must all be positive");
        }
        if (key_len > static_cast<std::size_t>(INT_MAX / 8)) {
            throw std::invalid_argument("key_len is too large for OpenSSL BIGNUM");
        }
        if (key_len > std::numeric_limits<std::size_t>::max() - value_len) {
            throw std::overflow_error("key_len+value_len overflows size_t");
        }

        const std::size_t record_len = key_len + value_len;
        const CasePaths paths = make_case_paths(N, key_len, value_len);
        create_directories_or_throw(paths.directory);

        std::cout << "\n============================================================\n"
                  << "Starting SortPIR over row-query ZipPIR\n"
                  << "N=" << N << ", key_len=" << key_len
                  << " B, value_len=" << value_len << " B\n"
                  << "p=2^8, q=2^32, LWE n=1400, "
                  << "s <- {0,1}^1400\n"
                  << "Database path: " << paths.database.string() << "\n";

        // The database generator is deliberately outside the offline timer.
        ensure_database_exists(paths, N, key_len, value_len);

        const auto load_begin = Clock::now();
        LoadedDatabase loaded = load_sorted_database(
            paths, N, key_len, value_len);
        const double database_io_layout_ms = elapsed_ms(load_begin);

        std::cout << "Sorted matrix layout:\n"
                  << "  DB rows                = " << loaded.params.row_count << "\n"
                  << "  DB columns (bytes)     = " << loaded.params.row_bytes << "\n"
                  << "  records per row        = " << loaded.params.elements_per_row << "\n"
                  << "  bytes per record       = " << record_len << "\n"
                  << "  key bytes              = " << key_len << "\n"
                  << "  value bytes            = " << value_len << "\n"
                  << "  padding bytes          = "
                  << loaded.params.padding_plaintexts << "\n"
                  << "  modulus-switched bits  = " << loaded.params.slot_bits << "\n"
                  << "  packed slots/plaintext = " << loaded.params.packed_slots << "\n"
                  << "  packed responses       = "
                  << loaded.params.packed_response_count << "\n"
                  << "  invariant              = every key||value record stays "
                     "inside one row\n";

        const auto construct_begin = Clock::now();
        std::unique_ptr<zippir::ZipPIRProtocol> protocol(
            new zippir::ZipPIRProtocol(
                loaded.params, std::move(loaded.arranged), loaded.hash,
                paths.directory));
        const double protocol_construct_ms = elapsed_ms(construct_begin);

        OfflineSeeds seeds;
        ByteVector flags;
        OfflineMetrics offline;

        const bool cached = complete_offline_cache_exists(paths);
        if (!cached) {
            std::cout << "No complete offline cache exists. Running the one-time "
                         "offline phase...\n";

            const auto seed_begin = Clock::now();
            random_bytes(seeds.client.data(), seeds.client.size());
            const double client_seed_ms = elapsed_ms(seed_begin);
            const auto server_seed_begin = Clock::now();
            random_bytes(seeds.server.data(), seeds.server.size());
            const double server_seed_ms = elapsed_ms(server_seed_begin);

            const auto flag_begin = Clock::now();
            flags = generate_flags(protocol->db_, protocol->params_, N,
                                   key_len, record_len, seeds.server);
            const double flag_ms = elapsed_ms(flag_begin);
            std::cout << "Generated " << protocol->params_.row_count
                      << " random upper-bound flags; each flag is "
                      << key_len << " B.\n";

            protocol->client_setup();

            std::cout << "Computing H=A*DB in Z_(2^32). Before Paillier "
                         "compression, ZipPIR modulus-switches H from q=2^32 "
                         "to R=2^" << loaded.params.slot_bits
                      << " by right-shifting " << loaded.params.q_to_r_shift
                      << " bits.\n";
            protocol->server_global_hint();
            protocol->server_compressed_hint();
            protocol->client_decrypt_hint();

            const auto server_save_begin = Clock::now();
            protocol->save_rns_hint_cache(paths.rns_hint);
            save_server_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds);
            const double server_save_ms = elapsed_ms(server_save_begin);

            const auto client_save_begin = Clock::now();
            save_client_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds, flags);
            const double client_save_ms = elapsed_ms(client_save_begin);

            offline.server_to_client_kib =
                (static_cast<double>(flags.size())
                 + static_cast<double>(
                     protocol->compressed_hint_ciphertexts_.size())
                     * protocol->paillier_ciphertext_bytes()) / 1024.0;
            offline.server_ms = database_io_layout_ms + protocol_construct_ms
                + server_seed_ms + flag_ms + protocol->global_hint_ms()
                + protocol->compressed_hint_ms() + server_save_ms;
            offline.client_ms = client_seed_ms + protocol->client_setup_ms()
                + protocol->hint_decrypt_ms() + client_save_ms;

            // Save the immutable performance record last.  Its existence is
            // the completion marker used by all later simulations.
            save_performance(paths, N, key_len, value_len,
                             protocol->params_, loaded.hash, offline);

            std::cout << "One-time offline results saved without future "
                         "modification:\n"
                      << "  client state : " << paths.client_state.string() << "\n"
                      << "  server state : " << paths.server_state.string() << "\n"
                      << "  RNS hint     : " << paths.rns_hint.string() << "\n"
                      << "  performance  : " << paths.performance.string() << "\n";
        } else {
            std::cout << "Complete offline cache found. Loading it; Paillier key "
                         "generation, H generation, and compressed-hint generation "
                         "will not be repeated.\n";
            const auto cache_load_begin = Clock::now();
            load_client_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds, flags);
            load_server_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds);
            if (!protocol->load_global_hint_cache()) {
                throw std::runtime_error(
                    "The immutable offline record exists but the packed H cache "
                    "is missing or invalid");
            }
            protocol->ensure_rns_context();
            if (!protocol->load_rns_hint_cache(paths.rns_hint)) {
                throw std::runtime_error(
                    "The fast RNS-hint cache is missing or incompatible");
            }
            offline = load_performance(paths, N, key_len, value_len,
                                       protocol->params_, loaded.hash);
            std::cout << "Current offline-cache loading wall time (not substituted "
                         "for the saved first-run timing) = "
                      << std::fixed << std::setprecision(6)
                      << elapsed_ms(cache_load_begin) << " ms\n";
        }

        // The online path is pure C++/AVX2.  Python/NumPy is only imported
        // when the one-time H=A*DB cache is absent.
        protocol->ensure_rns_context();
        if (protocol->hint_rns_.empty()) {
            throw std::runtime_error("Fast RNS hint is not loaded");
        }

        assign_communication(*protocol, flags, offline, comm);
        time[TIME_OFFLINE_SERVER] = round_six(offline.server_ms);
        time[TIME_OFFLINE_CLIENT] = round_six(offline.client_ms);

        const bool use_forced_row = forced_row != UINT64_MAX;
        if (use_forced_row && forced_row >= protocol->params_.row_count) {
            throw std::out_of_range("forced_row exceeds the cached row count");
        }
        const std::uint64_t chosen_index = choose_query_index(seeds.client, N);
        const std::uint64_t expected_row = use_forced_row
            ? forced_row
            : chosen_index / protocol->params_.elements_per_row;
        const std::uint64_t sorted_index = use_forced_row
            ? expected_row * protocol->params_.elements_per_row
            : chosen_index;
        const std::uint64_t position_in_row =
            sorted_index % protocol->params_.elements_per_row;
        const std::size_t record_offset = static_cast<std::size_t>(
            expected_row * protocol->params_.row_bytes
            + position_in_row * record_len);
        ByteVector query_key(key_len);
        ByteVector expected_value(value_len);
        std::memcpy(query_key.data(),
                    protocol->db_.data() + record_offset, key_len);
        std::memcpy(expected_value.data(),
                    protocol->db_.data() + record_offset + key_len,
                    value_len);

        std::cout << "Online query selects an existing sorted key:\n"
                  << "  sorted record index = " << sorted_index << "\n"
                  << "  expected row        = " << expected_row << "\n"
                  << "  position in row     = " << position_in_row << "\n";

        const auto query_begin = Clock::now();
        const std::uint64_t selected_row = cguard_measurement_mode
            ? expected_row
            : locate_row_by_flags(
                flags, query_key.data(), key_len,
                protocol->params_.row_count);
        zippir::ZipPIRQuery query = protocol->client_query_row(selected_row);
        time[TIME_ONLINE_CLIENT_QUERY] = round_six(elapsed_ms(query_begin));

        std::cout << "Flag lookup selected row " << selected_row
                  << "; expected row is " << expected_row << ".\n"
                  << "Online server calculation:\n"
                  << "  qu: 1 x " << protocol->params_.row_count << "\n"
                  << "  DB: " << protocol->params_.row_count << " x "
                  << protocol->params_.row_bytes << "\n"
                  << "  first product: qu*DB\n"
                  << "  second product: packed H*offset using AVX2 RNS/Garner\n"
                  << "  answer: qu*DB + H*offset in the Paillier plaintext space\n";

        const auto answer_begin = Clock::now();
        zippir::ZipPIRServerResponse response =
            protocol->server_answer(query);
        time[TIME_ONLINE_SERVER_ANSWER] = round_six(elapsed_ms(answer_begin));

        const auto recover_begin = Clock::now();
        ByteVector recovered_row = protocol->client_extract_full_row(response);
        std::uint64_t key_matches = 0;
        ByteVector recovered_value;
        if (!cguard_measurement_mode) {
            const std::uint64_t first_record =
                selected_row * protocol->params_.elements_per_row;
            const std::uint64_t real_elements_in_row = std::min<std::uint64_t>(
                protocol->params_.elements_per_row, N - first_record);
            recovered_value = find_value_in_row(
                recovered_row, query_key.data(), key_len, value_len,
                protocol->params_.elements_per_row, real_elements_in_row,
                key_matches);
        }
        time[TIME_ONLINE_CLIENT_RECOVER] =
            round_six(elapsed_ms(recover_begin));

        // Correctness-only work is outside the measured recovery interval.
        const unsigned char* expected_row_pointer = protocol->db_.data()
            + static_cast<std::size_t>(
                expected_row * protocol->params_.row_bytes);
        std::uint64_t row_mismatches = 0;
        for (std::size_t i = 0; i < recovered_row.size(); ++i) {
            if (recovered_row[i] != expected_row_pointer[i]) {
                ++row_mismatches;
            }
        }
        if (cguard_measurement_mode) {
            const std::uint64_t first_record =
                selected_row * protocol->params_.elements_per_row;
            const std::uint64_t real_elements_in_row = std::min<std::uint64_t>(
                protocol->params_.elements_per_row, N - first_record);
            recovered_value = find_value_in_row(
                recovered_row, query_key.data(), key_len, value_len,
                protocol->params_.elements_per_row, real_elements_in_row,
                key_matches);
        }
        const bool value_matches = recovered_value == expected_value;
        const bool correct = selected_row == expected_row
            && row_mismatches == 0ULL
            && key_matches == 1ULL
            && value_matches;

        std::cout << "\nCorrectness verification:\n"
                  << "  flag row match        = "
                  << (selected_row == expected_row ? "PASS" : "FAIL") << "\n"
                  << "  full row bytes checked= " << recovered_row.size() << "\n"
                  << "  full row mismatches   = " << row_mismatches << "\n"
                  << "  local key matches     = " << key_matches << "\n"
                  << "  recovered value       = "
                  << (value_matches ? "PASS" : "FAIL") << "\n"
                  << "  overall correctness   = "
                  << (correct ? "PASS" : "FAIL") << "\n"
                  << "\nRecorded metrics (six decimal places):\n"
                  << "  offline server time            = "
                  << time[TIME_OFFLINE_SERVER] << " ms\n"
                  << "  offline client time            = "
                  << time[TIME_OFFLINE_CLIENT] << " ms\n"
                  << "  offline server->client         = "
                  << comm[COMM_OFFLINE_SERVER_TO_CLIENT] << " KiB\n"
                  << "  online query client->server    = "
                  << comm[COMM_ONLINE_QUERY_CLIENT_TO_SERVER] << " KiB\n"
                  << "  online answer server->client   = "
                  << comm[COMM_ONLINE_ANSWER_SERVER_TO_CLIENT] << " KiB\n"
                  << "  online client query time       = "
                  << time[TIME_ONLINE_CLIENT_QUERY] << " ms\n"
                  << "  online server answer time      = "
                  << time[TIME_ONLINE_SERVER_ANSWER] << " ms\n"
                  << "  online client recover time     = "
                  << time[TIME_ONLINE_CLIENT_RECOVER] << " ms\n"
                  << "============================================================\n";
        return correct;
    } catch (const std::exception& error) {
        std::cerr << "SortPIR-ZipPIR simulation failed: "
                  << error.what() << '\n';
        return false;
    }
}

bool simulate_value_only_ZipPIR(
    std::uint64_t N,
    std::size_t value_len,
    const std::vector<unsigned char>& sorted_values,
    std::uint64_t selected_row,
    const unsigned char* query_value,
    std::vector<double>& comm,
    std::vector<double>& time,
    bool& reported_leaked) {
    using namespace sortpir_zippir;

    comm.assign(COMM_COUNT, 0.0);
    time.assign(TIME_COUNT, 0.0);
    reported_leaked = false;

    try {
        if (N == 0ULL || value_len == 0U || query_value == nullptr) {
            throw std::invalid_argument(
                "N, value_len, and query_value must be valid");
        }
        if (N > std::numeric_limits<std::size_t>::max() / value_len
            || sorted_values.size()
                != static_cast<std::size_t>(N) * value_len) {
            throw std::invalid_argument(
                "sorted_values must contain exactly N value-only records");
        }

        constexpr std::size_t key_len = 0U;
        const CasePaths paths = make_value_only_case_paths(N, value_len);
        create_directories_or_throw(paths.directory);

        std::cout << "\n------------------------------------------------------------\n"
                  << "Starting value-only row-query ZipPIR\n"
                  << "N=" << N << ", record bytes=" << value_len << "\n"
                  << "The 8-byte sorting hash is NOT stored in the PIR DB.\n"
                  << "PIR directory: " << paths.directory.string() << "\n";

        const auto load_begin = Clock::now();
        LoadedDatabase loaded = ensure_value_only_database(
            paths, N, value_len, sorted_values);
        const double database_io_layout_ms = elapsed_ms(load_begin);

        if (selected_row >= loaded.params.row_count) {
            throw std::out_of_range(
                "selected_row exceeds the value-only ZipPIR row count");
        }

        std::cout << "Value-only matrix layout:\n"
                  << "  DB rows                = " << loaded.params.row_count << "\n"
                  << "  DB columns (bytes)     = " << loaded.params.row_bytes << "\n"
                  << "  records per row        = "
                  << loaded.params.elements_per_row << "\n"
                  << "  bytes per record       = " << value_len << "\n"
                  << "  stored sorting-key bytes= 0\n"
                  << "  padding bytes          = "
                  << loaded.params.padding_plaintexts << "\n"
                  << "  packed responses       = "
                  << loaded.params.packed_response_count << "\n";

        const auto construct_begin = Clock::now();
        std::unique_ptr<zippir::ZipPIRProtocol> protocol(
            new zippir::ZipPIRProtocol(
                loaded.params, std::move(loaded.arranged), loaded.hash,
                paths.directory));
        const double protocol_construct_ms = elapsed_ms(construct_begin);

        OfflineSeeds seeds{};
        ByteVector no_flags;
        OfflineMetrics offline;

        if (!complete_offline_cache_exists(paths)) {
            std::cout << "No complete value-only offline cache. Running the "
                         "one-time ZipPIR preprocessing...\n";

            protocol->client_setup();
            protocol->server_global_hint();
            protocol->server_compressed_hint();
            protocol->client_decrypt_hint();

            const auto server_save_begin = Clock::now();
            protocol->save_rns_hint_cache(paths.rns_hint);
            save_server_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds);
            const double server_save_ms = elapsed_ms(server_save_begin);

            const auto client_save_begin = Clock::now();
            save_client_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds, no_flags);
            const double client_save_ms = elapsed_ms(client_save_begin);

            offline.server_to_client_kib =
                (static_cast<double>(
                    protocol->compressed_hint_ciphertexts_.size())
                 * protocol->paillier_ciphertext_bytes()) / 1024.0;
            offline.server_ms = database_io_layout_ms + protocol_construct_ms
                + protocol->global_hint_ms()
                + protocol->compressed_hint_ms() + server_save_ms;
            offline.client_ms = protocol->client_setup_ms()
                + protocol->hint_decrypt_ms() + client_save_ms;

            save_performance(paths, N, key_len, value_len,
                             protocol->params_, loaded.hash, offline);
        } else {
            std::cout << "Complete value-only offline cache found; loading it.\n";
            const auto cache_load_begin = Clock::now();
            load_client_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds, no_flags);
            load_server_state(paths, N, key_len, value_len,
                              *protocol, loaded.hash, seeds);
            if (!protocol->load_global_hint_cache()) {
                throw std::runtime_error(
                    "The packed global Hint cache is missing or invalid");
            }
            protocol->ensure_rns_context();
            if (!protocol->load_rns_hint_cache(paths.rns_hint)) {
                throw std::runtime_error(
                    "The value-only RNS Hint cache is missing or invalid");
            }
            offline = load_performance(paths, N, key_len, value_len,
                                       protocol->params_, loaded.hash);
            std::cout << "Current cache loading wall time (excluded from saved "
                         "first-run timing) = "
                      << std::fixed << std::setprecision(6)
                      << elapsed_ms(cache_load_begin) << " ms\n";
        }

        protocol->ensure_rns_context();
        if (protocol->hint_rns_.empty()) {
            throw std::runtime_error("Fast RNS Hint is not loaded");
        }

        assign_communication(*protocol, no_flags, offline, comm);
        time[TIME_OFFLINE_SERVER] = round_six(offline.server_ms);
        time[TIME_OFFLINE_CLIENT] = round_six(offline.client_ms);

        const auto query_begin = Clock::now();
        zippir::ZipPIRQuery query =
            protocol->client_query_row(selected_row);
        time[TIME_ONLINE_CLIENT_QUERY] =
            round_six(elapsed_ms(query_begin));

        const auto answer_begin = Clock::now();
        zippir::ZipPIRServerResponse response =
            protocol->server_answer(query);
        time[TIME_ONLINE_SERVER_ANSWER] =
            round_six(elapsed_ms(answer_begin));

        const auto recover_begin = Clock::now();
        ByteVector recovered_row =
            protocol->client_extract_full_row(response);
        const std::uint64_t first_record =
            selected_row * protocol->params_.elements_per_row;
        const std::uint64_t real_elements_in_row =
            std::min<std::uint64_t>(
                protocol->params_.elements_per_row, N - first_record);
        for (std::uint64_t position = 0ULL;
             position < real_elements_in_row; ++position) {
            const unsigned char* candidate = recovered_row.data()
                + static_cast<std::size_t>(position) * value_len;
            if (std::memcmp(candidate, query_value, value_len) == 0) {
                reported_leaked = true;
                break;
            }
        }
        time[TIME_ONLINE_CLIENT_RECOVER] =
            round_six(elapsed_ms(recover_begin));

        // Correctness-only full-row comparison is intentionally outside the
        // measured recovery interval.
        const unsigned char* expected_row = protocol->db_.data()
            + static_cast<std::size_t>(
                selected_row * protocol->params_.row_bytes);
        std::uint64_t row_mismatches = 0ULL;
        for (std::size_t i = 0U; i < recovered_row.size(); ++i) {
            if (recovered_row[i] != expected_row[i]) {
                ++row_mismatches;
            }
        }
        const bool correct = row_mismatches == 0ULL;

        std::cout << "Value-only correctness verification:\n"
                  << "  selected row            = " << selected_row << "\n"
                  << "  recovered row bytes     = "
                  << recovered_row.size() << "\n"
                  << "  full-row mismatches     = " << row_mismatches << "\n"
                  << "  local fingerprint result= "
                  << (reported_leaked ? "LEAKED" : "NOT LEAKED") << "\n"
                  << "  ZipPIR correctness      = "
                  << (correct ? "PASS" : "FAIL") << "\n"
                  << "------------------------------------------------------------\n";
        return correct;
    } catch (const std::exception& error) {
        std::cerr << "Value-only ZipPIR simulation failed: "
                  << error.what() << '\n';
        return false;
    }
}

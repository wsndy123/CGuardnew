#include "KPIR_index.h"

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <openssl/evp.h>
#include <openssl/rand.h>

namespace kpir_index {
namespace {

using Clock = std::chrono::steady_clock;
using ByteVector = std::vector<unsigned char>;

constexpr const char* kDatasetMagic =
    "KPIR_INDEX_DATABASE_V1";
constexpr const char* kServerStateMagic =
    "KPIR_INDEX_SERVER_EPS4_ZQ_N1024_F64_MT_V2";
constexpr const char* kClientStateMagic =
    "KPIR_INDEX_CLIENT_EPS4_ZQ_N1024_F64_MT_V2";
constexpr const char* kPerformanceMagic =
    "KPIR_INDEX_PERFORMANCE_EPS4_ZQ_N1024_F64_MT_V2";
constexpr std::array<char, 16> kArrangedMagic = {
    'K','P','I','R','A','F','6','4','M','T','E','P','S','4','0','2'
};
constexpr std::array<char, 16> kHintMagic = {
    'K','P','I','R','H','F','6','4','M','T','E','P','S','4','0','2'
};
constexpr std::array<char, 16> kMappingMagic = {
    'K','P','I','R','M','F','6','4','M','T','E','P','S','4','0','2'
};
constexpr std::uint32_t kDelta = 1U << 24;
constexpr std::uint32_t kHalfDelta = 1U << 23;
constexpr std::uint64_t kRepeatedRecordsPerRow =
    2ULL * static_cast<std::uint64_t>(kApproximationError);

struct Layout {
    std::uint64_t N = 0;
    std::size_t key_len = 0;
    std::size_t value_len = 0;
    std::size_t record_len = 0;
    std::uint64_t elements_per_row = 0;
    std::uint64_t row_count = 0;
    std::uint64_t row_bytes = 0;
    std::uint64_t padded_records = 0;
    std::uint64_t padding_bytes = 0;
};

struct CasePaths {
    std::filesystem::path directory;
    std::filesystem::path database;
    std::filesystem::path arranged_cache;
    std::filesystem::path hint_cache;
    std::filesystem::path mapping_cache;
    std::filesystem::path server_state;
    std::filesystem::path client_state;
    std::filesystem::path performance;
};

struct DatasetStamp {
    std::uint64_t file_size = 0;
    std::int64_t modified_count = 0;
};

struct OfflineMetrics {
    double server_ms = 0.0;
    double client_ms = 0.0;
    double server_to_client_kib = 0.0;
};

struct OfflineSeeds {
    std::array<unsigned char, 32> server{};
    std::array<unsigned char, 32> client{};
};

struct PLASegment {
    std::uint64_t start_key = 0;
    std::uint64_t start_index = 0;
    double slope = 0.0;
};

struct ApproximateMap {
    std::vector<PLASegment> segments;
};

struct OfflineData {
    Layout layout;
    ByteVector arranged;
    std::vector<std::uint32_t> public_a;
    std::vector<std::uint32_t> hint_h;
    ApproximateMap mapping;
    OfflineSeeds seeds;
};

struct QueryState {
    std::vector<std::uint32_t> query;
    std::vector<std::uint32_t> secret;
    std::uint64_t selected_row = 0;
};

class PyObjectHolder {
public:
    PyObjectHolder() noexcept = default;
    explicit PyObjectHolder(PyObject* value) noexcept : value_(value) {}
    ~PyObjectHolder() { Py_XDECREF(value_); }

    PyObjectHolder(const PyObjectHolder&) = delete;
    PyObjectHolder& operator=(const PyObjectHolder&) = delete;

    PyObjectHolder(PyObjectHolder&& other) noexcept : value_(other.value_) {
        other.value_ = nullptr;
    }
    PyObjectHolder& operator=(PyObjectHolder&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(value_);
            value_ = other.value_;
            other.value_ = nullptr;
        }
        return *this;
    }

    PyObject* get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ != nullptr; }

private:
    PyObject* value_ = nullptr;
};

class EVPContext {
public:
    EVPContext() : ctx_(EVP_CIPHER_CTX_new()) {
        if (ctx_ == nullptr) {
            throw std::runtime_error("EVP_CIPHER_CTX_new failed");
        }
    }
    ~EVPContext() { EVP_CIPHER_CTX_free(ctx_); }
    EVPContext(const EVPContext&) = delete;
    EVPContext& operator=(const EVPContext&) = delete;
    EVP_CIPHER_CTX* get() noexcept { return ctx_; }
private:
    EVP_CIPHER_CTX* ctx_ = nullptr;
};

class EVPMDContext {
public:
    EVPMDContext() : ctx_(EVP_MD_CTX_new()) {
        if (ctx_ == nullptr) {
            throw std::runtime_error("EVP_MD_CTX_new failed");
        }
    }
    ~EVPMDContext() { EVP_MD_CTX_free(ctx_); }
    EVPMDContext(const EVPMDContext&) = delete;
    EVPMDContext& operator=(const EVPMDContext&) = delete;
    EVP_MD_CTX* get() noexcept { return ctx_; }
private:
    EVP_MD_CTX* ctx_ = nullptr;
};

double elapsed_ms(const Clock::time_point& begin) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - begin).count();
}

double round_six(double value) {
    return std::round(value * 1000000.0) / 1000000.0;
}

void require_true(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void random_bytes(unsigned char* output, std::size_t count) {
    constexpr std::size_t kChunk = 1U << 20;
    std::size_t offset = 0;
    while (offset < count) {
        const std::size_t take = std::min(kChunk, count - offset);
        if (RAND_bytes(output + offset, static_cast<int>(take)) != 1) {
            throw std::runtime_error("OpenSSL RAND_bytes failed");
        }
        offset += take;
    }
}

std::filesystem::path root_directory() {
#ifdef _WIN32
    return std::filesystem::path(
        "C:\\Users\\DELL\\Desktop\\code\\data\\KPIR_index_data");
#else
    return std::filesystem::path("/tmp/KPIR_index_data");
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

    std::ostringstream database_name;
    database_name << "KPIR_index_"
                  << key_len << '_' << value_len << ".txt";
    paths.database = paths.directory / database_name.str();
    paths.arranged_cache = paths.directory /
        "KPIR_index_arranged_eps4_zq_n1024_f64_mt_v2.bin";
    paths.hint_cache = paths.directory /
        "KPIR_index_full_hint_eps4_zq_n1024_f64_mt_v2.bin";
    paths.mapping_cache = paths.directory /
        "KPIR_index_pla_mapping_eps4_f64_mt_v2.bin";
    paths.server_state = paths.directory /
        "KPIR_index_server_offline_eps4_zq_n1024_f64_mt_v2.txt";
    paths.client_state = paths.directory /
        "KPIR_index_client_offline_eps4_zq_n1024_f64_mt_v2.txt";
    paths.performance = paths.directory /
        "KPIR_index_offline_performance_eps4_zq_n1024_f64_mt_v2.txt";
    return paths;
}

void create_directories_or_throw(const std::filesystem::path& directory) {
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to create KPIR_index directory: " + ec.message());
    }
}

bool is_power_of_two(std::uint64_t value) noexcept {
    return value != 0 && (value & (value - 1ULL)) == 0;
}

Layout choose_layout(std::uint64_t N,
                     std::size_t key_len,
                     std::size_t value_len) {
    if (N == 0 || key_len == 0 || value_len == 0) {
        throw std::invalid_argument(
            "N, key_len, and value_len must all be positive");
    }
    if (key_len > 8U) {
        throw std::invalid_argument(
            "This implementation supports key_len in [1,8] bytes");
    }
    if (key_len > std::numeric_limits<std::size_t>::max() - value_len) {
        throw std::overflow_error("key_len + value_len overflows size_t");
    }

    Layout layout;
    layout.N = N;
    layout.key_len = key_len;
    layout.value_len = value_len;
    layout.record_len = key_len + value_len;

    // Choose c so ceil(N/c) rows and (c+2*epsilon)*record_len columns
    // are as close to square as possible.
    const long double repeated =
        static_cast<long double>(kRepeatedRecordsPerRow);
    const long double record_bytes =
        static_cast<long double>(layout.record_len);
    const long double discriminant = repeated * repeated
        + 4.0L * static_cast<long double>(N) / record_bytes;
    const long double ideal = std::max<long double>(
        1.0L, (-repeated + std::sqrt(discriminant)) / 2.0L);
    const std::uint64_t center = std::max<std::uint64_t>(
        1ULL, static_cast<std::uint64_t>(ideal));

    long double best_score = std::numeric_limits<long double>::infinity();
    std::uint64_t best_elements = 1;
    std::uint64_t best_rows = N;
    std::uint64_t best_columns =
        (1ULL + kRepeatedRecordsPerRow) * layout.record_len;

    const std::uint64_t begin = center > 128ULL ? center - 128ULL : 1ULL;
    const std::uint64_t end = center + 128ULL;
    for (std::uint64_t elements = begin; elements <= end; ++elements) {
        const std::uint64_t rows = (N + elements - 1ULL) / elements;
        const std::uint64_t encoded_elements =
            elements + kRepeatedRecordsPerRow;
        if (encoded_elements > std::numeric_limits<std::uint64_t>::max()
                / layout.record_len) {
            continue;
        }
        const std::uint64_t columns = encoded_elements
            * static_cast<std::uint64_t>(layout.record_len);
        const long double ratio = static_cast<long double>(rows)
            / static_cast<long double>(columns);
        const long double aspect_penalty = std::fabs(std::log(ratio));
        const std::uint64_t padded = rows * elements - N;
        const long double padding_penalty = static_cast<long double>(padded)
            / static_cast<long double>(N) * 1.0e-6L;
        const long double score = aspect_penalty + padding_penalty;
        if (score < best_score) {
            best_score = score;
            best_elements = elements;
            best_rows = rows;
            best_columns = columns;
        }
    }

    layout.elements_per_row = best_elements;
    layout.row_count = best_rows;
    layout.row_bytes = best_columns;
    layout.padded_records = best_rows * best_elements;
    layout.padding_bytes =
        (layout.padded_records - N) * layout.record_len;
    return layout;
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

void write_double(std::ostream& out, double value) {
    static_assert(sizeof(double) == sizeof(std::uint64_t),
                  "This implementation requires 64-bit IEEE double");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u64(out, bits);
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

bool read_double(std::istream& in, double& value) {
    std::uint64_t bits = 0;
    if (!read_u64(in, bits)) {
        return false;
    }
    std::memcpy(&value, &bits, sizeof(value));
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

std::pair<std::string, std::string> split_field(const std::string& line) {
    const std::size_t position = line.find('=');
    if (position == std::string::npos) {
        throw std::runtime_error("Malformed metadata line: " + line);
    }
    return {line.substr(0, position), line.substr(position + 1U)};
}

std::string read_field(std::istream& in, const std::string& expected_name) {
    const auto field = split_field(
        read_line_or_throw(in, expected_name.c_str()));
    if (field.first != expected_name) {
        throw std::runtime_error(
            "Expected field " + expected_name + " but read " + field.first);
    }
    return field.second;
}

void write_field(std::ostream& out,
                 const std::string& name,
                 const std::string& value) {
    out << name << '=' << value << '\n';
}

void write_field(std::ostream& out,
                 const std::string& name,
                 std::uint64_t value) {
    out << name << '=' << value << '\n';
}

void write_field_signed(std::ostream& out,
                        const std::string& name,
                        std::int64_t value) {
    out << name << '=' << value << '\n';
}

void write_field(std::ostream& out,
                 const std::string& name,
                 double value) {
    out << name << '=' << std::fixed << std::setprecision(6)
        << value << '\n';
}

std::uint64_t parse_u64(const std::string& text,
                        const char* field_name) {
    std::size_t used = 0;
    const unsigned long long value = std::stoull(text, &used, 10);
    if (used != text.size()) {
        throw std::runtime_error(
            std::string("Invalid integer field: ") + field_name);
    }
    return static_cast<std::uint64_t>(value);
}

std::int64_t parse_i64(const std::string& text,
                       const char* field_name) {
    std::size_t used = 0;
    const long long value = std::stoll(text, &used, 10);
    if (used != text.size()) {
        throw std::runtime_error(
            std::string("Invalid signed integer field: ") + field_name);
    }
    return static_cast<std::int64_t>(value);
}

double parse_double(const std::string& text,
                    const char* field_name) {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) {
        throw std::runtime_error(
            std::string("Invalid floating field: ") + field_name);
    }
    return value;
}

std::string hex_encode(const unsigned char* data, std::size_t size) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string output(size * 2U, '0');
    for (std::size_t i = 0; i < size; ++i) {
        output[2U * i] = kHex[data[i] >> 4U];
        output[2U * i + 1U] = kHex[data[i] & 0x0FU];
    }
    return output;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

ByteVector hex_decode(const std::string& text) {
    if ((text.size() & 1U) != 0U) {
        throw std::runtime_error("Odd-length hexadecimal field");
    }
    ByteVector output(text.size() / 2U);
    for (std::size_t i = 0; i < output.size(); ++i) {
        const int high = hex_nibble(text[2U * i]);
        const int low = hex_nibble(text[2U * i + 1U]);
        if (high < 0 || low < 0) {
            throw std::runtime_error("Invalid hexadecimal field");
        }
        output[i] = static_cast<unsigned char>((high << 4) | low);
    }
    return output;
}

void atomic_replace(const std::filesystem::path& temporary,
                    const std::filesystem::path& final_path) {
    std::error_code ec;
    std::filesystem::remove(final_path, ec);
    ec.clear();
    std::filesystem::rename(temporary, final_path, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to finalize cache file: " + ec.message());
    }
}

DatasetStamp dataset_stamp(const std::filesystem::path& path) {
    DatasetStamp stamp;
    std::error_code ec;
    stamp.file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to read database file size: " + ec.message());
    }
    const auto modified = std::filesystem::last_write_time(path, ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to read database modification time: " + ec.message());
    }
    stamp.modified_count = static_cast<std::int64_t>(
        modified.time_since_epoch().count());
    return stamp;
}

std::uint64_t key_mask(std::size_t key_len) {
    if (key_len == 8U) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return (1ULL << static_cast<unsigned>(key_len * 8U)) - 1ULL;
}

std::uint64_t load_key_be(const unsigned char* key,
                          std::size_t key_len) noexcept {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < key_len; ++i) {
        value = (value << 8U) | key[i];
    }
    return value;
}

void store_key_be(std::uint64_t value,
                  std::size_t key_len,
                  unsigned char* output) noexcept {
    for (std::size_t i = 0; i < key_len; ++i) {
        const std::size_t shift = (key_len - 1U - i) * 8U;
        output[i] = static_cast<unsigned char>((value >> shift) & 0xFFU);
    }
}

std::array<unsigned char, 32> derive_digest(
    const std::array<unsigned char, 32>& seed,
    const char* label,
    std::uint64_t number) {
    EVPMDContext context;
    if (EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1
        || EVP_DigestUpdate(context.get(), seed.data(), seed.size()) != 1
        || EVP_DigestUpdate(context.get(), label, std::strlen(label)) != 1
        || EVP_DigestUpdate(context.get(), &number, sizeof(number)) != 1) {
        throw std::runtime_error("SHA-256 derivation failed");
    }
    std::array<unsigned char, 32> digest{};
    unsigned int digest_size = 0;
    if (EVP_DigestFinal_ex(
            context.get(), digest.data(), &digest_size) != 1
        || digest_size != digest.size()) {
        throw std::runtime_error("SHA-256 derivation finalization failed");
    }
    return digest;
}

void generate_database_file(const CasePaths& paths,
                            std::uint64_t N,
                            std::size_t key_len,
                            std::size_t value_len) {
    create_directories_or_throw(paths.directory);
    if (key_len == 0U || key_len > 8U) {
        throw std::invalid_argument("key_len must be in [1,8]");
    }
    const std::uint64_t capacity = key_len == 8U
        ? std::numeric_limits<std::uint64_t>::max()
        : (1ULL << static_cast<unsigned>(key_len * 8U));
    if (key_len < 8U && N > capacity) {
        throw std::invalid_argument("N exceeds the selected key space");
    }
    if (N > static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t))) {
        throw std::overflow_error("The key vector is too large");
    }

    std::cout << "Database file does not exist. Generating " << N
              << " random key/value records and saving them...\n";

    std::vector<std::uint64_t> keys(static_cast<std::size_t>(N));
    const std::uint64_t mask = key_mask(key_len);
    for (;;) {
        random_bytes(reinterpret_cast<unsigned char*>(keys.data()),
                     keys.size() * sizeof(std::uint64_t));
        if (key_len < 8U) {
            for (std::uint64_t& key : keys) {
                key &= mask;
            }
        }
        std::sort(keys.begin(), keys.end());
        if (std::adjacent_find(keys.begin(), keys.end()) == keys.end()) {
            break;
        }
        std::cout << "  A duplicate random key was found; regenerating keys...\n";
    }

    std::array<unsigned char, 32> shuffle_seed{};
    random_bytes(shuffle_seed.data(), shuffle_seed.size());
    std::array<std::uint32_t, 8> shuffle_words{};
    std::memcpy(shuffle_words.data(), shuffle_seed.data(), shuffle_seed.size());
    std::seed_seq seed_sequence(
        shuffle_words.begin(), shuffle_words.end());
    std::mt19937_64 shuffle_engine(seed_sequence);
    std::shuffle(keys.begin(), keys.end(), shuffle_engine);

    const std::size_t record_len = key_len + value_len;
    const std::filesystem::path temporary = paths.database.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create database file");
    }
    out << kDatasetMagic << '\n';
    write_field(out, "N", N);
    write_field(out, "KEY_LEN", static_cast<std::uint64_t>(key_len));
    write_field(out, "VALUE_LEN", static_cast<std::uint64_t>(value_len));
    write_field(out, "RECORD_LEN", static_cast<std::uint64_t>(record_len));
    write_field(out, "BINARY_BYTES", N * record_len);
    out << "DATA_BEGIN\n";

    constexpr std::size_t kTargetChunkBytes = 4U << 20;
    const std::size_t records_per_chunk = std::max<std::size_t>(
        1U, kTargetChunkBytes / record_len);
    ByteVector buffer(records_per_chunk * record_len);

    std::uint64_t record_index = 0;
    while (record_index < N) {
        const std::size_t count = static_cast<std::size_t>(
            std::min<std::uint64_t>(records_per_chunk, N - record_index));
        const std::size_t bytes = count * record_len;
        random_bytes(buffer.data(), bytes);
        for (std::size_t i = 0; i < count; ++i) {
            store_key_be(keys[static_cast<std::size_t>(record_index) + i],
                         key_len,
                         buffer.data() + i * record_len);
        }
        out.write(reinterpret_cast<const char*>(buffer.data()),
                  static_cast<std::streamsize>(bytes));
        if (!out) {
            throw std::runtime_error("Writing the database file failed");
        }
        record_index += count;
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("Finalizing the database file failed");
    }
    out.close();
    atomic_replace(temporary, paths.database);
}

ByteVector load_raw_database(const CasePaths& paths,
                             std::uint64_t N,
                             std::size_t key_len,
                             std::size_t value_len) {
    std::ifstream in(paths.database, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open database file");
    }
    require_true(read_line_or_throw(in, "database magic") == kDatasetMagic,
                 "The database magic is invalid");
    require_true(parse_u64(read_field(in, "N"), "N") == N,
                 "The database N does not match");
    require_true(parse_u64(read_field(in, "KEY_LEN"), "KEY_LEN") == key_len,
                 "The database key length does not match");
    require_true(parse_u64(read_field(in, "VALUE_LEN"), "VALUE_LEN") == value_len,
                 "The database value length does not match");
    const std::size_t record_len = key_len + value_len;
    require_true(parse_u64(read_field(in, "RECORD_LEN"), "RECORD_LEN")
                    == record_len,
                 "The database record length does not match");
    const std::uint64_t total_bytes = N * record_len;
    require_true(parse_u64(read_field(in, "BINARY_BYTES"), "BINARY_BYTES")
                    == total_bytes,
                 "The database byte count does not match");
    require_true(read_line_or_throw(in, "DATA_BEGIN") == "DATA_BEGIN",
                 "The database binary marker is invalid");

    if (total_bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("The database is too large for this process");
    }
    ByteVector raw(static_cast<std::size_t>(total_bytes));
    if (!in.read(reinterpret_cast<char*>(raw.data()),
                 static_cast<std::streamsize>(raw.size()))) {
        throw std::runtime_error("Reading database binary records failed");
    }
    return raw;
}

struct KeyIndex {
    std::uint64_t key = 0;
    std::uint32_t index = 0;
};

struct SortedEncodingResult {
    ByteVector arranged;
    ApproximateMap mapping;
};

std::uint64_t find_unused_key(const std::vector<KeyIndex>& order,
                              std::size_t key_len) {
    const std::uint64_t maximum_key = key_mask(key_len);
    if (order.empty() || order.front().key != 0U) {
        return 0U;
    }
    for (std::size_t i = 1; i < order.size(); ++i) {
        if (order[i - 1U].key + 1ULL < order[i].key) {
            return order[i - 1U].key + 1ULL;
        }
    }
    if (order.back().key < maximum_key) {
        return order.back().key + 1ULL;
    }
    throw std::runtime_error("No unused key is available for dummy records");
}

std::uint64_t extract_approximate_index(const ApproximateMap& mapping,
                                        std::uint64_t key,
                                        std::uint64_t N) {
    if (mapping.segments.empty() || N == 0U) {
        throw std::runtime_error("The approximate key-to-index map is empty");
    }
    const auto iterator = std::upper_bound(
        mapping.segments.begin(), mapping.segments.end(), key,
        [](std::uint64_t query_key, const PLASegment& segment) {
            return query_key < segment.start_key;
        });
    const std::size_t segment_index = iterator == mapping.segments.begin()
        ? 0U
        : static_cast<std::size_t>(iterator - mapping.segments.begin() - 1);
    const PLASegment& segment = mapping.segments[segment_index];
    const std::uint64_t segment_end =
        segment_index + 1U < mapping.segments.size()
        ? mapping.segments[segment_index + 1U].start_index - 1ULL
        : N - 1ULL;

    const long double key_delta = key >= segment.start_key
        ? static_cast<long double>(key - segment.start_key)
        : 0.0L;
    const long double prediction =
        static_cast<long double>(segment.start_index)
        + static_cast<long double>(segment.slope) * key_delta;
    long long rounded = static_cast<long long>(std::llround(prediction));
    if (rounded < static_cast<long long>(segment.start_index)) {
        rounded = static_cast<long long>(segment.start_index);
    }
    if (rounded > static_cast<long long>(segment_end)) {
        rounded = static_cast<long long>(segment_end);
    }
    return static_cast<std::uint64_t>(rounded);
}

ApproximateMap build_approximate_map(const std::vector<KeyIndex>& order) {
    if (order.empty()) {
        throw std::invalid_argument("Cannot build a map for an empty key set");
    }

    constexpr long double kRealTolerance =
        static_cast<long double>(kApproximationError) - 0.500001L;
    ApproximateMap mapping;
    mapping.segments.reserve(order.size() / 64U + 1U);

    std::size_t start_index = 0;
    while (start_index < order.size()) {
        long double lower_slope = 0.0L;
        long double upper_slope =
            std::numeric_limits<long double>::infinity();
        std::size_t end_index = start_index;

        for (std::size_t candidate = start_index + 1U;
             candidate < order.size();
             ++candidate) {
            const std::uint64_t key_difference =
                order[candidate].key - order[start_index].key;
            if (key_difference == 0U) {
                throw std::runtime_error("Duplicate keys in sorted database");
            }
            const long double dx =
                static_cast<long double>(key_difference);
            const long double dy =
                static_cast<long double>(candidate - start_index);
            const long double candidate_lower = std::max<long double>(
                0.0L, (dy - kRealTolerance) / dx);
            const long double candidate_upper =
                (dy + kRealTolerance) / dx;
            const long double next_lower =
                std::max(lower_slope, candidate_lower);
            const long double next_upper =
                std::min(upper_slope, candidate_upper);
            if (next_lower > next_upper) {
                break;
            }
            lower_slope = next_lower;
            upper_slope = next_upper;
            end_index = candidate;
        }

        long double selected_slope = 0.0L;
        if (end_index > start_index) {
            selected_slope = std::isfinite(upper_slope)
                ? (lower_slope + upper_slope) / 2.0L
                : lower_slope;
        }
        mapping.segments.push_back(PLASegment{
            order[start_index].key,
            static_cast<std::uint64_t>(start_index),
            static_cast<double>(selected_slope)
        });
        start_index = end_index + 1U;
    }

    bool valid = true;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const std::uint64_t predicted = extract_approximate_index(
            mapping, order[i].key, static_cast<std::uint64_t>(order.size()));
        const std::uint64_t actual = static_cast<std::uint64_t>(i);
        const std::uint64_t error = predicted > actual
            ? predicted - actual
            : actual - predicted;
        if (error > kApproximationError) {
            valid = false;
            break;
        }
    }
    if (!valid) {
        std::cout << "  Floating-point PLA validation failed; "
                  << "using exact singleton segments to preserve correctness.\n";
        mapping.segments.clear();
        mapping.segments.reserve(order.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            mapping.segments.push_back(PLASegment{
                order[i].key,
                static_cast<std::uint64_t>(i),
                0.0
            });
        }
    }
    return mapping;
}

SortedEncodingResult sort_map_and_arrange(const ByteVector& raw,
                                           const Layout& layout) {
    if (layout.N > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("N exceeds the 32-bit sorting index range");
    }
    std::vector<KeyIndex> order(static_cast<std::size_t>(layout.N));
    for (std::uint64_t i = 0; i < layout.N; ++i) {
        const unsigned char* record = raw.data()
            + static_cast<std::size_t>(i * layout.record_len);
        order[static_cast<std::size_t>(i)] = {
            load_key_be(record, layout.key_len),
            static_cast<std::uint32_t>(i)
        };
    }
    std::sort(order.begin(), order.end(),
              [](const KeyIndex& lhs, const KeyIndex& rhs) {
                  return lhs.key < rhs.key;
              });
    for (std::size_t i = 1; i < order.size(); ++i) {
        if (order[i - 1U].key >= order[i].key) {
            throw std::runtime_error(
                "The generated database does not contain unique keys");
        }
    }

    SortedEncodingResult result;
    result.mapping = build_approximate_map(order);

    if (layout.row_count > std::numeric_limits<std::uint64_t>::max()
            / layout.row_bytes) {
        throw std::overflow_error("The encoded matrix size overflows uint64_t");
    }
    const std::uint64_t matrix_bytes = layout.row_count * layout.row_bytes;
    if (matrix_bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("The encoded matrix is too large");
    }
    result.arranged.assign(static_cast<std::size_t>(matrix_bytes), 0U);

    ByteVector dummy(layout.record_len, 0U);
    store_key_be(find_unused_key(order, layout.key_len),
                 layout.key_len, dummy.data());

    const std::int64_t epsilon =
        static_cast<std::int64_t>(kApproximationError);
    const std::uint64_t encoded_count =
        layout.elements_per_row + kRepeatedRecordsPerRow;
    require_true(layout.row_bytes == encoded_count * layout.record_len,
                 "The encoded row size is inconsistent");

    for (std::uint64_t row = 0; row < layout.row_count; ++row) {
        for (std::uint64_t encoded_position = 0;
             encoded_position < encoded_count;
             ++encoded_position) {
            const std::int64_t sorted_index =
                static_cast<std::int64_t>(row * layout.elements_per_row)
                + static_cast<std::int64_t>(encoded_position)
                - epsilon;
            unsigned char* destination = result.arranged.data()
                + static_cast<std::size_t>(row * layout.row_bytes
                    + encoded_position * layout.record_len);
            if (sorted_index >= 0
                && static_cast<std::uint64_t>(sorted_index) < layout.N) {
                const std::uint32_t source_index =
                    order[static_cast<std::size_t>(sorted_index)].index;
                const unsigned char* source = raw.data()
                    + static_cast<std::size_t>(source_index)
                        * layout.record_len;
                std::memcpy(destination, source, layout.record_len);
            } else {
                std::memcpy(destination, dummy.data(), layout.record_len);
            }
        }
    }
    return result;
}

std::uint64_t encoded_records_per_row(const Layout& layout) noexcept {
    return layout.elements_per_row + kRepeatedRecordsPerRow;
}

const unsigned char* sorted_record_in_encoded_database(
    const ByteVector& arranged,
    const Layout& layout,
    std::uint64_t sorted_index) {
    if (sorted_index >= layout.N) {
        throw std::out_of_range("Sorted record index is invalid");
    }
    const std::uint64_t row = sorted_index / layout.elements_per_row;
    const std::uint64_t position = sorted_index % layout.elements_per_row
        + kApproximationError;
    return arranged.data() + static_cast<std::size_t>(
        row * layout.row_bytes + position * layout.record_len);
}

bool encoded_row_covers_index(const Layout& layout,
                              std::uint64_t row,
                              std::uint64_t sorted_index) noexcept {
    if (row >= layout.row_count || sorted_index >= layout.N) {
        return false;
    }
    const std::int64_t first =
        static_cast<std::int64_t>(row * layout.elements_per_row)
        - static_cast<std::int64_t>(kApproximationError);
    const std::int64_t last =
        static_cast<std::int64_t>((row + 1ULL) * layout.elements_per_row)
        + static_cast<std::int64_t>(kApproximationError) - 1;
    const std::int64_t index = static_cast<std::int64_t>(sorted_index);
    return index >= first && index <= last;
}

std::uint64_t choose_query_index(
    const std::array<unsigned char, 32>& client_seed,
    std::uint64_t N) {
    const auto digest = derive_digest(
        client_seed, "kpir-index-query-index", N);
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value = (value << 8U) | digest[static_cast<std::size_t>(i)];
    }
    return value % N;
}

void generate_aes_ctr_bytes(const std::array<unsigned char, 32>& seed,
                            unsigned char* output,
                            std::size_t byte_count) {
    EVPContext context;
    std::array<unsigned char, 16> iv{};
    if (EVP_EncryptInit_ex(
            context.get(), EVP_aes_256_ctr(), nullptr,
            seed.data(), iv.data()) != 1) {
        throw std::runtime_error("EVP_EncryptInit_ex(AES-CTR) failed");
    }

    constexpr std::size_t kChunk = 1U << 20;
    ByteVector zeros(kChunk, 0U);
    std::size_t offset = 0;
    while (offset < byte_count) {
        const std::size_t take = std::min(kChunk, byte_count - offset);
        int produced = 0;
        if (EVP_EncryptUpdate(
                context.get(), output + offset, &produced,
                zeros.data(), static_cast<int>(take)) != 1
            || produced != static_cast<int>(take)) {
            throw std::runtime_error("EVP_EncryptUpdate(AES-CTR) failed");
        }
        offset += take;
    }
    int final_bytes = 0;
    unsigned char final_buffer[16]{};
    if (EVP_EncryptFinal_ex(
            context.get(), final_buffer, &final_bytes) != 1
        || final_bytes != 0) {
        throw std::runtime_error("EVP_EncryptFinal_ex(AES-CTR) failed");
    }
}

std::vector<std::uint32_t> generate_public_a(
    const std::array<unsigned char, 32>& server_seed,
    const Layout& layout) {
    if (layout.row_count > std::numeric_limits<std::size_t>::max()
            / kLweDimension) {
        throw std::overflow_error("A matrix size overflows size_t");
    }
    const std::size_t count = static_cast<std::size_t>(
        layout.row_count * kLweDimension);
    std::vector<std::uint32_t> matrix(count);
    generate_aes_ctr_bytes(
        server_seed,
        reinterpret_cast<unsigned char*>(matrix.data()),
        matrix.size() * sizeof(std::uint32_t));
    return matrix;
}

std::string python_error_string(const std::string& prefix) {
    if (!PyErr_Occurred()) {
        return prefix;
    }
    PyObject* type = nullptr;
    PyObject* value = nullptr;
    PyObject* traceback = nullptr;
    PyErr_Fetch(&type, &value, &traceback);
    PyErr_NormalizeException(&type, &value, &traceback);
    std::string detail = "unknown Python error";
    if (value != nullptr) {
        PyObject* text = PyObject_Str(value);
        if (text != nullptr) {
            const char* utf8 = PyUnicode_AsUTF8(text);
            if (utf8 != nullptr) {
                detail = utf8;
            }
            Py_DECREF(text);
        }
    }
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(traceback);
    return prefix + ": " + detail;
}

void set_process_environment(const char* name, const char* value) {
#ifdef _WIN32
    if (_putenv_s(name, value) != 0) {
        throw std::runtime_error(std::string("_putenv_s failed for ") + name);
    }
#else
    if (setenv(name, value, 1) != 0) {
        throw std::runtime_error(std::string("setenv failed for ") + name);
    }
#endif
}

class NumPyRuntime {
public:
    static NumPyRuntime& instance() {
        static NumPyRuntime runtime;
        return runtime;
    }

    std::vector<std::uint32_t> dot_u32_u8(
        const std::uint32_t* left,
        std::uint64_t left_rows,
        std::uint64_t inner,
        const unsigned char* right,
        std::uint64_t right_cols) {
        if (left == nullptr || right == nullptr
            || left_rows == 0 || inner == 0 || right_cols == 0) {
            throw std::invalid_argument("NumPy dot received an empty matrix");
        }

        // Retain the original power-of-two guard.  If all three dimensions
        // are powers of two, append one all-zero row to the left matrix,
        // invoke NumPy on the perturbed dimensions, and discard that row.
        const bool power_guard = is_power_of_two(left_rows)
            && is_power_of_two(inner)
            && is_power_of_two(right_cols);
        if (!power_guard) {
            return dot_float64_blocked_mod_q(
                left, left_rows, inner, right, right_cols);
        }

        const std::uint64_t padded_rows = left_rows + 1ULL;
        if (padded_rows > std::numeric_limits<std::size_t>::max() / inner) {
            throw std::overflow_error("Padded NumPy left matrix is too large");
        }
        std::vector<std::uint32_t> padded_left(
            static_cast<std::size_t>(padded_rows * inner), 0U);
        std::memcpy(padded_left.data(), left,
                    static_cast<std::size_t>(left_rows * inner)
                        * sizeof(std::uint32_t));

        std::cout
            << "      NumPy power-of-two guard: "
            << left_rows << " x " << inner << " times "
            << inner << " x " << right_cols
            << " -> append one all-zero row to A and call float64 NumPy with "
            << padded_rows << " x " << inner << " times "
            << inner << " x " << right_cols << ".\n";

        std::vector<std::uint32_t> padded_result =
            dot_float64_blocked_mod_q(
                padded_left.data(), padded_rows, inner, right, right_cols);
        std::vector<std::uint32_t> output(
            static_cast<std::size_t>(left_rows * right_cols));
        std::memcpy(output.data(), padded_result.data(),
                    output.size() * sizeof(std::uint32_t));
        std::cout
            << "      NumPy power-of-two guard: discarded the dummy H row; "
            << "restored H to " << left_rows << " x " << right_cols
            << ".\n";
        return output;
    }

private:
    // A block of at most 4096 products is exactly representable in float64:
    // 4096 * (2^32-1) * 255 < 2^53.  Tiling also prevents a very large
    // uint8 database from expanding to one monolithic float64 allocation.
    static constexpr std::uint64_t kInnerBlock = 4096ULL;
    static constexpr std::uint64_t kColumnBlock = 4096ULL;

    NumPyRuntime() {
        // Deliberately do not force OMP/OpenBLAS/MKL/BLIS/NumExpr to one
        // thread.  NumPy and its linked BLAS backend may use their normal
        // multithreaded configuration or the limits selected by the user.
#ifdef _WIN32
        set_process_environment(
            "PYTHONHOME", KPIR_INDEX_PYTHON_HOME);
        set_process_environment(
            "PYTHONPATH", KPIR_INDEX_PYTHON_SITE_PACKAGES);
#endif
        if (!Py_IsInitialized()) {
            Py_Initialize();
        }
        if (!Py_IsInitialized()) {
            throw std::runtime_error("Py_Initialize failed");
        }

        numpy_ = PyObjectHolder(PyImport_ImportModule("numpy"));
        if (!numpy_) {
            throw std::runtime_error(
                python_error_string("PyImport_ImportModule(numpy) failed"));
        }
        frombuffer_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "frombuffer"));
        dot_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "dot"));
        ascontiguousarray_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "ascontiguousarray"));
        uint32_type_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "uint32"));
        uint8_type_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "uint8"));
        float64_type_ = PyObjectHolder(
            PyObject_GetAttrString(numpy_.get(), "float64"));
        if (!frombuffer_ || !dot_ || !ascontiguousarray_
            || !uint32_type_ || !uint8_type_ || !float64_type_) {
            throw std::runtime_error(
                python_error_string("Obtaining NumPy functions failed"));
        }
    }

    std::vector<double> dot_float64_tile(
        const std::uint32_t* left,
        std::uint64_t left_rows,
        std::uint64_t inner,
        const unsigned char* right,
        std::uint64_t right_cols) {
        if (left_rows > static_cast<std::uint64_t>(PY_SSIZE_T_MAX)
            || inner > static_cast<std::uint64_t>(PY_SSIZE_T_MAX)
            || right_cols > static_cast<std::uint64_t>(PY_SSIZE_T_MAX)) {
            throw std::overflow_error("NumPy dimension exceeds Py_ssize_t");
        }
        const std::uint64_t left_count = left_rows * inner;
        const std::uint64_t right_count = inner * right_cols;
        const std::uint64_t result_count = left_rows * right_cols;
        if (left_count > static_cast<std::uint64_t>(PY_SSIZE_T_MAX)
                / sizeof(std::uint32_t)
            || right_count > static_cast<std::uint64_t>(PY_SSIZE_T_MAX)
            || result_count > std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("NumPy matrix byte size is too large");
        }

        PyObjectHolder left_memory(PyMemoryView_FromMemory(
            reinterpret_cast<char*>(const_cast<std::uint32_t*>(left)),
            static_cast<Py_ssize_t>(left_count * sizeof(std::uint32_t)),
            PyBUF_READ));
        PyObjectHolder right_memory(PyMemoryView_FromMemory(
            reinterpret_cast<char*>(const_cast<unsigned char*>(right)),
            static_cast<Py_ssize_t>(right_count),
            PyBUF_READ));
        if (!left_memory || !right_memory) {
            throw std::runtime_error(
                python_error_string("PyMemoryView_FromMemory failed"));
        }

        PyObjectHolder left_flat(PyObject_CallFunctionObjArgs(
            frombuffer_.get(), left_memory.get(), uint32_type_.get(), nullptr));
        PyObjectHolder right_flat(PyObject_CallFunctionObjArgs(
            frombuffer_.get(), right_memory.get(), uint8_type_.get(), nullptr));
        if (!left_flat || !right_flat) {
            throw std::runtime_error(
                python_error_string("numpy.frombuffer failed"));
        }

        PyObjectHolder left_shape(Py_BuildValue(
            "(KK)", static_cast<unsigned long long>(left_rows),
            static_cast<unsigned long long>(inner)));
        PyObjectHolder right_shape(Py_BuildValue(
            "(KK)", static_cast<unsigned long long>(inner),
            static_cast<unsigned long long>(right_cols)));
        if (!left_shape || !right_shape) {
            throw std::runtime_error(
                python_error_string("Py_BuildValue(shape) failed"));
        }

        PyObjectHolder left_matrix(PyObject_CallMethod(
            left_flat.get(), "reshape", "O", left_shape.get()));
        PyObjectHolder right_matrix(PyObject_CallMethod(
            right_flat.get(), "reshape", "O", right_shape.get()));
        if (!left_matrix || !right_matrix) {
            throw std::runtime_error(
                python_error_string("NumPy reshape failed"));
        }

        // Only the operands entering NumPy arithmetic are changed: the
        // original uint32/uint8 buffers are converted to float64 immediately
        // before numpy.dot.  The SimplePIR representation outside NumPy stays
        // exactly the same.
        PyObjectHolder left_float(PyObject_CallMethod(
            left_matrix.get(), "astype", "O", float64_type_.get()));
        PyObjectHolder right_float(PyObject_CallMethod(
            right_matrix.get(), "astype", "O", float64_type_.get()));
        if (!left_float || !right_float) {
            throw std::runtime_error(
                python_error_string("NumPy astype(float64) failed"));
        }

        PyObjectHolder result(PyObject_CallFunctionObjArgs(
            dot_.get(), left_float.get(), right_float.get(), nullptr));
        if (!result) {
            throw std::runtime_error(
                python_error_string("numpy.dot(float64) failed"));
        }
        PyObjectHolder contiguous(PyObject_CallFunctionObjArgs(
            ascontiguousarray_.get(), result.get(), float64_type_.get(), nullptr));
        if (!contiguous) {
            throw std::runtime_error(
                python_error_string(
                    "numpy.ascontiguousarray(float64) failed"));
        }

        Py_buffer view{};
        if (PyObject_GetBuffer(contiguous.get(), &view, PyBUF_CONTIG_RO) != 0) {
            throw std::runtime_error(
                python_error_string("PyObject_GetBuffer(float64) failed"));
        }
        const std::size_t expected_bytes =
            static_cast<std::size_t>(result_count) * sizeof(double);
        if (view.len != static_cast<Py_ssize_t>(expected_bytes)) {
            PyBuffer_Release(&view);
            throw std::runtime_error(
                "NumPy float64 dot result has an unexpected byte size");
        }
        std::vector<double> output(
            static_cast<std::size_t>(result_count));
        std::memcpy(output.data(), view.buf, expected_bytes);
        PyBuffer_Release(&view);
        return output;
    }

    std::vector<std::uint32_t> dot_float64_blocked_mod_q(
        const std::uint32_t* left,
        std::uint64_t left_rows,
        std::uint64_t inner,
        const unsigned char* right,
        std::uint64_t right_cols) {
        if (left_rows > std::numeric_limits<std::size_t>::max() / right_cols) {
            throw std::overflow_error("NumPy result matrix is too large");
        }
        std::vector<std::uint32_t> output(
            static_cast<std::size_t>(left_rows * right_cols), 0U);

        for (std::uint64_t column_begin = 0;
             column_begin < right_cols;
             column_begin += kColumnBlock) {
            const std::uint64_t column_count =
                std::min<std::uint64_t>(
                    kColumnBlock, right_cols - column_begin);
            if (left_rows > std::numeric_limits<std::size_t>::max()
                    / column_count) {
                throw std::overflow_error("NumPy output tile is too large");
            }
            std::vector<std::uint32_t> output_tile(
                static_cast<std::size_t>(left_rows * column_count), 0U);

            for (std::uint64_t inner_begin = 0;
                 inner_begin < inner;
                 inner_begin += kInnerBlock) {
                const std::uint64_t inner_count =
                    std::min<std::uint64_t>(
                        kInnerBlock, inner - inner_begin);

                if (left_rows > std::numeric_limits<std::size_t>::max()
                        / inner_count
                    || inner_count > std::numeric_limits<std::size_t>::max()
                        / column_count) {
                    throw std::overflow_error("NumPy input tile is too large");
                }

                std::vector<std::uint32_t> left_tile(
                    static_cast<std::size_t>(left_rows * inner_count));
                for (std::uint64_t row = 0; row < left_rows; ++row) {
                    const std::uint32_t* source = left
                        + static_cast<std::size_t>(
                            row * inner + inner_begin);
                    std::uint32_t* destination = left_tile.data()
                        + static_cast<std::size_t>(row * inner_count);
                    std::memcpy(destination, source,
                                static_cast<std::size_t>(inner_count)
                                    * sizeof(std::uint32_t));
                }

                std::vector<unsigned char> right_tile(
                    static_cast<std::size_t>(inner_count * column_count));
                for (std::uint64_t row = 0; row < inner_count; ++row) {
                    const unsigned char* source = right
                        + static_cast<std::size_t>(
                            (inner_begin + row) * right_cols + column_begin);
                    unsigned char* destination = right_tile.data()
                        + static_cast<std::size_t>(row * column_count);
                    std::memcpy(destination, source,
                                static_cast<std::size_t>(column_count));
                }

                std::vector<double> partial = dot_float64_tile(
                    left_tile.data(), left_rows, inner_count,
                    right_tile.data(), column_count);
                require_true(partial.size() == output_tile.size(),
                             "NumPy float64 partial result size mismatch");

                for (std::size_t i = 0; i < output_tile.size(); ++i) {
                    const double rounded = std::nearbyint(partial[i]);
                    if (!std::isfinite(rounded)
                        || rounded < 0.0
                        || rounded > 4503599627370496.0
                        || std::fabs(partial[i] - rounded) > 0.25) {
                        throw std::runtime_error(
                            "NumPy float64 dot produced a non-exact integer");
                    }
                    const std::uint64_t exact =
                        static_cast<std::uint64_t>(rounded);
                    output_tile[i] += static_cast<std::uint32_t>(exact);
                }
            }

            for (std::uint64_t row = 0; row < left_rows; ++row) {
                std::uint32_t* destination = output.data()
                    + static_cast<std::size_t>(
                        row * right_cols + column_begin);
                const std::uint32_t* source = output_tile.data()
                    + static_cast<std::size_t>(row * column_count);
                std::memcpy(destination, source,
                            static_cast<std::size_t>(column_count)
                                * sizeof(std::uint32_t));
            }
        }

        return output;
    }

    PyObjectHolder numpy_;
    PyObjectHolder frombuffer_;
    PyObjectHolder dot_;
    PyObjectHolder ascontiguousarray_;
    PyObjectHolder uint32_type_;
    PyObjectHolder uint8_type_;
    PyObjectHolder float64_type_;
};

void write_layout_binary(std::ostream& out, const Layout& layout) {
    write_u64(out, layout.N);
    write_u64(out, static_cast<std::uint64_t>(layout.key_len));
    write_u64(out, static_cast<std::uint64_t>(layout.value_len));
    write_u64(out, static_cast<std::uint64_t>(layout.record_len));
    write_u64(out, layout.elements_per_row);
    write_u64(out, layout.row_count);
    write_u64(out, layout.row_bytes);
    write_u64(out, layout.padded_records);
    write_u64(out, layout.padding_bytes);
}

Layout read_layout_binary(std::istream& in) {
    Layout layout;
    std::uint64_t key_len = 0;
    std::uint64_t value_len = 0;
    std::uint64_t record_len = 0;
    require_true(read_u64(in, layout.N), "Reading layout N failed");
    require_true(read_u64(in, key_len), "Reading layout key_len failed");
    require_true(read_u64(in, value_len), "Reading layout value_len failed");
    require_true(read_u64(in, record_len), "Reading layout record_len failed");
    require_true(read_u64(in, layout.elements_per_row),
                 "Reading layout elements_per_row failed");
    require_true(read_u64(in, layout.row_count),
                 "Reading layout row_count failed");
    require_true(read_u64(in, layout.row_bytes),
                 "Reading layout row_bytes failed");
    require_true(read_u64(in, layout.padded_records),
                 "Reading layout padded_records failed");
    require_true(read_u64(in, layout.padding_bytes),
                 "Reading layout padding_bytes failed");
    layout.key_len = static_cast<std::size_t>(key_len);
    layout.value_len = static_cast<std::size_t>(value_len);
    layout.record_len = static_cast<std::size_t>(record_len);
    return layout;
}

bool same_layout(const Layout& lhs, const Layout& rhs) noexcept {
    return lhs.N == rhs.N
        && lhs.key_len == rhs.key_len
        && lhs.value_len == rhs.value_len
        && lhs.record_len == rhs.record_len
        && lhs.elements_per_row == rhs.elements_per_row
        && lhs.row_count == rhs.row_count
        && lhs.row_bytes == rhs.row_bytes
        && lhs.padded_records == rhs.padded_records
        && lhs.padding_bytes == rhs.padding_bytes;
}

void save_arranged_cache(const CasePaths& paths,
                         const Layout& layout,
                         const DatasetStamp& stamp,
                         const ByteVector& arranged) {
    const std::filesystem::path temporary =
        paths.arranged_cache.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create arranged database cache");
    }
    out.write(kArrangedMagic.data(), kArrangedMagic.size());
    write_layout_binary(out, layout);
    write_u64(out, stamp.file_size);
    write_u64(out, static_cast<std::uint64_t>(stamp.modified_count));
    write_u64(out, static_cast<std::uint64_t>(arranged.size()));
    out.write(reinterpret_cast<const char*>(arranged.data()),
              static_cast<std::streamsize>(arranged.size()));
    if (!out) {
        throw std::runtime_error("Writing arranged database cache failed");
    }
    out.close();
    atomic_replace(temporary, paths.arranged_cache);
}

ByteVector load_arranged_cache(const CasePaths& paths,
                               const Layout& expected_layout,
                               const DatasetStamp& expected_stamp) {
    std::ifstream in(paths.arranged_cache, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open arranged database cache");
    }
    std::array<char, 16> magic{};
    require_true(static_cast<bool>(
        in.read(magic.data(), static_cast<std::streamsize>(magic.size()))),
        "Reading arranged cache magic failed");
    require_true(magic == kArrangedMagic,
                 "The arranged database cache version is invalid");
    const Layout stored_layout = read_layout_binary(in);
    require_true(same_layout(stored_layout, expected_layout),
                 "The arranged database layout does not match");
    std::uint64_t file_size = 0;
    std::uint64_t modified = 0;
    std::uint64_t data_size = 0;
    require_true(read_u64(in, file_size), "Reading cache file size failed");
    require_true(read_u64(in, modified), "Reading cache mtime failed");
    require_true(read_u64(in, data_size), "Reading cache data size failed");
    require_true(file_size == expected_stamp.file_size
                 && static_cast<std::int64_t>(modified)
                    == expected_stamp.modified_count,
                 "The database file changed after offline preprocessing");
    const std::uint64_t expected_size =
        expected_layout.row_count * expected_layout.row_bytes;
    require_true(data_size == expected_size,
                 "The arranged cache byte count is invalid");
    ByteVector arranged(static_cast<std::size_t>(data_size));
    require_true(static_cast<bool>(in.read(
        reinterpret_cast<char*>(arranged.data()),
        static_cast<std::streamsize>(arranged.size()))),
        "Reading arranged database bytes failed");
    return arranged;
}

void save_hint_cache(const CasePaths& paths,
                     const Layout& layout,
                     const DatasetStamp& stamp,
                     const std::array<unsigned char, 32>& server_seed,
                     const std::vector<std::uint32_t>& hint) {
    const std::filesystem::path temporary = paths.hint_cache.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create SimplePIR hint cache");
    }
    out.write(kHintMagic.data(), kHintMagic.size());
    write_layout_binary(out, layout);
    write_u32(out, kLweDimension);
    write_u64(out, stamp.file_size);
    write_u64(out, static_cast<std::uint64_t>(stamp.modified_count));
    out.write(reinterpret_cast<const char*>(server_seed.data()),
              static_cast<std::streamsize>(server_seed.size()));
    write_u64(out, static_cast<std::uint64_t>(hint.size()));
    out.write(reinterpret_cast<const char*>(hint.data()),
              static_cast<std::streamsize>(
                  hint.size() * sizeof(std::uint32_t)));
    if (!out) {
        throw std::runtime_error("Writing SimplePIR hint cache failed");
    }
    out.close();
    atomic_replace(temporary, paths.hint_cache);
}

std::vector<std::uint32_t> load_hint_cache(
    const CasePaths& paths,
    const Layout& expected_layout,
    const DatasetStamp& expected_stamp,
    const std::array<unsigned char, 32>& expected_seed) {
    std::ifstream in(paths.hint_cache, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open SimplePIR hint cache");
    }
    std::array<char, 16> magic{};
    require_true(static_cast<bool>(in.read(
        magic.data(), static_cast<std::streamsize>(magic.size()))),
        "Reading hint cache magic failed");
    require_true(magic == kHintMagic,
                 "The SimplePIR hint cache version is invalid");
    const Layout stored_layout = read_layout_binary(in);
    require_true(same_layout(stored_layout, expected_layout),
                 "The SimplePIR hint layout does not match");
    std::uint32_t n = 0;
    std::uint64_t file_size = 0;
    std::uint64_t modified = 0;
    require_true(read_u32(in, n), "Reading hint n failed");
    require_true(n == kLweDimension, "The hint LWE dimension is invalid");
    require_true(read_u64(in, file_size), "Reading hint file size failed");
    require_true(read_u64(in, modified), "Reading hint mtime failed");
    require_true(file_size == expected_stamp.file_size
                 && static_cast<std::int64_t>(modified)
                    == expected_stamp.modified_count,
                 "The database changed after hint generation");
    std::array<unsigned char, 32> seed{};
    require_true(static_cast<bool>(in.read(
        reinterpret_cast<char*>(seed.data()),
        static_cast<std::streamsize>(seed.size()))),
        "Reading hint seed failed");
    require_true(seed == expected_seed,
                 "The hint seed does not match the server state");
    std::uint64_t count = 0;
    require_true(read_u64(in, count), "Reading hint count failed");
    const std::uint64_t expected_count =
        static_cast<std::uint64_t>(kLweDimension) * expected_layout.row_bytes;
    require_true(count == expected_count,
                 "The hint element count is invalid");
    std::vector<std::uint32_t> hint(static_cast<std::size_t>(count));
    require_true(static_cast<bool>(in.read(
        reinterpret_cast<char*>(hint.data()),
        static_cast<std::streamsize>(
            hint.size() * sizeof(std::uint32_t)))),
        "Reading SimplePIR hint values failed");
    return hint;
}

void save_mapping_cache(const CasePaths& paths,
                        const Layout& layout,
                        const DatasetStamp& stamp,
                        const ApproximateMap& mapping) {
    const std::filesystem::path temporary =
        paths.mapping_cache.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create PLA mapping cache");
    }
    out.write(kMappingMagic.data(), kMappingMagic.size());
    write_layout_binary(out, layout);
    write_u32(out, kApproximationError);
    write_u64(out, stamp.file_size);
    write_u64(out, static_cast<std::uint64_t>(stamp.modified_count));
    write_u64(out, static_cast<std::uint64_t>(mapping.segments.size()));
    for (const PLASegment& segment : mapping.segments) {
        write_u64(out, segment.start_key);
        write_u64(out, segment.start_index);
        write_double(out, segment.slope);
    }
    if (!out) {
        throw std::runtime_error("Writing PLA mapping cache failed");
    }
    out.close();
    atomic_replace(temporary, paths.mapping_cache);
}

ApproximateMap load_mapping_cache(const CasePaths& paths,
                                  const Layout& expected_layout,
                                  const DatasetStamp& expected_stamp) {
    std::ifstream in(paths.mapping_cache, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open PLA mapping cache");
    }
    std::array<char, 16> magic{};
    require_true(static_cast<bool>(in.read(
        magic.data(), static_cast<std::streamsize>(magic.size()))),
        "Reading mapping cache magic failed");
    require_true(magic == kMappingMagic,
                 "The PLA mapping cache version is invalid");
    const Layout stored_layout = read_layout_binary(in);
    require_true(same_layout(stored_layout, expected_layout),
                 "The PLA mapping layout does not match");
    std::uint32_t epsilon = 0;
    std::uint64_t file_size = 0;
    std::uint64_t modified = 0;
    std::uint64_t segment_count = 0;
    require_true(read_u32(in, epsilon), "Reading mapping epsilon failed");
    require_true(epsilon == kApproximationError,
                 "The mapping epsilon is invalid");
    require_true(read_u64(in, file_size), "Reading mapping file size failed");
    require_true(read_u64(in, modified), "Reading mapping mtime failed");
    require_true(file_size == expected_stamp.file_size
                 && static_cast<std::int64_t>(modified)
                    == expected_stamp.modified_count,
                 "The database changed after mapping generation");
    require_true(read_u64(in, segment_count),
                 "Reading mapping segment count failed");
    require_true(segment_count > 0U && segment_count <= expected_layout.N,
                 "The mapping segment count is invalid");

    ApproximateMap mapping;
    mapping.segments.resize(static_cast<std::size_t>(segment_count));
    for (PLASegment& segment : mapping.segments) {
        require_true(read_u64(in, segment.start_key),
                     "Reading mapping start key failed");
        require_true(read_u64(in, segment.start_index),
                     "Reading mapping start index failed");
        require_true(read_double(in, segment.slope),
                     "Reading mapping slope failed");
        require_true(std::isfinite(segment.slope) && segment.slope >= 0.0,
                     "A mapping slope is invalid");
    }
    require_true(mapping.segments.front().start_index == 0U,
                 "The first mapping segment must start at index zero");
    for (std::size_t i = 1; i < mapping.segments.size(); ++i) {
        require_true(mapping.segments[i - 1U].start_key
                        < mapping.segments[i].start_key,
                     "Mapping segment keys are not strictly increasing");
        require_true(mapping.segments[i - 1U].start_index
                        < mapping.segments[i].start_index,
                     "Mapping segment indices are not strictly increasing");
    }
    return mapping;
}

std::uint64_t mapping_payload_bytes(const ApproximateMap& mapping) {
    constexpr std::uint64_t kSegmentBytes =
        sizeof(std::uint64_t) + sizeof(std::uint64_t) + sizeof(double);
    return sizeof(std::uint64_t)
        + static_cast<std::uint64_t>(mapping.segments.size()) * kSegmentBytes;
}

void write_common_text(std::ostream& out,
                       const Layout& layout,
                       const DatasetStamp& stamp) {
    write_field(out, "N", layout.N);
    write_field(out, "KEY_LEN", static_cast<std::uint64_t>(layout.key_len));
    write_field(out, "VALUE_LEN", static_cast<std::uint64_t>(layout.value_len));
    write_field(out, "RECORD_LEN", static_cast<std::uint64_t>(layout.record_len));
    write_field(out, "ELEMENTS_PER_ROW", layout.elements_per_row);
    write_field(out, "EPSILON", static_cast<std::uint64_t>(kApproximationError));
    write_field(out, "REPEATED_RECORDS_PER_ROW", kRepeatedRecordsPerRow);
    write_field(out, "ENCODED_RECORDS_PER_ROW",
                layout.elements_per_row + kRepeatedRecordsPerRow);
    write_field(out, "ROW_COUNT", layout.row_count);
    write_field(out, "ROW_BYTES", layout.row_bytes);
    write_field(out, "PADDED_RECORDS", layout.padded_records);
    write_field(out, "PADDING_BYTES", layout.padding_bytes);
    write_field(out, "LWE_N", static_cast<std::uint64_t>(kLweDimension));
    write_field(out, "P", static_cast<std::uint64_t>(kPlaintextModulus));
    write_field(out, "Q_BITS", static_cast<std::uint64_t>(32));
    write_field(out, "SECRET_DOMAIN", "Z_q^1024");
    write_field(out, "DATASET_FILE_SIZE", stamp.file_size);
    write_field_signed(out, "DATASET_MODIFIED", stamp.modified_count);
}

void validate_common_text(std::istream& in,
                          const Layout& expected,
                          const DatasetStamp& stamp) {
    require_true(parse_u64(read_field(in, "N"), "N") == expected.N,
                 "Offline N mismatch");
    require_true(parse_u64(read_field(in, "KEY_LEN"), "KEY_LEN")
                    == expected.key_len,
                 "Offline key_len mismatch");
    require_true(parse_u64(read_field(in, "VALUE_LEN"), "VALUE_LEN")
                    == expected.value_len,
                 "Offline value_len mismatch");
    require_true(parse_u64(read_field(in, "RECORD_LEN"), "RECORD_LEN")
                    == expected.record_len,
                 "Offline record_len mismatch");
    require_true(parse_u64(read_field(in, "ELEMENTS_PER_ROW"),
                           "ELEMENTS_PER_ROW") == expected.elements_per_row,
                 "Offline elements_per_row mismatch");
    require_true(parse_u64(read_field(in, "EPSILON"), "EPSILON")
                    == kApproximationError,
                 "Offline epsilon mismatch");
    require_true(parse_u64(read_field(in, "REPEATED_RECORDS_PER_ROW"),
                           "REPEATED_RECORDS_PER_ROW")
                    == kRepeatedRecordsPerRow,
                 "Offline repeated-record count mismatch");
    require_true(parse_u64(read_field(in, "ENCODED_RECORDS_PER_ROW"),
                           "ENCODED_RECORDS_PER_ROW")
                    == expected.elements_per_row + kRepeatedRecordsPerRow,
                 "Offline encoded-record count mismatch");
    require_true(parse_u64(read_field(in, "ROW_COUNT"), "ROW_COUNT")
                    == expected.row_count,
                 "Offline row_count mismatch");
    require_true(parse_u64(read_field(in, "ROW_BYTES"), "ROW_BYTES")
                    == expected.row_bytes,
                 "Offline row_bytes mismatch");
    require_true(parse_u64(read_field(in, "PADDED_RECORDS"),
                           "PADDED_RECORDS") == expected.padded_records,
                 "Offline padded_records mismatch");
    require_true(parse_u64(read_field(in, "PADDING_BYTES"), "PADDING_BYTES")
                    == expected.padding_bytes,
                 "Offline padding_bytes mismatch");
    require_true(parse_u64(read_field(in, "LWE_N"), "LWE_N")
                    == kLweDimension,
                 "Offline LWE n mismatch");
    require_true(parse_u64(read_field(in, "P"), "P")
                    == kPlaintextModulus,
                 "Offline p mismatch");
    require_true(parse_u64(read_field(in, "Q_BITS"), "Q_BITS") == 32U,
                 "Offline q mismatch");
    require_true(read_field(in, "SECRET_DOMAIN") == "Z_q^1024",
                 "Offline secret domain mismatch");
    require_true(parse_u64(read_field(in, "DATASET_FILE_SIZE"),
                           "DATASET_FILE_SIZE") == stamp.file_size,
                 "Offline dataset file size mismatch");
    require_true(parse_i64(read_field(in, "DATASET_MODIFIED"),
                           "DATASET_MODIFIED") == stamp.modified_count,
                 "Offline dataset modification time mismatch");
}

void save_server_state(const CasePaths& paths,
                       const Layout& layout,
                       const DatasetStamp& stamp,
                       const std::array<unsigned char, 32>& server_seed,
                       const ApproximateMap& mapping) {
    const std::filesystem::path temporary =
        paths.server_state.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create server offline state");
    }
    out << kServerStateMagic << '\n';
    write_common_text(out, layout, stamp);
    write_field(out, "SERVER_SEED",
                hex_encode(server_seed.data(), server_seed.size()));
    write_field(out, "ARRANGED_CACHE",
                paths.arranged_cache.filename().string());
    write_field(out, "HINT_CACHE", paths.hint_cache.filename().string());
    write_field(out, "MAPPING_CACHE",
                paths.mapping_cache.filename().string());
    write_field(out, "MAPPING_SEGMENTS",
                static_cast<std::uint64_t>(mapping.segments.size()));
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.close();
    atomic_replace(temporary, paths.server_state);
}


void load_server_state(const CasePaths& paths,
                       const Layout& layout,
                       const DatasetStamp& stamp,
                       std::array<unsigned char, 32>& server_seed,
                       std::uint64_t& mapping_segments) {
    std::ifstream in(paths.server_state, std::ios::binary);
    if (!in || read_line_or_throw(in, "server state magic")
            != kServerStateMagic) {
        throw std::runtime_error("Invalid server offline state");
    }
    validate_common_text(in, layout, stamp);
    const ByteVector seed_bytes = hex_decode(read_field(in, "SERVER_SEED"));
    require_true(seed_bytes.size() == server_seed.size(),
                 "Server seed length is invalid");
    std::copy(seed_bytes.begin(), seed_bytes.end(), server_seed.begin());
    require_true(read_field(in, "ARRANGED_CACHE")
                    == paths.arranged_cache.filename().string(),
                 "Arranged cache name mismatch");
    require_true(read_field(in, "HINT_CACHE")
                    == paths.hint_cache.filename().string(),
                 "Hint cache name mismatch");
    require_true(read_field(in, "MAPPING_CACHE")
                    == paths.mapping_cache.filename().string(),
                 "Mapping cache name mismatch");
    mapping_segments = parse_u64(
        read_field(in, "MAPPING_SEGMENTS"), "MAPPING_SEGMENTS");
    require_true(mapping_segments > 0U && mapping_segments <= layout.N,
                 "Server mapping segment count is invalid");
    require_true(parse_u64(read_field(in, "COMPLETE"), "COMPLETE") == 1ULL,
                 "Server offline state is incomplete");
}


void save_client_state(const CasePaths& paths,
                       const Layout& layout,
                       const DatasetStamp& stamp,
                       const OfflineSeeds& seeds,
                       const ApproximateMap& mapping) {
    const std::filesystem::path temporary =
        paths.client_state.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create client offline state");
    }
    out << kClientStateMagic << '\n';
    write_common_text(out, layout, stamp);
    write_field(out, "CLIENT_SEED",
                hex_encode(seeds.client.data(), seeds.client.size()));
    write_field(out, "SERVER_SEED",
                hex_encode(seeds.server.data(), seeds.server.size()));
    write_field(out, "HINT_CACHE", paths.hint_cache.filename().string());
    write_field(out, "MAPPING_CACHE",
                paths.mapping_cache.filename().string());
    write_field(out, "MAPPING_SEGMENTS",
                static_cast<std::uint64_t>(mapping.segments.size()));
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.close();
    atomic_replace(temporary, paths.client_state);
}


void load_client_state(const CasePaths& paths,
                       const Layout& layout,
                       const DatasetStamp& stamp,
                       OfflineSeeds& seeds,
                       std::uint64_t& mapping_segments) {
    std::ifstream in(paths.client_state, std::ios::binary);
    if (!in || read_line_or_throw(in, "client state magic")
            != kClientStateMagic) {
        throw std::runtime_error("Invalid client offline state");
    }
    validate_common_text(in, layout, stamp);
    const ByteVector client_seed = hex_decode(read_field(in, "CLIENT_SEED"));
    const ByteVector server_seed = hex_decode(read_field(in, "SERVER_SEED"));
    require_true(client_seed.size() == seeds.client.size(),
                 "Client seed length is invalid");
    require_true(server_seed.size() == seeds.server.size(),
                 "Server seed length is invalid");
    std::copy(client_seed.begin(), client_seed.end(), seeds.client.begin());
    std::copy(server_seed.begin(), server_seed.end(), seeds.server.begin());
    require_true(read_field(in, "HINT_CACHE")
                    == paths.hint_cache.filename().string(),
                 "Client hint cache name mismatch");
    require_true(read_field(in, "MAPPING_CACHE")
                    == paths.mapping_cache.filename().string(),
                 "Client mapping cache name mismatch");
    mapping_segments = parse_u64(
        read_field(in, "MAPPING_SEGMENTS"), "MAPPING_SEGMENTS");
    require_true(mapping_segments > 0U && mapping_segments <= layout.N,
                 "Client mapping segment count is invalid");
    require_true(parse_u64(read_field(in, "COMPLETE"), "COMPLETE") == 1ULL,
                 "Client offline state is incomplete");
}


void save_performance_once(const CasePaths& paths,
                           const Layout& layout,
                           const DatasetStamp& stamp,
                           const OfflineMetrics& metrics) {
    if (std::filesystem::exists(paths.performance)) {
        return;
    }
    const std::filesystem::path temporary =
        paths.performance.string() + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create offline performance file");
    }
    out << kPerformanceMagic << '\n';
    write_common_text(out, layout, stamp);
    write_field(out, "SERVER_OFFLINE_MS", round_six(metrics.server_ms));
    write_field(out, "CLIENT_OFFLINE_MS", round_six(metrics.client_ms));
    write_field(out, "SERVER_TO_CLIENT_KIB",
                round_six(metrics.server_to_client_kib));
    write_field(out, "COMPLETE", static_cast<std::uint64_t>(1));
    out.close();
    atomic_replace(temporary, paths.performance);
}

OfflineMetrics load_performance(const CasePaths& paths,
                                const Layout& layout,
                                const DatasetStamp& stamp) {
    std::ifstream in(paths.performance, std::ios::binary);
    if (!in || read_line_or_throw(in, "performance magic")
            != kPerformanceMagic) {
        throw std::runtime_error("Invalid offline performance file");
    }
    validate_common_text(in, layout, stamp);
    OfflineMetrics metrics;
    metrics.server_ms = parse_double(
        read_field(in, "SERVER_OFFLINE_MS"), "SERVER_OFFLINE_MS");
    metrics.client_ms = parse_double(
        read_field(in, "CLIENT_OFFLINE_MS"), "CLIENT_OFFLINE_MS");
    metrics.server_to_client_kib = parse_double(
        read_field(in, "SERVER_TO_CLIENT_KIB"),
        "SERVER_TO_CLIENT_KIB");
    require_true(parse_u64(read_field(in, "COMPLETE"), "COMPLETE") == 1ULL,
                 "Offline performance file is incomplete");
    return metrics;
}

bool offline_cache_complete(const CasePaths& paths) {
    return std::filesystem::exists(paths.arranged_cache)
        && std::filesystem::exists(paths.hint_cache)
        && std::filesystem::exists(paths.mapping_cache)
        && std::filesystem::exists(paths.server_state)
        && std::filesystem::exists(paths.client_state)
        && std::filesystem::exists(paths.performance);
}


void add_scaled_u32_row(std::uint32_t* destination,
                        const std::uint32_t* row,
                        std::uint32_t scalar,
                        std::size_t count) noexcept {
    std::size_t i = 0;
#if defined(__AVX2__)
    const __m256i multiplier = _mm256_set1_epi32(
        static_cast<int>(scalar));
    for (; i + 8U <= count; i += 8U) {
        const __m256i values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(row + i));
        const __m256i products = _mm256_mullo_epi32(values, multiplier);
        const __m256i old_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(destination + i));
        const __m256i sum = _mm256_add_epi32(old_values, products);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(destination + i), sum);
    }
#endif
    for (; i < count; ++i) {
        destination[i] += static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(row[i]) * scalar);
    }
}

void add_scaled_u8_row(std::uint32_t* destination,
                       const unsigned char* row,
                       std::uint32_t scalar,
                       std::size_t count) noexcept {
    std::size_t i = 0;
#if defined(__AVX2__)
    const __m256i multiplier = _mm256_set1_epi32(
        static_cast<int>(scalar));
    for (; i + 8U <= count; i += 8U) {
        const __m128i bytes = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(row + i));
        const __m256i values = _mm256_cvtepu8_epi32(bytes);
        const __m256i products = _mm256_mullo_epi32(values, multiplier);
        const __m256i old_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(destination + i));
        const __m256i sum = _mm256_add_epi32(old_values, products);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(destination + i), sum);
    }
#endif
    for (; i < count; ++i) {
        destination[i] += static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(row[i]) * scalar);
    }
}

QueryState create_query(const std::vector<std::uint32_t>& public_a,
                        const Layout& layout,
                        std::uint64_t selected_row) {
    if (selected_row >= layout.row_count) {
        throw std::out_of_range("Selected SimplePIR row is invalid");
    }
    QueryState state;
    state.selected_row = selected_row;
    state.secret.resize(kLweDimension);
    random_bytes(reinterpret_cast<unsigned char*>(state.secret.data()),
                 state.secret.size() * sizeof(std::uint32_t));

    state.query.assign(static_cast<std::size_t>(layout.row_count), 0U);
    for (std::uint32_t secret_index = 0;
         secret_index < kLweDimension;
         ++secret_index) {
        const std::uint32_t* a_row = public_a.data()
            + static_cast<std::size_t>(secret_index) * layout.row_count;
        add_scaled_u32_row(state.query.data(), a_row,
                           state.secret[secret_index],
                           static_cast<std::size_t>(layout.row_count));
    }

    std::array<unsigned char, 32> noise_seed{};
    random_bytes(noise_seed.data(), noise_seed.size());
    std::array<std::uint32_t, 8> noise_words{};
    std::memcpy(noise_words.data(), noise_seed.data(), noise_seed.size());
    std::seed_seq seed_sequence(
        noise_words.begin(), noise_words.end());
    std::mt19937_64 engine(seed_sequence);
    std::normal_distribution<double> gaussian(0.0, kGaussianSigma);

    for (std::uint64_t column = 0; column < layout.row_count; ++column) {
        const std::int64_t noise = static_cast<std::int64_t>(
            std::llround(gaussian(engine)));
        std::uint32_t value = 0U - state.query[static_cast<std::size_t>(column)];
        value += static_cast<std::uint32_t>(noise);
        if (column == selected_row) {
            value += kDelta;
        }
        state.query[static_cast<std::size_t>(column)] = value;
    }
    return state;
}

std::vector<std::uint32_t> answer_query(
    const ByteVector& arranged,
    const Layout& layout,
    const std::vector<std::uint32_t>& query) {
    require_true(query.size() == layout.row_count,
                 "The SimplePIR query length is invalid");
    std::vector<std::uint32_t> answer(
        static_cast<std::size_t>(layout.row_bytes), 0U);
    for (std::uint64_t row = 0; row < layout.row_count; ++row) {
        const unsigned char* database_row = arranged.data()
            + static_cast<std::size_t>(row * layout.row_bytes);
        add_scaled_u8_row(answer.data(), database_row,
                          query[static_cast<std::size_t>(row)],
                          static_cast<std::size_t>(layout.row_bytes));
    }
    return answer;
}

ByteVector recover_row(const std::vector<std::uint32_t>& hint_h,
                       const Layout& layout,
                       const QueryState& query_state,
                       const std::vector<std::uint32_t>& answer) {
    require_true(hint_h.size()
                    == static_cast<std::size_t>(kLweDimension)
                        * layout.row_bytes,
                 "The SimplePIR hint size is invalid");
    require_true(answer.size() == layout.row_bytes,
                 "The SimplePIR answer size is invalid");
    std::vector<std::uint32_t> phase = answer;
    for (std::uint32_t secret_index = 0;
         secret_index < kLweDimension;
         ++secret_index) {
        const std::uint32_t* h_row = hint_h.data()
            + static_cast<std::size_t>(secret_index) * layout.row_bytes;
        add_scaled_u32_row(phase.data(), h_row,
                           query_state.secret[secret_index],
                           static_cast<std::size_t>(layout.row_bytes));
    }

    ByteVector decoded(static_cast<std::size_t>(layout.row_bytes));
    for (std::size_t i = 0; i < decoded.size(); ++i) {
        const std::uint64_t rounded =
            static_cast<std::uint64_t>(phase[i]) + kHalfDelta;
        decoded[i] = static_cast<unsigned char>((rounded >> 24U) & 0xFFU);
    }
    return decoded;
}

bool verify_and_extract(const ByteVector& arranged,
                        const Layout& layout,
                        std::uint64_t selected_index,
                        std::uint64_t selected_row,
                        const ByteVector& query_key,
                        const ByteVector& recovered_row) {
    const unsigned char* expected_row = arranged.data()
        + static_cast<std::size_t>(selected_row * layout.row_bytes);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < recovered_row.size(); ++i) {
        if (recovered_row[i] != expected_row[i]) {
            if (mismatches < 8U) {
                std::cout << "      mismatch at byte " << i
                          << ": expected="
                          << static_cast<unsigned>(expected_row[i])
                          << ", recovered="
                          << static_cast<unsigned>(recovered_row[i])
                          << '\n';
            }
            ++mismatches;
        }
    }

    std::size_t matches = 0;
    ByteVector recovered_value;
    const std::uint64_t record_count = encoded_records_per_row(layout);
    for (std::uint64_t position = 0; position < record_count; ++position) {
        const unsigned char* record = recovered_row.data()
            + static_cast<std::size_t>(position) * layout.record_len;
        if (std::memcmp(record, query_key.data(), layout.key_len) == 0) {
            ++matches;
            recovered_value.assign(
                record + layout.key_len,
                record + layout.record_len);
        }
    }

    const unsigned char* expected_record =
        sorted_record_in_encoded_database(arranged, layout, selected_index);
    const ByteVector expected_value(
        expected_record + layout.key_len,
        expected_record + layout.record_len);
    const bool value_correct = matches == 1U
        && recovered_value == expected_value;

    std::cout << "\nCorrectness checks:\n"
              << "  full-row verified bytes = " << recovered_row.size() << '\n'
              << "  full-row mismatches      = " << mismatches << '\n'
              << "  local key matches        = " << matches << '\n'
              << "  recovered value          = "
              << (value_correct ? "PASS" : "FAIL") << '\n';
    return mismatches == 0U && value_correct;
}


OfflineMetrics perform_first_offline(
    const CasePaths& paths,
    const Layout& layout,
    const DatasetStamp& stamp,
    OfflineData& data) {
    OfflineMetrics metrics;

    std::cout << "\n[Offline server] Reading and sorting the database, "
              << "building the epsilon=4 PLA map, and encoding repeated "
              << "row boundaries...\n";
    const Clock::time_point server_begin = Clock::now();
    ByteVector raw = load_raw_database(
        paths, layout.N, layout.key_len, layout.value_len);
    SortedEncodingResult encoding = sort_map_and_arrange(raw, layout);
    data.arranged = std::move(encoding.arranged);
    data.mapping = std::move(encoding.mapping);
    raw.clear();
    raw.shrink_to_fit();

    std::cout << "  PLA mapping segments = " << data.mapping.segments.size()
              << " (" << std::fixed << std::setprecision(4)
              << 100.0 * static_cast<double>(data.mapping.segments.size())
                    / static_cast<double>(layout.N)
              << "% of N)\n";

    random_bytes(data.seeds.server.data(), data.seeds.server.size());
    std::cout << "  Generating public A from a 256-bit AES-CTR seed...\n"
              << "  A  : " << kLweDimension << " x "
              << layout.row_count << " (uint32)\n"
              << "  DB : " << layout.row_count << " x "
              << layout.row_bytes << " (uint8)\n";
    data.public_a = generate_public_a(data.seeds.server, layout);

    std::cout << "  Computing full SimplePIR hint H=A x DB mod 2^32 "
              << "with multithread-enabled NumPy float64 dot...\n";
    data.hint_h = NumPyRuntime::instance().dot_u32_u8(
        data.public_a.data(), kLweDimension, layout.row_count,
        data.arranged.data(), layout.row_bytes);
    std::cout << "  H  : " << kLweDimension << " x "
              << layout.row_bytes << " (uint32)\n";

    save_arranged_cache(paths, layout, stamp, data.arranged);
    save_hint_cache(paths, layout, stamp,
                    data.seeds.server, data.hint_h);
    save_mapping_cache(paths, layout, stamp, data.mapping);
    save_server_state(paths, layout, stamp,
                      data.seeds.server, data.mapping);
    metrics.server_ms = elapsed_ms(server_begin);

    std::cout << "[Offline client] Receiving the full H, PLA map, and A seed; "
              << "then rebuilding A...\n";
    const Clock::time_point client_begin = Clock::now();
    random_bytes(data.seeds.client.data(), data.seeds.client.size());

    data.hint_h.clear();
    data.hint_h.shrink_to_fit();
    data.mapping.segments.clear();
    data.mapping.segments.shrink_to_fit();
    data.public_a.clear();
    data.public_a.shrink_to_fit();
    data.hint_h = load_hint_cache(
        paths, layout, stamp, data.seeds.server);
    data.mapping = load_mapping_cache(paths, layout, stamp);
    data.public_a = generate_public_a(data.seeds.server, layout);
    save_client_state(paths, layout, stamp, data.seeds, data.mapping);
    metrics.client_ms = elapsed_ms(client_begin);

    const long double hint_bytes = static_cast<long double>(kLweDimension)
        * static_cast<long double>(layout.row_bytes)
        * sizeof(std::uint32_t);
    const long double map_bytes = static_cast<long double>(
        mapping_payload_bytes(data.mapping));
    const long double seed_bytes = static_cast<long double>(
        data.seeds.server.size());
    metrics.server_to_client_kib = static_cast<double>(
        (hint_bytes + map_bytes + seed_bytes) / 1024.0L);

    save_performance_once(paths, layout, stamp, metrics);
    return metrics;
}


OfflineMetrics load_cached_offline(
    const CasePaths& paths,
    const Layout& layout,
    const DatasetStamp& stamp,
    OfflineData& data) {
    std::cout << "Offline cache found. Loading encoded DB, complete H, "
              << "PLA map, and seeds without repeating preprocessing...\n";
    std::uint64_t client_mapping_segments = 0;
    load_client_state(paths, layout, stamp,
                      data.seeds, client_mapping_segments);

    std::array<unsigned char, 32> server_seed_from_server{};
    std::uint64_t server_mapping_segments = 0;
    load_server_state(paths, layout, stamp,
                      server_seed_from_server, server_mapping_segments);
    require_true(server_seed_from_server == data.seeds.server,
                 "Client/server offline seeds disagree");
    require_true(server_mapping_segments == client_mapping_segments,
                 "Client/server mapping segment counts disagree");

    data.arranged = load_arranged_cache(paths, layout, stamp);
    data.hint_h = load_hint_cache(
        paths, layout, stamp, data.seeds.server);
    data.mapping = load_mapping_cache(paths, layout, stamp);
    require_true(data.mapping.segments.size() == client_mapping_segments,
                 "Loaded mapping segment count disagrees with state files");
    data.public_a = generate_public_a(data.seeds.server, layout);
    return load_performance(paths, layout, stamp);
}


} // namespace

const char* communication_label(std::size_t index) noexcept {
    static const char* labels[COMM_COUNT] = {
        "offline server->client (full H + PLA map + A seed)",
        "online client->server query",
        "online server->client answer"
    };
    return index < COMM_COUNT ? labels[index] : "unknown communication";
}


const char* timing_label(std::size_t index) noexcept {
    static const char* labels[TIME_COUNT] = {
        "offline server",
        "offline client",
        "online client query",
        "online server answer",
        "online client recover"
    };
    return index < TIME_COUNT ? labels[index] : "unknown timing";
}

} // namespace kpir_index

bool simulate_KPIR_index(std::uint64_t N,
                         std::size_t key_len,
                         std::size_t value_len,
                         std::vector<double>& comm,
                         std::vector<double>& time) {
    using namespace kpir_index;
    try {
        comm.assign(COMM_COUNT, 0.0);
        time.assign(TIME_COUNT, 0.0);

        const Layout layout = choose_layout(N, key_len, value_len);
        const CasePaths paths = make_case_paths(N, key_len, value_len);
        create_directories_or_throw(paths.directory);

        std::cout << "\n============================================================\n"
                  << "Starting KPIR_index simulation: N=" << N
                  << ", key_len=" << key_len << " B"
                  << ", value_len=" << value_len << " B\n"
                  << "p=2^8, q=2^32, LWE n=2^10=1024, "
                  << "s <- Z_q^1024, epsilon=4\n"
                  << "Database path: " << paths.database.string() << '\n';

        if (!std::filesystem::exists(paths.database)) {
            generate_database_file(paths, N, key_len, value_len);
        }
        const DatasetStamp stamp = dataset_stamp(paths.database);

        std::cout << "KPIR_index encoded matrix layout:\n"
                  << "  DB rows                    = " << layout.row_count << '\n'
                  << "  DB columns (bytes)         = " << layout.row_bytes << '\n'
                  << "  Central records per row    = "
                  << layout.elements_per_row << '\n'
                  << "  Repeated prefix records    = "
                  << kApproximationError << '\n'
                  << "  Repeated suffix records    = "
                  << kApproximationError << '\n'
                  << "  Encoded records per row    = "
                  << encoded_records_per_row(layout) << '\n'
                  << "  Bytes per key||value       = " << layout.record_len << '\n'
                  << "  Base padded records        = "
                  << layout.padded_records << '\n'
                  << "  Base padding bytes         = "
                  << layout.padding_bytes << '\n'
                  << "  Full client hint H         = " << kLweDimension
                  << " x " << layout.row_bytes << " uint32 values\n"
                  << "  Storage rule               : each row stores four "
                  << "preceding and four following records.\n";

        OfflineData offline;
        offline.layout = layout;
        OfflineMetrics offline_metrics;
        if (offline_cache_complete(paths)) {
            offline_metrics = load_cached_offline(
                paths, layout, stamp, offline);
        } else {
            offline_metrics = perform_first_offline(
                paths, layout, stamp, offline);
        }

        const std::uint64_t selected_index = choose_query_index(
            offline.seeds.client, N);
        const unsigned char* selected_record =
            sorted_record_in_encoded_database(
                offline.arranged, layout, selected_index);
        ByteVector query_key(selected_record,
                             selected_record + layout.key_len);

        std::cout << "\nClient selected an existing sorted key:\n"
                  << "  true sorted index          = " << selected_index << '\n'
                  << "  PLA mapping segments       = "
                  << offline.mapping.segments.size() << '\n';

        const Clock::time_point query_begin = Clock::now();
        const std::uint64_t approximate_index = extract_approximate_index(
            offline.mapping, load_key_be(query_key.data(), layout.key_len), N);
        const std::uint64_t approximation_error =
            approximate_index > selected_index
            ? approximate_index - selected_index
            : selected_index - approximate_index;
        const std::uint64_t selected_row =
            approximate_index / layout.elements_per_row;
        QueryState query_state = create_query(
            offline.public_a, layout, selected_row);
        time[TIME_ONLINE_CLIENT_QUERY] = round_six(
            elapsed_ms(query_begin));

        const bool mapping_correct =
            approximation_error <= kApproximationError;
        const bool row_coverage_correct = encoded_row_covers_index(
            layout, selected_row, selected_index);

        std::cout << "  approximate index          = " << approximate_index << '\n'
                  << "  absolute mapping error     = "
                  << approximation_error << '\n'
                  << "  selected encoded row       = " << selected_row << '\n'
                  << "  row covers true index      = "
                  << (row_coverage_correct ? "YES" : "NO") << '\n'
                  << "\n[Online query] Computing qu=-s*A+e+Delta*e_row...\n"
                  << "  A dimensions               = " << kLweDimension
                  << " x " << layout.row_count << '\n'
                  << "  query length               = " << layout.row_count
                  << " uint32 values\n";

        std::cout << "[Online answer] Computing qu(1 x "
                  << layout.row_count << ") x DB("
                  << layout.row_count << " x " << layout.row_bytes
                  << ") mod 2^32...\n";
        const Clock::time_point answer_begin = Clock::now();
        std::vector<std::uint32_t> answer = answer_query(
            offline.arranged, layout, query_state.query);
        time[TIME_ONLINE_SERVER_ANSWER] = round_six(
            elapsed_ms(answer_begin));

        std::cout << "[Online recover] Computing answer+s*H, decoding all "
                  << layout.row_bytes << " bytes, and matching the key...\n"
                  << "  H dimensions               = " << kLweDimension
                  << " x " << layout.row_bytes << '\n';
        const Clock::time_point recover_begin = Clock::now();
        ByteVector recovered_row = recover_row(
            offline.hint_h, layout, query_state, answer);
        const bool row_and_value_correct = verify_and_extract(
            offline.arranged, layout, selected_index, selected_row,
            query_key, recovered_row);
        time[TIME_ONLINE_CLIENT_RECOVER] = round_six(
            elapsed_ms(recover_begin));

        comm[COMM_OFFLINE_SERVER_TO_CLIENT] = round_six(
            offline_metrics.server_to_client_kib);
        comm[COMM_ONLINE_QUERY_CLIENT_TO_SERVER] = round_six(
            static_cast<double>(layout.row_count * sizeof(std::uint32_t))
            / 1024.0);
        comm[COMM_ONLINE_ANSWER_SERVER_TO_CLIENT] = round_six(
            static_cast<double>(layout.row_bytes * sizeof(std::uint32_t))
            / 1024.0);

        time[TIME_OFFLINE_SERVER] = round_six(offline_metrics.server_ms);
        time[TIME_OFFLINE_CLIENT] = round_six(offline_metrics.client_ms);

        const bool correct = mapping_correct
            && row_coverage_correct
            && row_and_value_correct;
        std::cout << "  mapping error <= epsilon   = "
                  << (mapping_correct ? "PASS" : "FAIL") << '\n'
                  << "  repeated-row coverage      = "
                  << (row_coverage_correct ? "PASS" : "FAIL") << '\n'
                  << "  overall correctness        = "
                  << (correct ? "PASS" : "FAIL") << '\n'
                  << "============================================================\n";
        return correct;
    } catch (const std::exception& error) {
        std::cerr << "KPIR_index simulation failed: "
                  << error.what() << '\n';
        comm.assign(kpir_index::COMM_COUNT, 0.0);
        time.assign(kpir_index::TIME_COUNT, 0.0);
        return false;
    }
}

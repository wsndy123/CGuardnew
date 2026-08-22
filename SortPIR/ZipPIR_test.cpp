#include "ZipPIR.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <openssl/rand.h>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(const Clock::time_point& begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

double round_six(double value) {
    return std::round(value * 1000000.0) / 1000000.0;
}

std::filesystem::path database_directory() {
#ifdef _WIN32
    return std::filesystem::path(
        L"C:\\Users\\DELL\\Desktop\\code\\data\\ZipPIR_data");
#else
    // Used only for non-Windows smoke tests.
    return std::filesystem::path("/tmp/KWPIR/test_data/ZipPIR_data");
#endif
}

std::filesystem::path database_path(std::uint64_t N, std::size_t len) {
    std::ostringstream name;
    name << "ZipPIR_" << N << '_' << len << ".txt";
    return database_directory() / name.str();
}

unsigned char hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return static_cast<unsigned char>(c - '0');
    }
    if (c >= 'a' && c <= 'f') {
        return static_cast<unsigned char>(10 + c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return static_cast<unsigned char>(10 + c - 'A');
    }
    throw std::runtime_error("Invalid hexadecimal character in ZipPIR database");
}

std::vector<unsigned char> read_generated_hex_database(std::ifstream& in,
                                                        std::uint64_t N,
                                                        std::size_t len) {
    if (N > std::numeric_limits<std::size_t>::max() / len) {
        throw std::overflow_error("Database is too large for this process");
    }
    std::vector<unsigned char> records(static_cast<std::size_t>(N) * len);
    std::string line;
    for (std::uint64_t i = 0; i < N; ++i) {
        if (!std::getline(in, line)) {
            throw std::runtime_error("ZipPIR database ended before N records were read");
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.size() != 2U * len) {
            throw std::runtime_error("A ZipPIR database record has the wrong hex length");
        }
        const std::size_t base = static_cast<std::size_t>(i) * len;
        for (std::size_t j = 0; j < len; ++j) {
            records[base + j] = static_cast<unsigned char>(
                (hex_value(line[2U * j]) << 4U)
                | hex_value(line[2U * j + 1U]));
        }
    }
    return records;
}

std::vector<unsigned char> read_decimal_database(std::ifstream& in,
                                                  std::uint64_t N,
                                                  std::size_t len) {
    if (N > std::numeric_limits<std::size_t>::max() / len) {
        throw std::overflow_error("Database is too large for this process");
    }
    const std::size_t count = static_cast<std::size_t>(N) * len;
    std::vector<unsigned char> records(count);
    for (std::size_t i = 0; i < count; ++i) {
        unsigned int value = 0;
        if (!(in >> value)) {
            throw std::runtime_error(
                "Decimal ZipPIR database does not contain N*len values");
        }
        if (value >= zippir::kPlaintextModulus) {
            throw std::runtime_error("A database value is outside Z_256");
        }
        records[i] = static_cast<unsigned char>(value);
    }
    return records;
}

std::vector<unsigned char> load_database(const std::filesystem::path& path,
                                         std::uint64_t N,
                                         std::size_t len) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open existing ZipPIR database file");
    }
    std::vector<char> io_buffer(1U << 20);
    in.rdbuf()->pubsetbuf(io_buffer.data(),
                          static_cast<std::streamsize>(io_buffer.size()));

    std::string first_line;
    if (!std::getline(in, first_line)) {
        throw std::runtime_error("ZipPIR database file is empty");
    }
    if (!first_line.empty() && first_line.back() == '\r') {
        first_line.pop_back();
    }

    std::istringstream header(first_line);
    std::string marker;
    std::uint64_t file_N = 0;
    std::size_t file_len = 0;
    header >> marker >> file_N >> file_len;
    if (marker == "ZIPPIR_HEX_V1") {
        if (file_N != N || file_len != len) {
            throw std::runtime_error(
                "ZipPIR database header does not match N and len");
        }
        return read_generated_hex_database(in, N, len);
    }

    in.clear();
    in.seekg(0, std::ios::beg);
    return read_decimal_database(in, N, len);
}

void random_bytes(unsigned char* output, std::size_t size) {
    constexpr std::size_t kChunk = 1U << 20;
    std::size_t offset = 0;
    while (offset < size) {
        const std::size_t take = std::min(kChunk, size - offset);
        if (RAND_bytes(output + offset, static_cast<int>(take)) != 1) {
            throw paillier_my::OpenSSLError("RAND_bytes(database) failed");
        }
        offset += take;
    }
}

std::vector<unsigned char> generate_and_save_database(
    const std::filesystem::path& path,
    std::uint64_t N,
    std::size_t len) {
    if (N > std::numeric_limits<std::size_t>::max() / len) {
        throw std::overflow_error("Database is too large for this process");
    }
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        throw std::runtime_error(
            "Unable to create ZipPIR_data directory: " + ec.message());
    }

    std::vector<unsigned char> records(static_cast<std::size_t>(N) * len);
    random_bytes(records.data(), records.size());

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to create ZipPIR database file");
    }
    std::vector<char> io_buffer(1U << 20);
    out.rdbuf()->pubsetbuf(io_buffer.data(),
                           static_cast<std::streamsize>(io_buffer.size()));
    out << "ZIPPIR_HEX_V1 " << N << ' ' << len << '\n';
    static constexpr char kHex[] = "0123456789abcdef";
    std::string line(2U * len + 1U, '\n');
    for (std::uint64_t i = 0; i < N; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * len;
        for (std::size_t j = 0; j < len; ++j) {
            const unsigned char value = records[base + j];
            line[2U * j] = kHex[value >> 4U];
            line[2U * j + 1U] = kHex[value & 0x0FU];
        }
        out.write(line.data(), static_cast<std::streamsize>(line.size()));
    }
    if (!out) {
        throw std::runtime_error("Writing ZipPIR database file failed");
    }
    return records;
}

std::uint64_t sample_row(std::uint64_t row_count) {
    std::uint64_t random_value = 0;
    if (RAND_bytes(reinterpret_cast<unsigned char*>(&random_value),
                   sizeof(random_value)) != 1) {
        throw paillier_my::OpenSSLError("RAND_bytes(query row) failed");
    }
    return random_value % row_count;
}

void set_communication(const zippir::ZipPIRParameters& params,
                       std::vector<double>& comm) {
    comm.assign(zippir::COMM_COUNT, 0.0);
    const double plaintext_bytes = params.paillier_bits / 8.0;
    const double ciphertext_bytes = 2.0 * plaintext_bytes;

    // One-time public key n plus a 128-bit PRG seed: 384+16=400 B for
    // the production 3072-bit Paillier configuration.
    comm[zippir::COMM_SETUP_C2S] = (plaintext_bytes + 16.0) / 1024.0;
    comm[zippir::COMM_QUERY_OFFSETS_C2S]
        = (static_cast<double>(params.lwe_n) * plaintext_bytes) / 1024.0;
    comm[zippir::COMM_QUERY_LWE_C2S]
        = (static_cast<double>(params.row_count) * sizeof(std::uint32_t))
        / 1024.0;
    comm[zippir::COMM_RESPONSE_PLAINTEXT_S2C]
        = (static_cast<double>(params.packed_response_count) * plaintext_bytes)
        / 1024.0;
    comm[zippir::COMM_HINT_CIPHERTEXT_S2C]
        = (static_cast<double>(params.packed_response_count) * ciphertext_bytes)
        / 1024.0;
    comm[zippir::COMM_ONLINE_TOTAL]
        = comm[zippir::COMM_QUERY_OFFSETS_C2S]
        + comm[zippir::COMM_QUERY_LWE_C2S]
        + comm[zippir::COMM_RESPONSE_PLAINTEXT_S2C]
        + comm[zippir::COMM_HINT_CIPHERTEXT_S2C];
    comm[zippir::COMM_TOTAL_WITH_SETUP]
        = comm[zippir::COMM_ONLINE_TOTAL] + comm[zippir::COMM_SETUP_C2S];
    for (double& value : comm) {
        value = round_six(value);
    }
}

} // namespace

bool simulate_ZipPIR(std::uint64_t N,
                     std::size_t len,
                     std::vector<double>& comm,
                     std::vector<double>& timm) {
    const auto whole_begin = Clock::now();
    timm.assign(zippir::TIME_COUNT, 0.0);
    comm.assign(zippir::COMM_COUNT, 0.0);

    try {
        std::cout << "\n============================================================\n"
                  << "Starting row-query ZipPIR simulation: N=" << N
                  << ", len=" << len << " B\n"
                  << "p=2^8, q=2^32, LWE n=" << zippir::kLweDimension
                  << ", secret s <- {0,1}^n, Paillier="
                  << zippir::kPaillierBits << " bits\n"
                  << "Database path: " << database_path(N, len).string() << "\n";

        const auto io_begin = Clock::now();
        const std::filesystem::path data_path = database_path(N, len);
        std::vector<unsigned char> records;
        if (std::filesystem::exists(data_path)) {
            std::cout << "Loading existing database file...\n";
            records = load_database(data_path, N, len);
        } else {
            std::cout << "Database file does not exist. Generating N random "
                      << len << "-byte records over Z_256 and saving them...\n";
            records = generate_and_save_database(data_path, N, len);
        }

        zippir::ZipPIRParameters params
            = zippir::ZipPIRParameters::create(N, len, zippir::kPaillierBits);
        std::cout << "Arranging records as a nearly square 8-bit matrix...\n"
                  << "  DB rows              = " << params.row_count << "\n"
                  << "  DB columns (bytes)   = " << params.row_bytes << "\n"
                  << "  Elements per row     = " << params.elements_per_row << "\n"
                  << "  Bytes per element    = " << params.record_length << "\n"
                  << "  Matrix entries       = uint8 in [0,255] = Z_256\n"
                  << "  Padded records       = " << params.padded_record_count << "\n"
                  << "  Padding bytes        = " << params.padding_plaintexts << "\n"
                  << "  Requirement checked : every element's " << len
                  << " bytes are contiguous in one row.\n"
                  << "  Mod-switched slot bits = " << params.slot_bits << "\n"
                  << "  R modulus             = 2^" << params.slot_bits << "\n"
                  << "  q->R right shift      = " << params.q_to_r_shift << " bits\n"
                  << "  Packed output slots   = " << params.packed_slots
                  << " per Paillier plaintext\n"
                  << "  Secret-key domain     = {0,1}^" << params.lwe_n << "\n"
                  << "  Paillier responses    = "
                  << params.packed_response_count << "\n";

        const auto database_hash = zippir::sha256_bytes(records);
        std::vector<unsigned char> arranged
            = zippir::arrange_records_as_near_square_rows(records, params);
        records.clear();
        records.shrink_to_fit();

        const std::uint64_t target_row = sample_row(params.row_count);
        const std::size_t row_offset = static_cast<std::size_t>(
            target_row * params.row_bytes);
        std::vector<unsigned char> expected_row(
            arranged.begin() + static_cast<std::ptrdiff_t>(row_offset),
            arranged.begin() + static_cast<std::ptrdiff_t>(
                row_offset + params.row_bytes));
        const std::uint64_t first_record = target_row * params.elements_per_row;
        const std::uint64_t real_records_in_row = first_record >= N ? 0ULL
            : std::min<std::uint64_t>(params.elements_per_row, N - first_record);
        std::cout << "Selected row             = " << target_row << "\n"
                  << "First record in row       = " << first_record << "\n"
                  << "Real records in this row  = " << real_records_in_row << "\n"
                  << "Bytes that must all match = " << params.row_bytes << "\n";

        timm[zippir::TIME_DATABASE_IO_AND_LAYOUT] = elapsed_ms(io_begin);

        zippir::ZipPIRProtocol protocol(
            params, std::move(arranged), database_hash, database_directory());

        protocol.client_setup();
        timm[zippir::TIME_CLIENT_SETUP] = protocol.client_setup_ms();

        protocol.server_global_hint();
        timm[zippir::TIME_SERVER_GLOBAL_HINT_AXDB] = protocol.global_hint_ms();

        protocol.server_compressed_hint();
        timm[zippir::TIME_SERVER_COMPRESSED_HINT]
            = protocol.compressed_hint_ms();

        protocol.client_decrypt_hint();
        timm[zippir::TIME_CLIENT_HINT_DECRYPT] = protocol.hint_decrypt_ms();

        zippir::ZipPIRQuery query = protocol.client_query_row(target_row);
        timm[zippir::TIME_CLIENT_QUERY] = protocol.client_query_ms();

        zippir::ZipPIRServerResponse response = protocol.server_answer(query);
        timm[zippir::TIME_SERVER_QUERY_TIMES_DB]
            = response.query_times_db_ms;
        timm[zippir::TIME_SERVER_OFFSET_TO_RNS]
            = response.offset_to_rns_ms;
        timm[zippir::TIME_SERVER_HINT_RNS_DOT]
            = response.hint_rns_dot_ms;
        timm[zippir::TIME_SERVER_RNS_RECONSTRUCT]
            = response.rns_reconstruct_ms;
        timm[zippir::TIME_SERVER_HINT_TIMES_OFFSET]
            = response.hint_times_offset_ms;
        timm[zippir::TIME_SERVER_ONLINE_TOTAL]
            = response.query_times_db_ms + response.hint_times_offset_ms;

        std::vector<unsigned char> recovered_row
            = protocol.client_extract_full_row(response);
        timm[zippir::TIME_CLIENT_EXTRACT] = protocol.client_extract_ms();

        const auto verify_begin = Clock::now();
        bool correct = recovered_row.size() == expected_row.size();
        std::size_t mismatch_count = 0;
        std::size_t first_mismatch = std::numeric_limits<std::size_t>::max();
        if (correct) {
            for (std::size_t i = 0; i < expected_row.size(); ++i) {
                if (recovered_row[i] != expected_row[i]) {
                    if (first_mismatch == std::numeric_limits<std::size_t>::max()) {
                        first_mismatch = i;
                    }
                    ++mismatch_count;
                }
            }
            correct = mismatch_count == 0;
        }
        timm[zippir::TIME_VERIFY_FULL_ROW] = elapsed_ms(verify_begin);
        timm[zippir::TIME_WHOLE_SIMULATION] = elapsed_ms(whole_begin);

        set_communication(params, comm);
        for (double& value : timm) {
            value = round_six(value);
        }

        std::cout << "\nFull-row correctness verification: "
                  << (correct ? "PASS" : "FAIL") << "\n"
                  << "  Verified bytes = " << expected_row.size() << "\n"
                  << "  Mismatches      = " << mismatch_count << "\n";
        if (!correct && first_mismatch != std::numeric_limits<std::size_t>::max()) {
            std::cout << "  First mismatch  = byte " << first_mismatch
                      << ", expected="
                      << static_cast<unsigned int>(expected_row[first_mismatch])
                      << ", recovered="
                      << static_cast<unsigned int>(recovered_row[first_mismatch])
                      << "\n";
        }
        std::cout << "Simulation result: N=" << N << ", len=" << len
                  << " B, DB=" << params.row_count << " x " << params.row_bytes
                  << ", row=" << target_row << ", correctness="
                  << (correct ? "PASS" : "FAIL") << "\n"
                  << "============================================================\n";
        return correct;
    } catch (const std::exception& ex) {
        timm[zippir::TIME_WHOLE_SIMULATION]
            = round_six(elapsed_ms(whole_begin));
        std::cerr << "simulate_ZipPIR(N=" << N << ", len=" << len
                  << ") failed: " << ex.what() << '\n';
        return false;
    }
}

int ZipPIRmain() {
    bool all_correct = true;
    std::cout << std::fixed << std::setprecision(6);

    const char* smoke_value = std::getenv("PIR_SMOKE_TEST");
    const bool smoke_test = smoke_value != nullptr
        && std::string(smoke_value) != "0";
    std::vector<std::uint64_t> sizes;
    std::vector<std::size_t> lengths;

    if (smoke_test) {
        std::cout << "PIR_SMOKE_TEST enabled: running one small AVX2 case.\n";
        sizes = {1ULL << 10};
        lengths = {16U};
    } else {
#ifdef ZIPPIR_QUICK_TEST_ONLY
        sizes = {1ULL << 18};
        lengths = {16U};
#else
        sizes = {1ULL << 16, 1ULL << 18, 1ULL << 20, 1ULL << 22};
        lengths = {16U, 32U};
#endif
    }

    for (std::size_t len : lengths) {
        for (std::uint64_t N : sizes) {
            std::vector<double> comm;
            std::vector<double> timm;
            const bool correct = simulate_ZipPIR(N, len, comm, timm);
            all_correct = all_correct && correct;

            std::cout << "Communication (KB, six decimal places):\n";
            for (std::size_t i = 0; i < comm.size(); ++i) {
                std::cout << "  " << zippir::communication_label(i)
                          << " = " << comm[i] << '\n';
            }
            std::cout << "Timing (ms, six decimal places):\n";
            for (std::size_t i = 0; i < timm.size(); ++i) {
                std::cout << "  " << zippir::timing_label(i)
                          << " = " << timm[i] << '\n';
            }
            std::cout << "------------------------------------------------------------\n";
        }
    }
    return all_correct ? 0 : 1;
}

#ifdef ZIPPIR_STANDALONE_MAIN
int main() {
    return ZipPIRmain();
}
#endif

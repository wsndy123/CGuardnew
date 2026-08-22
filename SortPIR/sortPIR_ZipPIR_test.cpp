#include "sortPIR_ZipPIR.h"

#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int sortPIR_ZipPIRmain() {
    const char* smoke_value = std::getenv("PIR_SMOKE_TEST");
    const bool smoke_test = smoke_value != nullptr
        && std::string(smoke_value) != "0";

    const std::vector<std::uint64_t> database_sizes = smoke_test
        ? std::vector<std::uint64_t>{1ULL << 10}
        : std::vector<std::uint64_t>{
            1ULL << 16, 1ULL << 18, 1ULL << 20, 1ULL << 22};
    const std::size_t key_len = 8;
    const std::vector<std::size_t> value_lengths = smoke_test
        ? std::vector<std::size_t>{24}
        : std::vector<std::size_t>{24, 56, 120, 248};

    bool all_correct = true;
    std::cout << std::fixed << std::setprecision(6);
    if (smoke_test) {
        std::cout << "PIR_SMOKE_TEST enabled: running one small AVX2 case.\n";
    }

    for (std::uint64_t N : database_sizes) {
        for (std::size_t value_len : value_lengths) {
            std::vector<double> comm;
            std::vector<double> time;
            const bool correct = simulate_sortPIR_ZipPIR(
                N, key_len, value_len, comm, time);
            all_correct = all_correct && correct;    

            std::cout << "\n================ SortPIR-ZipPIR result ================\n"
                      << "N=" << N
                      << ", key_len=" << key_len << " B"
                      << ", value_len=" << value_len << " B"
                      << ", correctness=" << (correct ? "PASS" : "FAIL")
                      << "\nCommunication (KiB):\n";
            for (std::size_t i = 0; i < comm.size(); ++i) {
                std::cout << "  " << sortpir_zippir::communication_label(i)
                          << " = " << comm[i] << '\n';
            }
            std::cout << "Timing (ms):\n";
            for (std::size_t i = 0; i < time.size(); ++i) {
                std::cout << "  " << sortpir_zippir::timing_label(i)
                          << " = " << time[i] << '\n';
            }
            std::cout << "========================================================\n";
        }
    }

    return all_correct ? 0 : 1;
}

#ifdef SORTPIR_ZIPPIR_STANDALONE_MAIN
int main() {
    return sortPIR_ZipPIRmain();
}
#endif

#include "sortPIR_SimplePIR.h"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int sortPIR_SimplePIRmain() {
    const std::uint64_t database_sizes[] = {
        1ULL << 16,
        1ULL << 18,
        1ULL << 20,
        1ULL << 22
    };
    const std::size_t key_len = 8;
    const std::size_t value_lengths[] = { 24, 56, 120, 248 };

    bool all_correct = true;
    std::cout << std::fixed << std::setprecision(6);

    for (std::uint64_t N : database_sizes) {
        for (std::size_t value_len : value_lengths) {
            std::vector<double> comm;
            std::vector<double> time;
            const bool correct = simulate_sortPIR_SimplePIR(
                N, key_len, value_len, comm, time);
            all_correct = all_correct && correct;

            std::cout
                << "\n=============== SortPIR-SimplePIR result ===============\n"
                << "N=" << N
                << ", key_len=" << key_len << " B"
                << ", value_len=" << value_len << " B"
                << ", correctness=" << (correct ? "PASS" : "FAIL")
                << "\nCommunication (KiB):\n";

            for (std::size_t i = 0; i < comm.size(); ++i) {
                std::cout << "  "
                    << sortpir_simplepir::communication_label(i)
                    << " = " << comm[i] << '\n';
            }

            std::cout << "Timing (ms):\n";
            for (std::size_t i = 0; i < time.size(); ++i) {
                std::cout << "  "
                    << sortpir_simplepir::timing_label(i)
                    << " = " << time[i] << '\n';
            }
            std::cout
                << "========================================================\n";
        }
    }

    return all_correct ? 0 : 1;
}

#ifdef SORTPIR_SIMPLEPIR_STANDALONE_MAIN
int main() {
    return sortPIR_SimplePIRmain();
}
#endif

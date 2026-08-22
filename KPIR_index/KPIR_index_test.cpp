#include "KPIR_index.h"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int KPIR_indexmain() {
    const std::uint64_t database_sizes[] = {
        1ULL << 16,
        1ULL << 18,
        1ULL << 20,
        1ULL << 22
    };
    const std::size_t key_len = 8;
    const std::size_t value_lengths[] = {24, 56, 120, 248};

    bool all_correct = true;
    std::cout << std::fixed << std::setprecision(6);

    for (std::uint64_t N : database_sizes) {
        for (std::size_t value_len : value_lengths) {
            std::vector<double> comm;
            std::vector<double> time;
            const bool correct = simulate_KPIR_index(
                N, key_len, value_len, comm, time);
            all_correct = all_correct && correct;

            std::cout
                << "\n========== KPIR_index float64-H result =============\n"
                << "N=" << N
                << ", key_len=" << key_len << " B"
                << ", value_len=" << value_len << " B"
                << ", epsilon=" << kpir_index::kApproximationError
                << ", correctness=" << (correct ? "PASS" : "FAIL")
                << "\nCommunication (KiB):\n";

            for (std::size_t i = 0; i < comm.size(); ++i) {
                std::cout << "  "
                          << kpir_index::communication_label(i)
                          << " = " << comm[i] << '\n';
            }

            std::cout << "Timing (ms):\n";
            for (std::size_t i = 0; i < time.size(); ++i) {
                std::cout << "  "
                          << kpir_index::timing_label(i)
                          << " = " << time[i] << '\n';
            }
            std::cout
                << "====================================================\n";
        }
    }

    return all_correct ? 0 : 1;
}

#ifdef KPIR_INDEX_STANDALONE_MAIN
int main(int argc, char* argv[]) {
    /*
    if (argc > 1 && std::string(argv[1]) == "--smoke") {
        std::vector<double> comm;
        std::vector<double> time;
        std::cout << "Running the KPIR_index smoke test...\n";
        const bool correct = simulate_KPIR_index(
            1ULL << 10, 8, 24, comm, time);
        std::cout << "\nKPIR_index smoke test: "
                  << (correct ? "PASS" : "FAIL") << '\n';
        return correct ? 0 : 1;
    }*/
    return KPIR_indexmain();
}
#endif

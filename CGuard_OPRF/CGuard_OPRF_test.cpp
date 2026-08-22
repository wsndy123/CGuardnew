#include "CGuard_OPRF.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <vector>

int CGuard_OPRFmain() {
    const std::uint64_t sizes[] = {
        1ULL << 16,
        1ULL << 18,
        1ULL << 20,
        1ULL << 22
    };
    const std::size_t hash_counts[] = {8U, 16U};
    bool all_correct = true;

    std::cout << std::fixed << std::setprecision(6);
    for (std::uint64_t N : sizes) {
        for (std::size_t t : hash_counts) {
            try {
                cguard_oprf::CGuardOPRFMetrics metrics;
                const bool correct = cguard_oprf::simulate_CGuard_OPRF(
                    N, t, metrics);
                all_correct = all_correct && correct;

                std::cout
                    << "\n================ CGuard_OPRF result ================\n"
                    << "N = " << N << "\n"
                    << "credential u||p = 256 bits\n"
                    << "OPRF length = 256 bits\n"
                    << "t = " << t << "\n"
                    << "leaked query = "
                    << (metrics.leaked_query_correct ? "PASS" : "FAIL")
                    << "\nabsent query = "
                    << (metrics.absent_query_correct ? "PASS" : "FAIL")
                    << "\noverall correctness = "
                    << (correct ? "PASS" : "FAIL") << "\n\n"
                    << "Offline phase:\n"
                    << "  server runtime = "
                    << metrics.offline_server_ms << " ms\n"
                    << "  client runtime = "
                    << metrics.offline_client_ms << " ms\n"
                    << "  server -> client communication = "
                    << metrics.offline_server_to_client_kib << " KiB\n\n"
                    << "Online phase (LEAKED query only):\n"
                    << "  rounds = " << metrics.online_rounds << "\n"
                    << "  client -> server communication = "
                    << metrics.online_client_to_server_kib << " KiB\n"
                    << "  server -> client communication = "
                    << metrics.online_server_to_client_kib << " KiB\n"
                    << "  total communication = "
                    << metrics.online_total_communication_kib << " KiB\n"
                    << "  client query runtime = "
                    << metrics.online_client_query_ms << " ms\n"
                    << "  server answer runtime = "
                    << metrics.online_server_answer_ms << " ms\n"
                    << "  client recover runtime = "
                    << metrics.online_client_recover_ms << " ms\n"
                    << "  total online runtime = "
                    << metrics.online_total_ms << " ms\n\n"
                    << "OPRF interaction:\n"
                    << "  total runtime = "
                    << metrics.oprf_total_ms << " ms\n"
                    << "  total communication = "
                    << metrics.oprf_total_communication_kib << " KiB\n"
                    << "=====================================================\n";
            } catch (const std::exception& error) {
                all_correct = false;
                std::cerr << "\nCGuard_OPRF failed for N=" << N
                          << ", t=" << t << ": "
                          << error.what() << "\n";
            }
        }
    }

    std::cout << "\nCGuard_OPRF complete test result = "
              << (all_correct ? "PASS" : "FAIL") << "\n";
    return all_correct ? 0 : 1;
}

#ifdef CGUARD_OPRF_STANDALONE_MAIN
int main() {
    return CGuard_OPRFmain();
}
#endif

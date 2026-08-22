#include "CGuard_AMS.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>

int CGuard_AMSmain() {
    const std::uint64_t sizes[] = {
        1ULL << 16,
        1ULL << 18,
        1ULL << 20,
        1ULL << 22
    };
    const std::size_t extension_degrees[] = {8U, 16U};
    bool all_correct = true;
    std::cout << std::fixed << std::setprecision(6);

    for (std::uint64_t N : sizes) {
        for (std::size_t t : extension_degrees) {
            try {
                cguard_ams::CGuardAMSMetrics metrics;
                const bool correct = cguard_ams::simulate_CGuard_AMS(
                    N, t, metrics);
                all_correct = all_correct && correct;

                std::cout
                    << "\n================ CGuard_AMS result ================\n"
                    << "N = " << N << "\n"
                    << "OPRF length = 256 bits\n"
                    << "extension degree t = " << t << "\n"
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
                    << metrics.offline_server_to_client_kib << " KiB\n"
                    << "  client -> server packing key = "
                    << metrics.offline_client_to_server_packing_key_kib
                    << " KiB\n\n"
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
                    << metrics.oprf_total_communication_kib << " KiB\n\n"
                    << "Packing diagnostics:\n"
                    << "  ring degree = "
                    << cguard_ams::kPackingRingDegree << "\n"
                    << "  Galois keys = "
                    << metrics.packing_galois_keys << "\n"
                    << "  RLWE response ciphertexts = "
                    << metrics.seal_response_ciphertexts << "\n"
                    << "  threshold-only false-positive probability = "
                    << std::scientific
                    << static_cast<double>(
                        metrics.threshold_false_positive_probability)
                    << std::fixed << "\n"
                    << "===================================================\n";
            } catch (const std::exception& error) {
                all_correct = false;
                std::cerr << "\nCGuard_AMS failed for N=" << N
                          << ", t=" << t << ": "
                          << error.what() << "\n";
            }
        }
    }

    std::cout << "\nCGuard_AMS complete test result = "
              << (all_correct ? "PASS" : "FAIL") << "\n";
    return all_correct ? 0 : 1;
}

#ifdef CGUARD_AMS_STANDALONE_MAIN
int main() {
    return CGuard_AMSmain();
}
#endif

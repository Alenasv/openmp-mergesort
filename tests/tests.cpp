#include "mergesort.hpp"
#include "pmerge.hpp"

#include <omp.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
void check_pmerge(const std::vector<std::vector<int>>& inputs, int available) {
    int merge_checks = 0;
    int sort_checks = 0;
    for (const auto& input : inputs) {
        const auto size = static_cast<int>(input.size());
        std::vector<int> buffer(size);
        std::vector<int> expected(size);
        for (int middle : {0, std::min(1, size), size / 2, std::max(0, size - 1), size}) {
            auto halves = input;
            const auto split = halves.begin() + middle;
            std::sort(halves.begin(), split);
            std::sort(split, halves.end());
            std::merge(halves.begin(), split, split, halves.end(), expected.begin());
            for (int threads : {1, 2, 4, 8}) {
                if (threads > available) continue;
                for (int cutoff : {1, 16, 256, 4096}) {
                    if (run_pmerge(halves, buffer, middle, threads, cutoff) != threads
                        || buffer != expected) {
                        throw std::runtime_error("P-MERGE: n=" + std::to_string(size)
                            + ", граница=" + std::to_string(middle)
                            + ", потоки=" + std::to_string(threads)
                            + ", порог=" + std::to_string(cutoff));
                    }
                    ++merge_checks;
                }
            }
        }

        expected = input;
        std::sort(expected.begin(), expected.end());
        for (int threads : {1, 2, 4, 8}) {
            if (threads > available) continue;
            for (int sort_cutoff : {2, 16, 4096}) {
                for (int merge_cutoff : {1, 16, 256, 4096}) {
                    auto data = input;
                    if (run_pmerge_sort(data, buffer, threads, sort_cutoff, merge_cutoff)
                        != threads || data != expected) {
                        throw std::runtime_error("P-MERGE-SORT: n=" + std::to_string(size)
                            + ", потоки=" + std::to_string(threads)
                            + ", sort_cutoff=" + std::to_string(sort_cutoff)
                            + ", merge_cutoff=" + std::to_string(merge_cutoff));
                    }
                    ++sort_checks;
                }
            }
        }
    }
    std::cout << "Проверок P-MERGE: " << merge_checks
              << ", P-MERGE-SORT: " << sort_checks << '\n';
}
}

int run_tests() {
    const int minimum = std::numeric_limits<int>::min();
    const int maximum = std::numeric_limits<int>::max();
    std::vector<std::vector<int>> inputs{
        {}, {7}, {4, 4, 4, 4}, {4, 1, 4, 1, 4}, {-3, -9, -1, -3},
        {maximum, minimum, 0, maximum, minimum}, {-2, -1, 0, 1, 2}, {5, 4, 3, 2, 1}
    };
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> value(-1000, 1000);
    for (int size : {2, 3, 16, 17, 255, 256, 257, 4095, 4096, 4097, 10000}) {
        std::vector<int> input(size);
        for (auto& element : input) element = value(generator);
        inputs.push_back(input);
    }

    int passed = 0;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const auto& input = inputs[index];
        auto expected = input;
        std::sort(expected.begin(), expected.end());
        auto data = input;
        std::vector<int> buffer(input.size());
        sequential(data.data(), buffer.data(), 0, static_cast<int>(data.size()));
        if (data != expected) {
            throw std::runtime_error("Последовательный тест " + std::to_string(index));
        }
        ++passed;
        for (int threads : {1, 2, 4, 8}) {
            if (threads > std::min(omp_get_num_procs(), omp_get_thread_limit())) continue;
            for (int cutoff : {1, 2, 16, 256, 1024, 4096, 16384, 65536, 262144, 1000000}) {
                data = input;
                const int actual = run_parallel(data, buffer, threads, cutoff);
                if (data != expected || actual != threads) {
                    throw std::runtime_error("Параллельный тест " + std::to_string(index)
                        + ", потоков: " + std::to_string(actual) + "/" + std::to_string(threads)
                        + ", cutoff: " + std::to_string(cutoff));
                }
                ++passed;
            }
        }
    }
    std::cout << "Наборов: " << inputs.size() << ", проверок со std::sort: " << passed << '\n';
    std::vector<int> reverse(8193);
    for (std::size_t i = 0; i < reverse.size(); ++i) reverse[i] = -static_cast<int>(i);
    inputs.push_back(reverse);
    inputs.emplace_back(4097, maximum);
    for (int size : {15, 4098}) {
        std::vector<int> input(size);
        for (auto& element : input) element = value(generator);
        inputs.push_back(input);
    }
    check_pmerge(inputs, std::min(omp_get_num_procs(), omp_get_thread_limit()));
    return 0;
}

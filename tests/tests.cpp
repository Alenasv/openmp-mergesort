#include "mergesort.hpp"

#include <omp.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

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
    return 0;
}

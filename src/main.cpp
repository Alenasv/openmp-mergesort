#include "mergesort.hpp"
#include "pmerge.hpp"

#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int repeats = 15;
constexpr int seed = 42;
constexpr int reference_size = 1000000;
constexpr int reference_cutoff = 4096;
constexpr int comparison_merge_cutoff = 16384;

struct Input {
    std::vector<int> original, expected, data, buffer;

    explicit Input(int size) : original(size), data(size), buffer(size) {
        std::mt19937 generator(seed);
        std::uniform_int_distribution<int> value(-1000000, 1000000);
        for (auto& element : original) element = value(generator);
        expected = original;
        std::sort(expected.begin(), expected.end());
    }
};

struct Configuration {
    std::size_t input_index;
    int threads = 0;
    int cutoff = 0;
    int merge_cutoff = 0;
    int actual_threads = 0;
    std::array<double, repeats> samples{};
    std::array<int, repeats> positions{};
};

struct Statistics {
    double median, q1, q3;
};

Statistics summarize(const Configuration& config) {
    auto sorted = config.samples;
    std::sort(sorted.begin(), sorted.end());
    return {sorted[7], (sorted[3] + sorted[4]) / 2, (sorted[10] + sorted[11]) / 2};
}

int count_tasks(int size, int cutoff) {
    if (size <= cutoff) return 0;
    return 2 + count_tasks(size / 2, cutoff) + count_tasks(size - size / 2, cutoff);
}

double measure(Input& input, Configuration& config) {
    std::copy(input.original.begin(), input.original.end(), input.data.begin());
    const auto size = static_cast<int>(input.data.size());
    int actual = 1;
    const auto start = Clock::now();
    if (config.threads == 0) {
        sequential(input.data.data(), input.buffer.data(), 0, size);
    } else if (config.merge_cutoff == 0) {
        actual = run_parallel(input.data, input.buffer, config.threads, config.cutoff);
    } else {
        actual = run_pmerge_sort(input.data, input.buffer, config.threads,
                                 config.cutoff, config.merge_cutoff);
    }
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    if (input.data != input.expected) {
        throw std::runtime_error("Результат отличается от std::sort");
    }
    if (config.actual_threads != 0 && config.actual_threads != actual) {
        throw std::runtime_error("Размер команды OpenMP изменился между запусками");
    }
    config.actual_threads = actual;
    if (!(elapsed.count() > 0)) {
        throw std::runtime_error("Таймер вернул неположительный интервал");
    }
    return elapsed.count();
}

void write_results(const std::filesystem::path& path, const std::vector<Input>& inputs,
                   const std::vector<Configuration>& configs, const std::string& policy,
                   bool merge_series) {
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(path);
    csv << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "implementation,size,requested_threads,actual_threads,"
        << (merge_series ? "sort_cutoff,merge_cutoff," : "cutoff,")
        << "median_seconds,q1_seconds,q3_seconds,iqr_seconds,speedup,efficiency,"
        << (merge_series ? "sort_tasks," : "tasks,") << "wait_policy";
    for (int i = 1; i <= repeats; ++i) csv << ",run" << i << "_seconds";
    for (int i = 1; i <= repeats; ++i) csv << ",run" << i << "_position";
    csv << '\n';

    std::vector<double> baselines(inputs.size());
    for (const auto& config : configs) {
        if (config.threads == 0) baselines[config.input_index] = summarize(config).median;
    }
    for (const auto& config : configs) {
        const auto stats = summarize(config);
        const auto size = static_cast<int>(inputs[config.input_index].original.size());
        const bool parallel = config.threads != 0;
        const double speedup = baselines[config.input_index] / stats.median;
        const char* implementation = !parallel ? "sequential"
                                    : config.merge_cutoff > 0 ? "pmerge_sort" : "parallel";
        csv << implementation << ',' << size << ','
            << (parallel ? config.threads : 1) << ',' << config.actual_threads << ',';
        if (parallel) csv << config.cutoff;
        if (merge_series) {
            csv << ',';
            if (config.merge_cutoff > 0) csv << config.merge_cutoff;
        }
        csv << ',' << stats.median << ',' << stats.q1 << ',' << stats.q3 << ','
            << stats.q3 - stats.q1 << ',' << speedup << ','
            << speedup / config.actual_threads << ','
            << (parallel ? count_tasks(size, config.cutoff) : 0) << ',' << policy;
        for (double sample : config.samples) csv << ',' << sample;
        for (int position : config.positions) csv << ',' << position;
        csv << '\n';
    }
    csv.close();
}

void run_experiment(const char* filename, std::vector<Input>& inputs,
                    std::vector<Configuration>& configs, const std::string& policy,
                    bool merge_series = false) {
    std::vector<std::size_t> order(configs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 generator(seed);
    for (int round = -1; round < repeats; ++round) {
        std::shuffle(order.begin(), order.end(), generator);
        for (std::size_t position = 0; position < order.size(); ++position) {
            auto& config = configs[order[position]];
            const double elapsed = measure(inputs[config.input_index], config);
            if (round >= 0) {
                config.samples[round] = elapsed;
                config.positions[round] = static_cast<int>(position) + 1;
            }
        }
    }
    write_results(std::filesystem::path("results") / filename, inputs, configs,
                  policy, merge_series);
    std::cout << "Сохранено: " << filename << std::endl;
}

void describe_clock() {
    static_assert(Clock::is_steady);
    using Nanoseconds = std::chrono::duration<double, std::nano>;
    const auto nominal = Nanoseconds(Clock::duration(1)).count();
    auto shortest = Clock::duration::max();
    auto previous = Clock::now();
    for (int i = 0; i < 20000; ++i) {
        const auto now = Clock::now();
        if (now > previous) shortest = std::min(shortest, now - previous);
        previous = now;
    }
    if (shortest == Clock::duration::max()) {
        throw std::runtime_error("Не удалось измерить шаг steady_clock");
    }
    std::cout << "steady_clock: номинальный шаг " << nominal
              << " нс, минимальный наблюдаемый положительный интервал "
              << Nanoseconds(shortest).count() << " нс\n";
}

void scaling_experiment(int available, const std::string& policy, bool compare) {
    std::vector<Input> inputs;
    std::vector<Configuration> configs;
    for (int size : {100000, reference_size, 4000000}) {
        const auto index = inputs.size();
        inputs.emplace_back(size);
        configs.push_back({index});
        for (int threads : {1, 2, 4, 8}) {
            if (threads > available) continue;
            configs.push_back({index, threads, reference_cutoff});
            if (compare) {
                configs.push_back({index, threads, reference_cutoff, comparison_merge_cutoff});
            }
        }
    }
    run_experiment(compare ? "merge_comparison.csv" : "scaling.csv",
                   inputs, configs, policy, compare);
}

void granularity_experiment(int reference_threads, const std::string& policy, bool merge) {
    std::vector<Input> inputs;
    inputs.emplace_back(reference_size);
    std::vector<Configuration> configs{{0}};
    if (merge) {
        for (int cutoff : {256, 1024, 4096, 16384, 65536, 262144}) {
            configs.push_back({0, reference_threads, reference_cutoff, cutoff});
        }
    } else {
        for (int cutoff : {16, 256, 1024, 4096, 16384, 65536, 262144, 1000000}) {
            configs.push_back({0, reference_threads, cutoff});
        }
    }
    run_experiment(merge ? "merge_granularity.csv" : "granularity.csv",
                   inputs, configs, policy, merge);
}
}

int main(int argc, char** argv) {
    try {
        omp_set_dynamic(0);
        const int available = std::min(omp_get_num_procs(), omp_get_thread_limit());
        const int threads = std::min(4, available);
        const std::string mode = argc == 2 ? argv[1] : "";
        if (mode == "--demo") {
            demo(threads);
            return 0;
        }
        if (mode == "--demo-pmerge") {
            demo_pmerge(threads);
            return 0;
        }
        if (mode == "--check") return run_tests();
        if (argc != 1 && mode != "--compare" && mode != "--merge-granularity") {
            std::cerr << "Использование: mergesort_openmp "
                         "[--demo | --demo-pmerge | --check | --compare | --merge-granularity]\n";
            return 1;
        }

        const char* wait = std::getenv("OMP_WAIT_POLICY");
        const std::string policy = wait ? wait : "default";
        const char* spin = std::getenv("GOMP_SPINCOUNT");
        if (wait && policy != "PASSIVE" && policy != "ACTIVE") {
            throw std::runtime_error("Задайте OMP_WAIT_POLICY как PASSIVE или ACTIVE либо снимите переменную.");
        }
        std::cout << "_OPENMP = " << _OPENMP << ", доступно процессоров: " << omp_get_num_procs()
                  << ", OMP_WAIT_POLICY: " << policy
                  << ", GOMP_SPINCOUNT: " << (spin ? spin : "default") << '\n';
        describe_clock();
        std::filesystem::create_directories("results");
        if (mode == "--compare") {
            scaling_experiment(available, policy, true);
        } else if (mode == "--merge-granularity") {
            granularity_experiment(threads, policy, true);
        } else {
            scaling_experiment(available, policy, false);
            granularity_experiment(threads, policy, false);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

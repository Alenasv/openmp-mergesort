#include "mergesort.hpp"

#include <omp.h>
#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>

static void merge_ranges(int* data, int* buffer, int l, int m, int r) {
    std::merge(data + l, data + m, data + m, data + r, buffer + l);
    std::copy(buffer + l, buffer + r, data + l);
}

void sequential(int* data, int* buffer, int l, int r) {
    if (r - l <= 1) return;
    const int m = l + (r - l) / 2;
    sequential(data, buffer, l, m);
    sequential(data, buffer, m, r);
    merge_ranges(data, buffer, l, m, r);
}

static void trace(const char* event, int l, int r) {
    static std::mutex output_mutex;
    const std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << "Поток " << omp_get_thread_num() << " | " << event
              << " [" << l << ", " << r << ")\n";
}

template<bool Demo>
static void parallel_sort(int* data, int* buffer, int l, int r, int cutoff) {
    if constexpr (Demo) trace("Сортировка диапазона", l, r);
    if (r - l <= cutoff) {
        if constexpr (Demo) trace("Последовательная сортировка", l, r);
        sequential(data, buffer, l, r);
        return;
    }
    const int m = l + (r - l) / 2;
    if constexpr (Demo) trace("Создание задачи", l, m);
    #pragma omp task firstprivate(data, buffer, l, m, cutoff)
    { parallel_sort<Demo>(data, buffer, l, m, cutoff); }
    if constexpr (Demo) trace("Создание задачи", m, r);
    #pragma omp task firstprivate(data, buffer, m, r, cutoff)
    { parallel_sort<Demo>(data, buffer, m, r, cutoff); }
    #pragma omp taskwait
    if constexpr (Demo) trace("Слияние", l, r);
    merge_ranges(data, buffer, l, m, r);
}

template<bool Demo = false>
static int run_parallel_impl(std::vector<int>& data, std::vector<int>& buffer,
                 int threads, int cutoff) {
    int actual_threads = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
            parallel_sort<Demo>(data.data(), buffer.data(), 0,
                                static_cast<int>(data.size()), cutoff);
        }
    }
    return actual_threads;
}

int run_parallel(std::vector<int>& data, std::vector<int>& buffer,
                 int threads, int cutoff) {
    return run_parallel_impl<false>(data, buffer, threads, cutoff);
}

static void print_array(const std::vector<int>& data) {
    for (int value : data) std::cout << ' ' << value;
    std::cout << '\n';
}

void demo(int threads) {
    std::vector<int> data{8, 3, 7, 1, 6, 2, 5, 4};
    auto expected = data;
    std::sort(expected.begin(), expected.end());
    std::vector<int> buffer(data.size());
    std::cout << "Исходный массив:";
    print_array(data);
    const int actual_threads = run_parallel_impl<true>(data, buffer, threads, 2);
    std::cout << "Отсортированный массив:";
    print_array(data);
    if (data != expected) throw std::runtime_error("Результат отличается от std::sort");
    std::cout << "Проверка пройдена. Потоков в команде: " << actual_threads << '\n';
}

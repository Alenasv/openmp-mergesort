#include "pmerge.hpp"
#include "mergesort.hpp"

#include <omp.h>
#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace {
std::mutex output_mutex;

void trace_leaf(int out, int size) {
    const std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << "Поток " << omp_get_thread_num() << " | последовательное слияние в ["
              << out << ", " << out + size << ")\n";
}

void trace_pivot(int a, int b, int c, int d, int pivot, int value, int split,
                 int out, int position) {
    const std::lock_guard<std::mutex> lock(output_mutex);
    std::cout << "Поток " << omp_get_thread_num() << " | слияние ["
              << a << ", " << b << ") и [" << c << ", " << d << ")"
              << ", опора: вход[" << pivot << "] = " << value
              << ", бинарный поиск: позиция " << split
              << ", результат[" << position << "] = " << value
              << ", подзадачи пишут в [" << out << ", " << position << ") и ["
              << position + 1 << ", " << out + (b - a) + (d - c) << ")\n";
}

template<bool Demo>
void pmerge(const int* input, int* output, int a, int b, int c, int d,
            int out, int cutoff) {
    const int size = (b - a) + (d - c);
    if (size == 0) return;
    if (size <= cutoff) {
        if constexpr (Demo) trace_leaf(out, size);
        if (a == b) {
            std::copy(input + c, input + d, output + out);
        } else if (c == d) {
            std::copy(input + a, input + b, output + out);
        } else {
            std::merge(input + a, input + b, input + c, input + d, output + out);
        }
        return;
    }

    const bool pivot_in_first = b - a >= d - c;
    const int pivot = pivot_in_first ? a + (b - a) / 2 : c + (d - c) / 2;
    const int value = input[pivot];
    const int first_split = pivot_in_first ? pivot : static_cast<int>(
        std::upper_bound(input + a, input + b, value) - input);
    const int second_split = pivot_in_first ? static_cast<int>(
        std::lower_bound(input + c, input + d, value) - input) : pivot;
    const int position = out + (first_split - a) + (second_split - c);
    output[position] = value;
    if constexpr (Demo) {
        trace_pivot(a, b, c, d, pivot, value,
                    pivot_in_first ? second_split : first_split, out, position);
    }

    const int first_next = first_split + (pivot_in_first ? 1 : 0);
    const int second_next = second_split + (pivot_in_first ? 0 : 1);
    #pragma omp task firstprivate(input, output, a, first_split, c, second_split, out, cutoff)
    { pmerge<Demo>(input, output, a, first_split, c, second_split, out, cutoff); }
    #pragma omp task firstprivate(input, output, first_next, b, second_next, d, position, cutoff)
    { pmerge<Demo>(input, output, first_next, b, second_next, d, position + 1, cutoff); }
    #pragma omp taskwait
}

template<bool Demo>
void pmerge_sort(int* input, int* output, int l, int r, int sort_cutoff, int merge_cutoff) {
    if (r - l <= sort_cutoff) {
        sequential(output, input, l, r);
        return;
    }
    const int m = l + (r - l) / 2;
    #pragma omp task firstprivate(input, output, l, m, sort_cutoff, merge_cutoff)
    { pmerge_sort<Demo>(output, input, l, m, sort_cutoff, merge_cutoff); }
    #pragma omp task firstprivate(input, output, m, r, sort_cutoff, merge_cutoff)
    { pmerge_sort<Demo>(output, input, m, r, sort_cutoff, merge_cutoff); }
    #pragma omp taskwait
    pmerge<Demo>(input, output, l, m, m, r, l, merge_cutoff);
}

template<bool Demo>
int run_pmerge_sort_impl(std::vector<int>& data, std::vector<int>& buffer,
                         int threads, int sort_cutoff, int merge_cutoff) {
    int actual_threads = 0;
    const auto size = static_cast<int>(data.size());
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
            pmerge<false>(data.data(), buffer.data(), 0, size, size, size, 0, merge_cutoff);
            pmerge_sort<Demo>(buffer.data(), data.data(), 0, size, sort_cutoff, merge_cutoff);
        }
    }
    return actual_threads;
}

void print_array(const char* label, const std::vector<int>& data) {
    std::cout << label;
    for (int value : data) std::cout << ' ' << value;
    std::cout << '\n';
}
}

int run_pmerge(const std::vector<int>& input, std::vector<int>& output,
               int middle, int threads, int merge_cutoff) {
    int actual_threads = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
            pmerge<false>(input.data(), output.data(), 0, middle, middle,
                          static_cast<int>(input.size()), 0, merge_cutoff);
        }
    }
    return actual_threads;
}

int run_pmerge_sort(std::vector<int>& data, std::vector<int>& buffer,
                    int threads, int sort_cutoff, int merge_cutoff) {
    return run_pmerge_sort_impl<false>(data, buffer, threads, sort_cutoff, merge_cutoff);
}

void demo_pmerge(int threads) {
    std::vector<int> data{8, 3, 7, 1, 6, 2, 5, 4};
    auto expected = data;
    std::sort(expected.begin(), expected.end());
    std::vector<int> buffer(data.size());
    print_array("Исходный массив:", data);
    const int actual_threads = run_pmerge_sort_impl<true>(data, buffer, threads, 2, 1);
    print_array("Отсортированный массив:", data);
    if (data != expected) throw std::runtime_error("Результат отличается от std::sort");
    std::cout << "Проверка пройдена. Потоков в команде: " << actual_threads << '\n';
}

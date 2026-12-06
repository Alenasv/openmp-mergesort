#pragma once

#include <vector>

int run_pmerge(const std::vector<int>& input, std::vector<int>& output,
               int middle, int threads, int merge_cutoff);
int run_pmerge_sort(std::vector<int>& data, std::vector<int>& buffer,
                    int threads, int sort_cutoff, int merge_cutoff);
void demo_pmerge(int threads);

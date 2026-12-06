#pragma once

#include <vector>

void sequential(int* data, int* buffer, int l, int r);
int run_parallel(std::vector<int>& data, std::vector<int>& buffer,
                 int threads, int cutoff);
void demo(int threads);
int run_tests();

cmake_minimum_required(VERSION 3.16)
project(openmp_mergesort LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(OpenMP_CXX_FLAGS "-openmp:llvm")
    set(OpenMP_CXX_LIB_NAMES "")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(mergesort_openmp
    src/main.cpp
    src/mergesort.cpp
    src/pmerge.cpp
    tests/tests.cpp
)
target_include_directories(mergesort_openmp PRIVATE src)
set_target_properties(mergesort_openmp PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(mergesort_openmp PRIVATE cxx_std_17)
target_link_libraries(mergesort_openmp PRIVATE OpenMP::OpenMP_CXX)

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(mergesort_openmp PRIVATE -fopenmp)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(mergesort_openmp PRIVATE /O2 /utf-8)
else()
    target_compile_options(mergesort_openmp PRIVATE -O3)
endif()

enable_testing()
add_test(NAME mergesort_correctness COMMAND mergesort_openmp --check)
add_test(NAME mergesort_demo COMMAND mergesort_openmp --demo)

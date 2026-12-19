cmake_minimum_required(VERSION 3.18)
project(tinyllm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

option(USE_CUDA "Build the GPU engine (.cu files go through nvcc). Off: .cu files are compiled as C++ through common/cuda_compat.h" OFF)
option(ENABLE_TSAN "Build with ThreadSanitizer (data race detection)" OFF)
option(ENABLE_ASAN "Build with AddressSanitizer + UBSan (memory errors)" OFF)

if(ENABLE_TSAN AND ENABLE_ASAN)
  message(FATAL_ERROR "ENABLE_TSAN and ENABLE_ASAN cannot be enabled together")
endif()

if(USE_CUDA)
  if(ENABLE_TSAN OR ENABLE_ASAN)
    message(FATAL_ERROR "USE_CUDA cannot be combined with ENABLE_TSAN/ENABLE_ASAN: run the sanitizers on the CPU build (host code of .cu files is not instrumented, and ASan breaks the CUDA runtime without protect_shadow_gap=0)")
  endif()
  # Colab T4 = sm_75, RTX 4050 = sm_89. Override with -DCMAKE_CUDA_ARCHITECTURES=...
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;89")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  # Only the CUDA runtime is linked; no cuBLAS/CUB/Thrust/cuDNN in the engine.
  find_package(CUDAToolkit REQUIRED)
endif()

find_package(Threads REQUIRED)

# Settings shared by the engine, the tests and the apps. Compiler flags are
# restricted to C++ through generator expressions because nvcc rejects gcc flags.
add_library(tinyllm_build_options INTERFACE)
target_include_directories(tinyllm_build_options INTERFACE
  ${PROJECT_SOURCE_DIR}/common
  ${PROJECT_SOURCE_DIR}/src)
target_compile_options(tinyllm_build_options INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>)
target_link_libraries(tinyllm_build_options INTERFACE Threads::Threads)

if(USE_CUDA)
  target_compile_definitions(tinyllm_build_options INTERFACE USE_CUDA=1)
  target_compile_options(tinyllm_build_options INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xcompiler=-Wall,-Wextra>)
  target_link_libraries(tinyllm_build_options INTERFACE CUDA::cudart)
endif()

if(ENABLE_TSAN)
  target_compile_options(tinyllm_build_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread;-g;-O1;-fno-omit-frame-pointer>)
  target_link_libraries(tinyllm_build_options INTERFACE -fsanitize=thread)
endif()

if(ENABLE_ASAN)
  target_compile_options(tinyllm_build_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-g;-O1;-fno-omit-frame-pointer>)
  target_link_libraries(tinyllm_build_options INTERFACE -fsanitize=address,undefined)
endif()

# Without a GPU toolchain a .cu file is compiled as plain C++: cuda_compat.h
# emulates the kernel launch with threads. CMake does not pass "-x c++" by itself
# for an unknown extension, so without it gcc would treat the file as a linker input.
function(tinyllm_route_cuda_sources)
  if(NOT USE_CUDA)
    foreach(source IN LISTS ARGN)
      if(source MATCHES "\\.cu$")
        set_source_files_properties(${source} PROPERTIES
          LANGUAGE CXX
          COMPILE_OPTIONS "-x;c++")
      endif()
    endforeach()
  endif()
endfunction()

# Engine library: every .cpp/.cu under src/ (new files are picked up on re-configure,
# which CONFIGURE_DEPENDS triggers automatically at build time).
file(GLOB_RECURSE ENGINE_SOURCES CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/src/*.cpp
  ${PROJECT_SOURCE_DIR}/src/*.cu)
tinyllm_route_cuda_sources(${ENGINE_SOURCES})

if(ENGINE_SOURCES)
  add_library(tinyllm_engine STATIC ${ENGINE_SOURCES})
  target_link_libraries(tinyllm_engine PUBLIC tinyllm_build_options)
else()
  # No engine sources yet: an INTERFACE target keeps the tests' link line valid.
  add_library(tinyllm_engine INTERFACE)
  target_link_libraries(tinyllm_engine INTERFACE tinyllm_build_options)
endif()

# Apps: every apps/*.cpp (or .cu) is its own executable named after the file.
file(GLOB APP_SOURCES CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/apps/*.cpp
  ${PROJECT_SOURCE_DIR}/apps/*.cu)
tinyllm_route_cuda_sources(${APP_SOURCES})
foreach(app_source IN LISTS APP_SOURCES)
  get_filename_component(app_name ${app_source} NAME_WE)
  add_executable(${app_name} ${app_source})
  target_link_libraries(${app_name} PRIVATE tinyllm_engine)
endforeach()

# Benchmarks: every bench/*.cpp is its own executable named after the file (bench_common.h is a header).
# Build with -DCMAKE_BUILD_TYPE=Release before measuring (scripts/bench_ours.sh does).
file(GLOB BENCH_SOURCES CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/bench/*.cpp)
foreach(bench_source IN LISTS BENCH_SOURCES)
  get_filename_component(bench_name ${bench_source} NAME_WE)
  add_executable(${bench_name} ${bench_source})
  target_link_libraries(${bench_name} PRIVATE tinyllm_engine)
endforeach()

# Tests: every tests/test_*.cpp or tests/test_*.cu is its own executable and a CTest test.
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/tests/test_*.cpp
  ${PROJECT_SOURCE_DIR}/tests/test_*.cu)
tinyllm_route_cuda_sources(${TEST_SOURCES})
foreach(test_source IN LISTS TEST_SOURCES)
  get_filename_component(test_name ${test_source} NAME_WE)
  add_executable(${test_name} ${test_source})
  target_include_directories(${test_name} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(${test_name} PRIVATE tinyllm_engine)
  # Run from the repository root so tests find export/ and data/ with relative paths.
  add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # The tests that run kernels (.cu files, and the server test that uses the GPU backend) carry the label "gpu":
  # without CUDA they run emulated with one OS thread per CUDA thread and use every core by themselves, so
  # run_all_tests.sh runs them one at a time (ctest -L gpu) and the rest in parallel (ctest -LE gpu).
  if(test_source MATCHES "\\.cu$" OR test_name STREQUAL "test_server_gpu")
    set_tests_properties(${test_name} PROPERTIES LABELS gpu)
  endif()
endforeach()

# test_cpu_engine exits with 77 when every PyTorch comparison was skipped (no export/ files):
# CTest then lists it as skipped instead of passed. TINYLLM_REQUIRE_REFERENCES=1 turns that into a failure.
set_tests_properties(test_cpu_engine PROPERTIES SKIP_RETURN_CODE 77)

# Error paths of the apps (exit codes and messages for bad input). It needs bash, like the scripts of the project.
find_program(BASH_PROGRAM bash)
if(BASH_PROGRAM)
  add_test(NAME apps_error_paths
    COMMAND ${BASH_PROGRAM} ${PROJECT_SOURCE_DIR}/tests/apps_error_paths.sh
            $<TARGET_FILE:generate> $<TARGET_FILE:train_tokenizer> $<TARGET_FILE:server_demo>
            $<TARGET_FILE:bench_tokenizer> $<TARGET_FILE:bench_server>
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
endif()

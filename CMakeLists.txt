cmake_minimum_required(VERSION 3.16)
project(pocket_inference CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Build for this machine's CPU. Turn off for a binary that runs on older ones.
option(POCKET_NATIVE "Use every instruction this CPU supports" ON)

find_package(Threads REQUIRED)
add_library(pocket_core src/kernels.cpp src/model.cpp src/tokenizer.cpp)
target_compile_options(pocket_core PRIVATE -Wall -Wextra)
if(POCKET_NATIVE)
  if(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    target_compile_options(pocket_core PRIVATE -mcpu=apple-m1) # covers every M-series chip
  else()
    target_compile_options(pocket_core PRIVATE -march=native)
  endif()
endif()
target_link_libraries(pocket_core PUBLIC Threads::Threads)

add_executable(pocket src/main.cpp)
target_link_libraries(pocket PRIVATE pocket_core)

enable_testing()
add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE pocket_core)
add_test(NAME kernels COMMAND test_kernels)

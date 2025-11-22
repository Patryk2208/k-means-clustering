cmake_minimum_required(VERSION 3.31)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_COMPILER nvcc)
project(k_means_clustering LANGUAGES CXX CUDA)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fsanitize=address -fno-omit-frame-pointer")

    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fsanitize=undefined")

    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -fsanitize=undefined")
endif()

include(CTest)
enable_testing()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

get_filename_component(CUDA_INCLUDE_DIR "${CUDAToolkit_INCLUDE_DIRS}" ABSOLUTE)

include(FetchContent)
FetchContent_Declare(
        cli11
        GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
        GIT_TAG        v2.6.1
        GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(cli11)

add_executable(KMeans
        src/app/main.cpp
        src/app/dataParser.cpp
        src/app/logger.cpp

        src/alg/cpuImpl.cpp
        src/alg/liveAverageImpl.cu
        src/alg/sumClustersImpl.cu

        src/kernels/liveAverageImplKernels.cu
        src/kernels/sumClustersImplKernels.cu
)

target_include_directories(KMeans PUBLIC include)

target_link_libraries(KMeans PRIVATE
        CLI11::CLI11
        CUDA::cudart
)

if(EXISTS "${CUDA_INCLUDE_DIR}/cccl")
    message(STATUS "Found CCCL at: ${CUDA_INCLUDE_DIR}")
    target_include_directories(KMeans SYSTEM PUBLIC "${CUDA_INCLUDE_DIR}/cccl" ${CUDA_INCLUDE_DIR})
else()
    target_include_directories(KMeans SYSTEM PUBLIC ${CUDA_INCLUDE_DIR})
endif()


set_target_properties(KMeans PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

### =============================
### Testing Section
### =============================

add_test(NAME Small_printable_test_1
        COMMAND KMeans txt cpu ../tests/smallTest1.txt ../tests/smallTest1_results.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Correctness_test_cpu
        COMMAND KMeans bin cpu ../tests/KMeans_files/points_5mln_4d_5c.dat ../tests/correctness_test_cpu_results.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

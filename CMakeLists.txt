cmake_minimum_required(VERSION 3.31)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_COMPILER nvcc)
project(k_means_clustering LANGUAGES CXX CUDA)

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

if(NOT cli11_POPULATED)
    FetchContent_MakeAvailable(cli11)
    #add_subdirectory(${cli11_SOURCE_DIR} ${cli11_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

add_executable(k_means_clustering
        src/app/main.cpp
        src/alg/liveAverageImpl.cpp
        src/alg/sumClustersImpl.cpp
        src/kernels/liveAverageImpl.cu
        src/kernels/sumClustersImpl.cu
)

target_include_directories(k_means_clustering PUBLIC include)

target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)

if(EXISTS "${CUDA_INCLUDE_DIR}/cccl")
    message(STATUS "Found CCCL at: ${CUDA_INCLUDE_DIR}")
    target_include_directories(k_means_clustering SYSTEM PUBLIC "${CUDA_INCLUDE_DIR}/cccl" ${CUDA_INCLUDE_DIR})
else()
    target_include_directories(k_means_clustering SYSTEM PUBLIC ${CUDA_INCLUDE_DIR})
endif()


set_target_properties(k_means_clustering PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_link_libraries(k_means_clustering PRIVATE CLI11::CLI11)

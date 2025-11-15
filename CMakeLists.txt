cmake_minimum_required(VERSION 3.31)
project(k_means_clustering CUDA)

set(CMAKE_CUDA_STANDARD 26)

include(FetchContent)
FetchContent_Declare(
        cli11
        GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
        GIT_TAG        v2.6.1
        GIT_SHALLOW    TRUE
)

if(NOT cli11_POPULATED)
    FetchContent_Populate(cli11)
    add_subdirectory(${cli11_SOURCE_DIR} ${cli11_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

set_target_properties(k_means_clustering PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

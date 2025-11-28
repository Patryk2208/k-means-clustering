cmake_minimum_required(VERSION 3.31)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_COMPILER nvcc)
project(k_means_clustering LANGUAGES CXX C CUDA)

####set(CMAKE_VERBOSE_MAKEFILE ON CACHE BOOL "Always build verbosely") ###testing

####set(CUDAToolkit_FIND_REQUIRED_CUDA TRUE)
####set(CUDAToolkit_ROOT "/usr/local/cuda-13.0")

####if(CMAKE_BUILD_TYPE STREQUAL "Debug")
####    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
####    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined")
####    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -fsanitize=undefined")
####endif()

include(CTest)
enable_testing()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

#get_filename_component(CUDA_INCLUDE_DIR "${CUDAToolkit_INCLUDE_DIRS}" ABSOLUTE)
####set(CUDA_cuda_driver_LIBRARY "/usr/lib64/libcuda.so" CACHE FILEPATH "Override stub library" FORCE)

include(FetchContent)
FetchContent_Declare(
        cli11
        GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
        GIT_TAG        v2.6.1
        GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(cli11)

FetchContent_Declare(
        glad
        GIT_REPOSITORY https://github.com/Dav1dde/glad.git
        GIT_TAG        v2.0.8
        GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(glad)
add_library(glad_lib STATIC src/glad.c)
target_include_directories(glad_lib PUBLIC include)

FetchContent_Declare(
        glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG        master
)
FetchContent_MakeAvailable(glm)

find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)

add_executable(KMeans
        src/app/main.cpp
        src/app/dataParser.cpp
        src/app/logger.cpp

        src/alg/cpuImpl.cpp
        src/alg/liveAverageImpl.cu
        src/alg/sumClustersImpl.cu

        src/kernels/liveAverageImplKernels.cu
        src/kernels/sumClustersImplKernels.cu
        src/rendering/openGLRenderer.cpp
        src/alg/baseAlg.cpp
        src/alg/timer.cpp
)

target_include_directories(KMeans PUBLIC include)

target_link_libraries(KMeans PRIVATE
        CLI11::CLI11
        glad_lib
        OpenGL::GL
        glfw
        glm
        CUDA::cudart
)

#if(EXISTS "${CUDA_INCLUDE_DIR}/cccl")
#    message(STATUS "Found CCCL at: ${CUDA_INCLUDE_DIR}")
#    target_include_directories(KMeans SYSTEM PUBLIC "${CUDA_INCLUDE_DIR}/cccl" ${CUDA_INCLUDE_DIR})
#else()
#    target_include_directories(KMeans SYSTEM PUBLIC ${CUDA_INCLUDE_DIR})
#endif()


set_target_properties(KMeans PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_STANDARD 20)

add_compile_definitions(SHADERS_ROOT_DIR="${CMAKE_SOURCE_DIR}/shaders")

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

add_test(NAME Small_printable_gpu_test
        COMMAND KMeans txt gpu1 ../tests/smallTest1.txt ../tests/smallTest1_results_gpu_la.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Small_printable_gpu_test_2
        COMMAND KMeans txt gpu1 ../tests/smallTest2.txt ../tests/smallTest2_results_gpu_la.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Correctness_test_gpu_la
        COMMAND KMeans bin gpu1 ../tests/KMeans_files/points_5mln_4d_5c.dat ../tests/correctness_test_gpu_la_results.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Small_printable_gpu_sum_test
        COMMAND KMeans txt gpu2 ../tests/smallTest2.txt ../tests/smallTest2_results_gpu_sum.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Display_2d_small_cpu_test
        COMMAND KMeans txt cpu ../tests/2d_small_display_test.txt ../tests/2d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_2d_small_cpu_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_3d_small_cpu_test
        COMMAND KMeans txt cpu ../tests/3d_small_display_test.txt ../tests/3d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_3d_small_cpu_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Correctness_test_gpu_sum
        COMMAND KMeans bin gpu2 ../tests/KMeans_files/points_5mln_4d_5c.dat ../tests/correctness_test_gpu_sum_results.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Display_2d_small_gpu1_test
        COMMAND KMeans txt gpu1 ../tests/2d_small_display_test.txt ../tests/2d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_2d_small_gpu1_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_3d_small_gpu1_test
        COMMAND KMeans txt gpu1 ../tests/3d_small_display_test.txt ../tests/3d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_3d_small_gpu1_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_2d_small_gpu2_test
        COMMAND KMeans txt gpu2 ../tests/2d_small_display_test.txt ../tests/2d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_2d_small_gpu2_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_3d_small_gpu2_test
        COMMAND KMeans txt gpu2 ../tests/3d_small_display_test.txt ../tests/3d_small_display_test_results.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_3d_small_gpu2_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_2d_medium_gpu1_test
        COMMAND KMeans txt gpu1 ../tests/mediumTest_display_2d.txt ../tests/thrash.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_2d_medium_gpu1_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Display_3d_medium_gpu1_test
        COMMAND KMeans txt gpu1 ../tests/mediumTest_display_3d.txt ../tests/thrash.txt -v -d
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
set_tests_properties(Display_3d_medium_gpu1_test
        PROPERTIES
        ENVIRONMENT "__NV_PRIME_RENDER_OFFLOAD=1;__GLX_VENDOR_LIBRARY_NAME=nvidia;__VK_LAYER_NV_optimus=NVIDIA_only"
)

add_test(NAME Big_n_test_gpu_la
        COMMAND KMeans bin gpu1 ../tests/bigTest_big_n.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Big_k_test_gpu_la
        COMMAND KMeans bin gpu1 ../tests/bigTest_big_k.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Big_N_test_gpu_la
        COMMAND KMeans bin gpu1 ../tests/bigTest_big_N.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Big_n_test_gpu_sum
        COMMAND KMeans bin gpu2 ../tests/bigTest_big_n.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Big_k_test_gpu_sum
        COMMAND KMeans bin gpu2 ../tests/bigTest_big_k.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_test(NAME Big_N_test_gpu_sum
        COMMAND KMeans bin gpu2 ../tests/bigTest_big_N.dat ../tests/thrash.txt -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

//
// Created by patryk on 11/15/25.
//

#include "alg/liveAverageImpl.hpp"
#include "kernels/liveAverageImpl.cuh"

#include <format>

#include "macros.cuh"
#include "cuda_runtime.h"
#include <cccl/thrust/device_vector.h>
#include <cccl/thrust/host_vector.h>
#include <cccl/thrust/execution_policy.h>
#include <cccl/thrust/sort.h>
#include <cccl/thrust/iterator/constant_iterator.h>

#include "app/logger.hpp"

void LiveAverageImpl::run() const {
    //host variables init

    //c_points, c_clusters and c_membership already initialized
    auto c_membershipChanges = new int;

    //device variables init
    int* d_membershipChanges;
    double* d_points;
    double* d_clusters;
    int* d_membership;
    double* d_clusterSums;
    int* d_clusterCount;
    try {
        CUDA_CHECK(cudaMalloc(&d_membershipChanges, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_points, n_ * N_ * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_clusters, n_ * k_ * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_membership, N_ * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_clusterSums, n_ * k_ * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_clusterCount, k_ * sizeof(int)));
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
        goto CLEANUP;
    }

    //device variables copy
    try {
        CUDA_CHECK(cudaMemset(d_membershipChanges, 0, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_points, c_points_, n_ * N_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters, c_clusters_, n_ * k_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership, c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
        goto CLEANUP;
    }
    //grid and block sizes

    //N_ threads for point update, so
    auto pointsUpdateBlockSize = dim3(256);
    auto pointsUpdateGridSize = dim3((N_ + pointsUpdateBlockSize.x - 1) / pointsUpdateBlockSize.x);
    auto clustersUpdateBlockSize = dim3(32);
    auto clustersUpdateGridSize = dim3((k_ + clustersUpdateBlockSize.x - 1) / clustersUpdateBlockSize.x);

    //main kernel computations
    try {
        // initial reduction of clusterSums and clusterCount
        updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_membershipChanges, d_points, d_clusters, d_membership, d_clusterSums, d_clusterCount);
        computeClusterSumsAndCount(d_points, d_membership, d_clusterSums, d_clusterCount);

        //main loop
        auto counter = 0;
        while (true) {
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_membershipChanges, d_points, d_clusters, d_membership, d_clusterSums, d_clusterCount);
            KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(c_membershipChanges, d_membershipChanges, sizeof(int), cudaMemcpyDeviceToHost));
            updateClusters<<<clustersUpdateGridSize, clustersUpdateBlockSize>>>(
                N_, k_, n_, d_clusters, d_clusterSums, d_clusterCount);
            counter++;
            if (counter >= maxIterations_ || *c_membershipChanges < membershipChangesThreshold_) {
                KERNEL_CHECK();
                break;
            }
            KERNEL_CHECK();
        }
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
        goto CLEANUP;
    }

    //results
    try {
        CUDA_CHECK(cudaMemcpy(c_clusters_, d_clusters, n_ * k_ * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_membership_, d_membership, N_ * sizeof(int), cudaMemcpyDeviceToHost));
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
    }

CLEANUP:
    delete c_membershipChanges;
    cudaFree(d_membershipChanges);
    cudaFree(d_points);
    cudaFree(d_clusters);
    cudaFree(d_membership);
    cudaFree(d_clusterSums);
    cudaFree(d_clusterCount);
}

struct aos_to_soa_converter {
    int N;
    int n;
    const double* points_aos;
    thrust::device_vector<double>& points_soa;

    aos_to_soa_converter(int N, int n, const double *points_aos,
        thrust::device_vector<double> &points_soa): N(N), n(n), points_aos(points_aos), points_soa(points_soa) {}

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_soa[dim * N + pointId] = points_aos[pointId * n + dim];
        }
    }
};

void LiveAverageImpl::computeClusterSumsAndCount(const double* d_points, const int* d_membership,
    double* d_clusterSums, int* d_clusterCount) const {
    auto thrust_pointsSoA = thrust::device_vector<double>(N_ * n_);
    auto thrust_membership = thrust::device_vector<int>(d_membership, d_membership + N_);
    auto thrust_clusterCount = thrust::device_ptr<int>(d_clusterCount);
    auto thrust_clusterSums = thrust::device_ptr<double>(d_clusterSums);

    //convert to SoA
    for (int dim = 0; dim < n_; ++dim) {
        thrust::for_each(
            thrust::device,
            thrust::make_counting_iterator(0),
            thrust::make_counting_iterator(N_),
            aos_to_soa_converter(N_, n_, d_points, thrust_pointsSoA)
        );
    }

    //sort membership and points
    thrust::device_vector<int> sorted_membership;
    for (int dim = 0; dim < n_; ++dim) {
        sorted_membership = thrust_membership;
        thrust::sort_by_key(
            sorted_membership.begin(),
            sorted_membership.end(),
            thrust_pointsSoA.begin() + dim * N_
        );
    }

    //compute cluster counts
    thrust::reduce_by_key(
        sorted_membership.begin(), sorted_membership.end(),
        thrust::make_constant_iterator(1),
        thrust::make_discard_iterator(),
        thrust_clusterCount
    );

    //compute cluster sums
    for (int dim = 0; dim < n_; ++dim) {
        thrust::reduce_by_key(
            sorted_membership.begin(), sorted_membership.end(),
            thrust_pointsSoA.begin() + dim * N_,
            thrust::make_discard_iterator(),
            thrust_clusterSums + dim * k_
        );
    }
}

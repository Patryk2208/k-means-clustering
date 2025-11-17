//
// Created by patryk on 11/15/25.
//

#include "../../include/alg/sumClustersImpl.hpp"
#include "kernels/sumClustersImpl.cuh"
#include <format>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include "macros.cuh"
#include "app/logger.hpp"

void SumClustersImpl::run() const {
    //host variables init

    //c_points, c_clusters and c_membership already initialized

    //device variables init
    double* d_points;
    double* d_pointsSoA;
    double* d_clusters;
    int* d_membership;
    try {
        CUDA_CHECK(cudaMalloc(&d_points, n_ * N_ * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_pointsSoA, n_ * N_ * sizeof(double))); //SoA
        CUDA_CHECK(cudaMalloc(&d_clusters, n_ * k_ * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_membership, N_ * sizeof(int)));
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
        goto CLEANUP;
    }

    //device variables copy
    try {
        CUDA_CHECK(cudaMemcpy(d_points, c_points_, n_ * N_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters, c_clusters_, n_ * k_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership, c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n_", e.what()));
        goto CLEANUP;
    }
    //grid and block sizes

    //N threads for point update, so
    auto pointsUpdateBlockSize = 256;
    auto pointsUpdateGridSize = (N_ + pointsUpdateBlockSize - 1) / pointsUpdateBlockSize;

    //main kernel computations
    try {
        //conversion of d_points from SoA to AoS
        convertPointsToSoA(d_points, d_pointsSoA);
        int* d_oldMembership;
        CUDA_CHECK(cudaMalloc(&d_oldMembership, N_ * sizeof(int)));

        //main loop
        auto counter = 0;
        while (true) {
            //remembering old membership for changes calculation
            CUDA_CHECK(cudaMemcpy(d_oldMembership, d_membership, N_ * sizeof(int), cudaMemcpyDeviceToDevice));

            //simple point update
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_points, d_clusters, d_membership);
            KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());

            //membership changes for end condition
            auto c_membershipChanges = getMembershipChanges(d_oldMembership, d_membership);
            if (counter >= maxIterations_ || c_membershipChanges >= membershipChangesThreshold_) {
                break;
            }

            //cluster update
            updateClusters(d_pointsSoA, d_clusters, d_membership);
        }
    }
    catch (CudaException& e) {
        Logger::error(std::format("{}\n", e.what()));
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
    cudaFree(d_points);
    cudaFree(d_clusters);
    cudaFree(d_membership);
}

struct aos_to_soa_converter {
    int N;
    int n;
    const double* points_aos;
    double* points_soa;

    aos_to_soa_converter(int N, int n, const double *points_aos, double *points_soa): N(N), n(n),
        points_aos(points_aos), points_soa(points_soa) {
    }

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_soa[dim * N + pointId] = points_aos[pointId * n + dim];
        }
    }
};

void SumClustersImpl::convertPointsToSoA(const double *d_points, double *d_pointsSoA) const {
    thrust::for_each(
        thrust::device,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(N_),
        aos_to_soa_converter(N_, n_, d_points, d_pointsSoA)
    );
}

int SumClustersImpl::getMembershipChanges(int *d_oldMembership, const int *d_membership) const {
    auto membershipChangesBlockSize = 256;
    auto membershipChangesGridSize = (N_ + membershipChangesBlockSize - 1) / membershipChangesBlockSize;
    membershipChanges<<<membershipChangesGridSize, membershipChangesBlockSize>>>(N_, k_, n_, d_oldMembership, d_membership);
    KERNEL_CHECK();

    return recursiveReduceMembershipChanges(N_, d_oldMembership);
}

int SumClustersImpl::recursiveReduceMembershipChanges(int currentLength, int *d_input) const {
    auto reduceMembershipChangesBlockSize = 256;
    auto reduceMembershipChangesGridSize = (currentLength + reduceMembershipChangesBlockSize - 1) / reduceMembershipChangesBlockSize;

    int* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, reduceMembershipChangesGridSize * sizeof(int)));

    int res;
    if (reduceMembershipChangesGridSize < 2) {
        countMembershipChanges<<<reduceMembershipChangesGridSize, reduceMembershipChangesBlockSize>>>(N_, k_, n_, d_input, d_output);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&res, d_output, sizeof(int), cudaMemcpyDeviceToHost));
    }
    else {
        countMembershipChanges<<<reduceMembershipChangesGridSize, reduceMembershipChangesBlockSize>>>(N_, k_, n_, d_input, d_output);
        res = recursiveReduceMembershipChanges(reduceMembershipChangesGridSize, d_output);
    }
    CUDA_CHECK(cudaFree(d_output));
    return res;
}

void SumClustersImpl::updateClusters(const double *d_points, double *d_clusters, const int *d_membership) const {
    double* d_pointsCopy;
    CUDA_CHECK(cudaMalloc(&d_pointsCopy, N_ * n_ * sizeof(double)));

    auto reducePointsInitialBlockSize = dim3(256, 32);
    auto reducePointsInitialGridSize = dim3(
        (N_ + reducePointsInitialBlockSize.x - 1) / reducePointsInitialBlockSize.x,
        (n_ + reducePointsInitialBlockSize.y - 1) / reducePointsInitialBlockSize.y);

    double* d_initialSumResults;
    CUDA_CHECK(cudaMalloc(&d_initialSumResults,
        reducePointsInitialGridSize.x * reducePointsInitialGridSize.y * sizeof(double)));
    double* clusterSum;
    CUDA_CHECK(cudaMalloc(&clusterSum, n_ * sizeof(double)));
    double* d_initialCountResults;
    CUDA_CHECK(cudaMalloc(&d_initialCountResults,
        reducePointsInitialGridSize.x * reducePointsInitialGridSize.y * sizeof(double)));
    double clusterCount;

    for (auto clusterId = 0; clusterId < k_; ++clusterId) {
        //sum finding
        CUDA_CHECK(cudaMemcpy(d_pointsCopy, d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToDevice));
        sumPointsInitial<<<reducePointsInitialBlockSize, reducePointsInitialGridSize>>>(
            N_, k_, n_, clusterId, d_membership, d_pointsCopy, d_initialSumResults);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        recursiveReduceClusterSum(
            clusterId, static_cast<int>(reducePointsInitialGridSize.x), clusterSum,
            d_initialSumResults);

        //count finding
        CUDA_CHECK(cudaMemcpy(d_pointsCopy, d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToDevice));
        countPointsInitial<<<reducePointsInitialGridSize, reducePointsInitialBlockSize>>>(
            N_, k_, n_, clusterId, d_membership, d_pointsCopy, d_initialCountResults);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        clusterCount = recursiveReduceClusterCount(clusterId, static_cast<int>(reducePointsInitialGridSize.x),
                                                   d_initialCountResults);
        updateCluster(clusterId, n_, d_clusters, clusterSum, clusterCount);
    }
    CUDA_CHECK(cudaFree(clusterSum));
    CUDA_CHECK(cudaFree(d_initialSumResults));
    CUDA_CHECK(cudaFree(d_initialCountResults));
}

void SumClustersImpl::recursiveReduceClusterSum(int clusterId, int currentLength, double *result,
                                                double *d_input) const {
    auto reducePointsBlockSize = dim3(256, 32);
    auto reducePointsGridSize = dim3(
        (currentLength + reducePointsBlockSize.x - 1) / reducePointsBlockSize.x,
        (n_ + reducePointsBlockSize.y - 1) / reducePointsBlockSize.y);

    double* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, reducePointsGridSize.x * reducePointsGridSize.y * sizeof(double)));

    if (reducePointsGridSize.x < 2) {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_input);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&result, d_input, n_ * sizeof(double), cudaMemcpyDeviceToHost));
    }
    else {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_output);
        recursiveReduceClusterSum(clusterId, static_cast<int>(reducePointsGridSize.x), result, d_output);
    }
    CUDA_CHECK(cudaFree(d_output));
}

double SumClustersImpl::recursiveReduceClusterCount(int clusterId, int currentLength, double *d_input) const {
    auto reducePointsBlockSize = dim3(256, 32);
    auto reducePointsGridSize = dim3(
        (currentLength + reducePointsBlockSize.x - 1) / reducePointsBlockSize.x,
        (n_ + reducePointsBlockSize.y - 1) / reducePointsBlockSize.y);

    double* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, reducePointsGridSize.x * reducePointsGridSize.y * sizeof(double)));

    double res;
    if (reducePointsGridSize.x < 2) {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_input);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&res, d_input, sizeof(double), cudaMemcpyDeviceToHost));
    }
    else {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_output);
        res = recursiveReduceClusterCount(clusterId, static_cast<int>(reducePointsGridSize.x), d_output);
    }
    CUDA_CHECK(cudaFree(d_output));
    return res;
}


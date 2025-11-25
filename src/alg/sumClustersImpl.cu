//
// Created by patryk on 11/15/25.
//

#include "alg/sumClustersImpl.hpp"
#include "kernels/sumClustersImplKernels.cuh"
#include <format>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include "macros.cuh"
#include "app/logger.hpp"

void SumClustersImpl::run() const {
    try {
        //host variables init
        //c_points, c_clusters and c_membership already initialized
        for (int i = 0; i < k_; ++i) {
            for (int j = 0; j < n_; ++j) {
                c_clusters_[i * n_ + j] = c_points_[i * n_ + j];
            }
        }

        //device variables init
        auto d_points = CudaResource<double>(N_ * n_); //AoS
        auto d_pointsSoA = CudaResource<double>(N_ * n_); //SoA
        auto d_clusters = CudaResource<double>(k_ * n_); //AoS
        auto d_membership = CudaResource<int>(N_);

        
        //device variables copy
        CUDA_CHECK(cudaMemcpy(d_points.get(), c_points_, n_ * N_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters.get(), c_clusters_, n_ * k_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership.get(), c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));

        //grid and block sizes
        //N threads for point update, so
        auto pointsUpdateBlockSize = 256;
        auto pointsUpdateGridSize = (N_ + pointsUpdateBlockSize - 1) / pointsUpdateBlockSize;

        //main kernel computations
        //conversion of d_points from SoA to AoS
        convertPointsToSoA(d_points.get(), d_pointsSoA.get());
        auto d_oldMembership = CudaResource<int>(N_);

        //main loop
        auto counter = 0;
        while (true) {
            //remembering old membership for changes calculation
            CUDA_CHECK(
                cudaMemcpy(d_oldMembership.get(), d_membership.get(), N_ * sizeof(int), cudaMemcpyDeviceToDevice));

            //simple point update
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_points.get(), d_clusters.get(), d_membership.get());
            KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());

            //membership changes for end condition
            auto c_membershipChanges = getMembershipChanges(d_oldMembership.get(), d_membership.get());
            if (counter >= maxIterations_ || c_membershipChanges <= membershipChangesThreshold_) {
                break;
            }

            //cluster update
            updateClusters(d_pointsSoA.get(), d_clusters.get(), d_membership.get());
        }


        //results
        CUDA_CHECK(cudaMemcpy(c_clusters_, d_clusters.get(), n_ * k_ * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_membership_, d_membership.get(), N_ * sizeof(int), cudaMemcpyDeviceToHost));
    }
    catch (CudaException& e) {
        Logger::error(e.what());
        throw;
    }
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
    CUDA_CHECK(cudaDeviceSynchronize());

    return recursiveReduceMembershipChanges(N_, d_oldMembership);
}

int SumClustersImpl::recursiveReduceMembershipChanges(int currentLength, int *d_input) const {
    auto reduceMembershipChangesBlockSize = 256;
    auto reduceMembershipChangesGridSize = (currentLength + reduceMembershipChangesBlockSize - 1) / reduceMembershipChangesBlockSize;

    auto d_output = CudaResource<int>(reduceMembershipChangesGridSize);

    int res;
    if (reduceMembershipChangesGridSize < 2) {
        countMembershipChanges<<<reduceMembershipChangesGridSize, reduceMembershipChangesBlockSize>>>(
            N_, k_, n_, d_input, d_output.get());
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(&res, d_output.get(), sizeof(int), cudaMemcpyDeviceToHost));
    }
    else {
        countMembershipChanges<<<reduceMembershipChangesGridSize, reduceMembershipChangesBlockSize>>>(
            N_, k_, n_, d_input, d_output.get());
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        res = recursiveReduceMembershipChanges(reduceMembershipChangesGridSize, d_output.get());
    }
    return res;
}

void SumClustersImpl::updateClusters(const double *d_points, double *d_clusters, const int *d_membership) const {
    auto d_pointsCopy = CudaResource<double>(N_ * n_);

    auto reducePointsInitialBlockSize = dim3(64, 16);
    auto reducePointsInitialGridSize = dim3(
        (N_ + reducePointsInitialBlockSize.x - 1) / reducePointsInitialBlockSize.x,
        (n_ + reducePointsInitialBlockSize.y - 1) / reducePointsInitialBlockSize.y);

    auto d_initialSumResults = CudaResource<double>(reducePointsInitialGridSize.x * reducePointsInitialGridSize.y);
    auto clusterSum = CudaResource<double>(n_);
    auto d_initialCountResults = CudaResource<double>(reducePointsInitialGridSize.x * reducePointsInitialGridSize.y);
    auto clusterCount = CudaResource<double>(1);

    for (auto clusterId = 0; clusterId < k_; ++clusterId) {
        //sum finding
        CUDA_CHECK(cudaMemcpy(d_pointsCopy.get(), d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToDevice));
        sumPointsInitial<<<reducePointsInitialGridSize, reducePointsInitialBlockSize>>>(
            N_, k_, n_, clusterId, d_membership, d_pointsCopy.get(), d_initialSumResults.get());
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        recursiveReduceClusterSum(
            clusterId, static_cast<int>(reducePointsInitialGridSize.x), clusterSum.get(),
            d_initialSumResults.get());

        //count finding
        CUDA_CHECK(cudaMemcpy(d_pointsCopy.get(), d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToDevice));
        countPointsInitial<<<reducePointsInitialGridSize, reducePointsInitialBlockSize>>>(
            N_, k_, n_, clusterId, d_membership, d_pointsCopy.get(), d_initialCountResults.get());
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        recursiveReduceClusterCount(clusterId, static_cast<int>(reducePointsInitialGridSize.x), clusterCount.get(),
                                                   d_initialCountResults.get());
        updateClusterCentroid<<<1, n_>>>(clusterId, n_, d_clusters, clusterSum.get(), clusterCount.get());
    }
}

void SumClustersImpl::recursiveReduceClusterSum(int clusterId, int currentLength, double *result,
                                                double *d_input) const {
    auto reducePointsBlockSize = dim3(64, 16);
    auto reducePointsGridSize = dim3(
        (currentLength + reducePointsBlockSize.x - 1) / reducePointsBlockSize.x,
        (n_ + reducePointsBlockSize.y - 1) / reducePointsBlockSize.y);

    auto d_output = CudaResource<double>(reducePointsGridSize.x * n_);

    if (reducePointsGridSize.x < 2) {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_input);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(result, d_input, n_ * sizeof(double), cudaMemcpyDeviceToHost));
    }
    else {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_output.get());
        recursiveReduceClusterSum(clusterId, static_cast<int>(reducePointsGridSize.x), result, d_output.get());
    }
}

void SumClustersImpl::recursiveReduceClusterCount(int clusterId, int currentLength, double* clusterCount, double *d_input) const {
    auto reducePointsBlockSize = dim3(256, 32);
    auto reducePointsGridSize = dim3(
        (currentLength + reducePointsBlockSize.x - 1) / reducePointsBlockSize.x,
        (n_ + reducePointsBlockSize.y - 1) / reducePointsBlockSize.y);

    auto d_output = CudaResource<double>(reducePointsGridSize.x);

    if (reducePointsGridSize.x < 2) {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_input);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(clusterCount, d_input, sizeof(double), cudaMemcpyDeviceToDevice));
    }
    else {
        reducePoints<<<reducePointsGridSize, reducePointsBlockSize>>>(N_, k_, n_, d_input, d_output.get());
        recursiveReduceClusterCount(clusterId, static_cast<int>(reducePointsGridSize.x), clusterCount, d_output.get());
    }
}


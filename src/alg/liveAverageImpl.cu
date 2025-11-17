//
// Created by patryk on 11/15/25.
//

#include "alg/liveAverageImpl.hpp"
#include "kernels/liveAverageImplKernels.cuh"

#include <format>

#include "macros.cuh"
#include "cuda_runtime.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/iterator/constant_iterator.h>

#include "app/logger.hpp"

void LiveAverageImpl::run() const {
    try {
        //host variables init
        //c_points, c_clusters and c_membership already initialized
        auto c_membershipChanges = std::make_unique<int>(0);

        //device variables init
        auto d_membershipChanges = CudaResource<int>(1);
        auto d_points = CudaResource<double>(N_ * n_); //AoS
        auto d_clusters = CudaResource<double>(k_ * n_); //AoS
        auto d_membership = CudaResource<int>(N_);
        auto d_clusterSums = CudaResource<double>(k_ * n_); //AoS
        auto d_clusterCount = CudaResource<int>(k_);


        //device variables copy
        CUDA_CHECK(cudaMemset(d_membershipChanges.get(), 0, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_points.get(), c_points_, n_ * N_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters.get(), c_clusters_, n_ * k_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership.get(), c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));

        //grid and block sizes

        //N threads for point update, so
        auto pointsUpdateBlockSize = dim3(256);
        auto pointsUpdateGridSize = dim3((N_ + pointsUpdateBlockSize.x - 1) / pointsUpdateBlockSize.x);

        //k threads for cluster update
        auto clustersUpdateBlockSize = dim3(32);
        auto clustersUpdateGridSize = dim3((k_ + clustersUpdateBlockSize.x - 1) / clustersUpdateBlockSize.x);

        //main kernel computations
        // initial reduction of clusterSums and clusterCount
        updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(N_, k_, n_, d_membershipChanges.get(),
                                                                      d_points.get(), d_clusters.get(),
                                                                      d_membership.get(), d_clusterSums.get(),
                                                                      d_clusterCount.get());
        computeClusterSumsAndCount(d_points.get(), d_membership.get(), d_clusterSums.get(), d_clusterCount.get());

        //main loop
        auto counter = 0;
        while (true) {
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_membershipChanges.get(), d_points.get(), d_clusters.get(), d_membership.get(),
                d_clusterSums.get(), d_clusterCount.get());
            KERNEL_CHECK();
            CUDA_CHECK(
                cudaMemcpy(c_membershipChanges.get(), d_membershipChanges.get(), sizeof(int), cudaMemcpyDeviceToHost));
            updateClusters<<<clustersUpdateGridSize, clustersUpdateBlockSize>>>(
                N_, k_, n_, d_clusters.get(), d_clusterSums.get(), d_clusterCount.get());
            KERNEL_CHECK();
            counter++;
            if (counter >= maxIterations_ || *c_membershipChanges < membershipChangesThreshold_) {
                break;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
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
    thrust::for_each(
        thrust::device,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(N_),
        aos_to_soa_converter(N_, n_, d_points, thrust_pointsSoA)
    );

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

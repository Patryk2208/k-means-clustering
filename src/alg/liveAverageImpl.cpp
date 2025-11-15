//
// Created by patryk on 11/15/25.
//

#include "alg/liveAverageImpl.hpp"
#include "kernels/liveAverageImpl.cuh"

#include "macros.cuh"
#include "cuda_runtime.h"
#include <cccl/thrust/device_vector.h>
#include <cccl/thrust/host_vector.h>
#include <cccl/thrust/execution_policy.h>


LiveAverageImpl::~LiveAverageImpl() {

}

void LiveAverageImpl::run() {
    //host variables init
    auto c_points = new double[n * N]; //points in AoS style, better for this approach
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < n; j++) {
            c_points[i * N + j] = points[i].p[j];
        }
    }

    /*auto c_pointsSoA = new double[n * N];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < N; j++) {
            c_pointsSoA[i * N + j] = c_points[j * N + i];
        }
    }*/

    auto c_clusters = new double[n * k]; //cluster positions
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < n; j++) {
            c_clusters[i * k + j] = c_points[i * N + j];
        }
    }

    auto c_membership = new int[N]; //cluster number for each point
    for (int i = 0; i < N; i++) {
        c_membership[i] = -1;
    }

    auto c_membershipChanges = new int;

    //device variables init
    int* d_membershipChanges;
    double* d_points;
    //double* d_pointsSoA;
    double* d_clusters;
    int* d_membership;
    double* d_clusterSums;
    int* d_clusterCount;
    try {
        CUDA_CHECK(cudaMalloc(&d_membershipChanges, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_points, n * N * sizeof(double))); //AoS
        //CUDA_CHECK(cudaMalloc(&d_pointsSoA, n * N * sizeof(double))); //SoA
        CUDA_CHECK(cudaMalloc(&d_clusters, n * k * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_membership, N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_clusterSums, n * k * sizeof(double))); //AoS
        CUDA_CHECK(cudaMalloc(&d_clusterCount, k * sizeof(int)));
    }
    catch (CudaException& e) {
        printf("%s\n", e.what());
        goto CLEANUP;
    }
    //device variables copy
    try {
        CUDA_CHECK(cudaMemset(d_membershipChanges, 0, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_points, c_points, n * N * sizeof(double), cudaMemcpyHostToDevice));
        //CUDA_CHECK(cudaMemcpy(d_pointsSoA, c_pointsSoA, n * N * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_clusters, c_clusters, n * k * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_membership, d_membership, N * sizeof(int), cudaMemcpyHostToDevice));
    }
    catch (CudaException& e) {
        printf("%s\n", e.what());
        goto CLEANUP;
    }
    //grid and block sizes

    //N threads for point update, so
    auto pointsUpdateBlockSize = dim3(256);
    auto pointsUpdateGridSize = dim3((N + pointsUpdateBlockSize.x - 1) / pointsUpdateBlockSize.x);
    auto clustersUpdateBlockSize = dim3(32);
    auto clustersUpdateGridSize = dim3((k + clustersUpdateBlockSize.x - 1) / clustersUpdateBlockSize.x);

    //main kernel computations
    try {
        // initial reduction of clusterSums and clusterCount
        updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N, k, n, d_membershipChanges, d_points, d_clusters, d_membership, d_clusterSums, d_clusterCount);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(c_membership, d_membership, N * sizeof(int), cudaMemcpyDeviceToHost));

        auto c_pointsSoA = thrust::host_vector<double>(n * N);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < N; j++) {
                c_pointsSoA[i * N + j] = c_points[j * N + i];
            }
        }
        auto d_pointsSoA = thrust::device_vector<double>(N * n);
        thrust::copy(c_pointsSoA.begin(), c_pointsSoA.end(), d_pointsSoA.begin());
        for (auto i = 0; i < n; ++i) {
            auto sum = thrust::reduce(d_pointsSoA.begin(), d_pointsSoA.end(), 0.0);
        }

        //main loop
        auto counter = 0;
        while (true) {
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N, k, n, d_membershipChanges, d_points, d_clusters, d_membership, d_clusterSums, d_clusterCount);
            KERNEL_CHECK();
            CUDA_CHECK(cudaMemcpy(c_membershipChanges, d_membershipChanges, sizeof(int), cudaMemcpyDeviceToHost));
            updateClusters<<<clustersUpdateGridSize, clustersUpdateBlockSize>>>(
                N, k, n, d_clusters, d_clusterSums, d_clusterCount);
            counter++;
            if (counter >= maxIterations || *c_membershipChanges < membershipChangesThreshold) {
                KERNEL_CHECK();
                break;
            }
            KERNEL_CHECK();
        }
    }
    catch (CudaException& e) {
        printf("%s\n", e.what());
        goto CLEANUP;
    }

    //results

CLEANUP:
    delete c_membershipChanges;
    delete[] c_points;
    //delete[] c_pointsSoA;
    delete[] c_membership;
    delete[] c_clusters;
    cudaFree(d_membershipChanges);
    cudaFree(d_points);
    cudaFree(d_clusters);
    cudaFree(d_membership);
    cudaFree(d_clusterSums);
    cudaFree(d_clusterCount);
}

void LiveAverageImpl::computeClusterSumsAndCount(const double* d_points, const int* d_membership,
    double* d_cluster_sums, int* d_cluster_counts) {

    thrust::device_ptr<double> points_ptr(d_points);
    thrust::device_ptr<int> membership_ptr(d_membership);
    thrust::device_ptr<double> sums_ptr(d_cluster_sums);
    thrust::device_ptr<int> counts_ptr(d_cluster_counts);

    thrust::fill_n(thrust::device, sums_ptr, k * n, 0.0);
    thrust::fill_n(thrust::device, counts_ptr, k, 0);



    /*auto point_indices = thrust::make_counting_iterator(0);

    for (int d = 0; d < n; d++) {
        auto get_dim_value = [=] __device__ (int idx) {
            return points_ptr[idx * N + d];
        };

        auto dim_values = thrust::make_transform_iterator(point_indices, get_dim_value);

        thrust::reduce_by_key(
            thrust::device,
            membership_ptr, membership_ptr + N,
            dim_values,
            thrust::make_discard_iterator(),
            sums_ptr + d
        );
    }

    thrust::reduce_by_key(
        thrust::device,
        membership_ptr, membership_ptr + N,
        thrust::constant_iterator<int>(1),
        thrust::make_discard_iterator(),
        counts_ptr
    );*/
}

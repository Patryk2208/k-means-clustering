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

#define MAX_ITER 100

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
        CUDA_CHECK(cudaMemset(d_membership.get(), 1, N_ * sizeof(int))); //sets each byte to 0x01,
        //so each int becomes some big value 0x01010101, which is surely different than any cluster number

        //main loop
        auto counter = 0;
        while (true) {
            //remembering old membership for changes calculation
            CUDA_CHECK(
                cudaMemcpy(d_oldMembership.get(), d_membership.get(), N_ * sizeof(int), cudaMemcpyDeviceToDevice));

            //simple point update takes points in AoS because it seems faster
            updatePoints<<<pointsUpdateGridSize, pointsUpdateBlockSize>>>(
                N_, k_, n_, d_points.get(), d_clusters.get(), d_membership.get());
            KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());

            auto c_membershipChanges = getMembershipChanges(d_oldMembership.get(), d_membership.get());
            if (counter >= maxIterations_ || c_membershipChanges <= membershipChangesThreshold_) {
                break;
            }

            updateClusters(d_pointsSoA.get(), d_clusters.get(), d_membership.get());
            ///works todo maybe O(N*k*n) memory
            counter++;
            printf("iteration %d\n", counter);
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
    auto blockSize = 256;
    auto gridSize = (N_ + blockSize - 1) / blockSize;
    membershipChanges<<<gridSize, blockSize>>>(N_, k_, n_, d_oldMembership, d_membership);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    //currently binary indicator of change in oldMembership
    auto currentLength = N_;
    blockSize = 256;
    gridSize = (currentLength + blockSize - 1) / blockSize;
    int* preReduced = d_oldMembership;
    int* reduced;
    CUDA_CHECK(cudaMalloc(&reduced, gridSize * sizeof(int)));
    auto iter = 0;
    while (true || iter == MAX_ITER) {
        gridSize = (currentLength + blockSize - 1) / blockSize;
        countMembershipChanges<<<gridSize, blockSize>>>(currentLength, preReduced, reduced);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (iter == 0) {
            CUDA_CHECK(cudaMalloc(&preReduced, gridSize * sizeof(int)));
        }
        if (gridSize <= 1) {
            int res;
            CUDA_CHECK(cudaMemcpy(&res, reduced, sizeof(int), cudaMemcpyDeviceToHost));

            CUDA_CHECK(cudaFree(preReduced));
            CUDA_CHECK(cudaFree(reduced));

            return res;
        }
        std::swap(preReduced, reduced);
        currentLength = gridSize;
        iter++;
    }
}

/*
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
*/

void SumClustersImpl::updateClusters(const double *d_points, double *d_clusters, const int *d_membership) const {
    double* d_clusterSums; //sum of each dimension in AoS
    CUDA_CHECK(cudaMalloc(&d_clusterSums, k_ * n_ * sizeof(double)));
    reduceClusterSums(d_points, d_membership, d_clusterSums);

    double* d_clusterCount;
    CUDA_CHECK(cudaMalloc(&d_clusterCount, k_ * sizeof(double)));
    reduceClusterCount(d_points, d_membership, d_clusterCount);

    //printClusterMetadata(d_clusterSums, d_clusterCount);

    auto blockSize = dim3(32, 32); //assuming 1024 threads per sm
    updateClusterCentroid<<<1, blockSize>>>(k_, n_, d_clusters, d_clusterSums, d_clusterCount);
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_clusterSums));
    CUDA_CHECK(cudaFree(d_clusterCount));
}

void SumClustersImpl::reduceClusterSums(const double *d_points, const int *d_membership, double *d_clusterSums) const {
    double* d_pointsCopy;
    CUDA_CHECK(cudaMalloc(&d_pointsCopy, N_ * n_ * sizeof(double)));

    for (auto clusterId = 0; clusterId < k_; ++clusterId) {
        auto currentLength = N_;
        auto blockSize = dim3(256, 4);//2
        auto gridSize = dim3(
            (currentLength + blockSize.x - 1) / blockSize.x,
            (n_ + blockSize.y - 1) / blockSize.y);

        CUDA_CHECK(cudaMemcpy(d_pointsCopy, d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToDevice));

        //we want the sum buffers to be SoA
        double* preReducedClusterSums = d_pointsCopy;
        double* reducedClusterSums;
        CUDA_CHECK(cudaMalloc(&reducedClusterSums, gridSize.x * n_ * sizeof(double)));

        //initial reduce
        sumPointsInitial<<<gridSize, blockSize>>>(N_, k_, n_, clusterId, d_membership, preReducedClusterSums, reducedClusterSums);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (gridSize.x <= 1) {
            //now SoA reducedClusterSums is reduced to length 1 so we have n_ elements, so all clusterId's dims,
            //so we can copy one cluster to clusterSums making it AoS
            CUDA_CHECK(
                cudaMemcpy(d_clusterSums + clusterId * n_, reducedClusterSums, n_ * sizeof(double),
                    cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaFree(reducedClusterSums));
            continue;
        }
        CUDA_CHECK(cudaMalloc(&preReducedClusterSums, gridSize.x * n_ * sizeof(double)));
        std::swap(preReducedClusterSums, reducedClusterSums);
        currentLength = static_cast<int>(gridSize.x);

        auto iter = 0;
        while (true || iter == MAX_ITER) {
            gridSize = dim3(
                (currentLength + blockSize.x - 1) / blockSize.x,
                (n_ + blockSize.y - 1) / blockSize.y);
            reducePoints<<<gridSize, blockSize>>>(currentLength, k_, n_, preReducedClusterSums, reducedClusterSums);
            KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            if (gridSize.x <= 1) {
                //now SoA reducedClusterSums is reduced to length 1 so we have n_ elements, so all clusterId's dims,
                //so we can copy one cluster to clusterSums making it AoS
                CUDA_CHECK(
                    cudaMemcpy(d_clusterSums + clusterId * n_, reducedClusterSums, n_ * sizeof(double),
                        cudaMemcpyDeviceToDevice));

                CUDA_CHECK(cudaFree(preReducedClusterSums));
                CUDA_CHECK(cudaFree(reducedClusterSums));
                break;
            }
            std::swap(preReducedClusterSums, reducedClusterSums);
            currentLength = static_cast<int>(gridSize.x);
            iter++;
        }
    }
    CUDA_CHECK(cudaFree(d_pointsCopy));
}

void SumClustersImpl::reduceClusterCount(const double *d_points, const int *d_membership, double *d_clusterCount) const {
    double* d_partialPointsCopy;
    CUDA_CHECK(cudaMalloc(&d_partialPointsCopy, N_ * sizeof(double)));

    for (auto clusterId = 0; clusterId < k_; ++clusterId) {
        auto currentLength = N_;
        auto blockSize = dim3(256); //2
        auto gridSize = dim3((currentLength + blockSize.x - 1) / blockSize.x);

        CUDA_CHECK(cudaMemcpy(d_partialPointsCopy, d_points, N_ * sizeof(double), cudaMemcpyDeviceToDevice));

        double* preReducedClusterCount = d_partialPointsCopy;
        double* reducedClusterCount;
        CUDA_CHECK(cudaMalloc(&reducedClusterCount, gridSize.x * sizeof(double)));

        //initial reduce
        countPointsInitial<<<gridSize, blockSize>>>(N_, k_, n_, clusterId, d_membership, preReducedClusterCount, reducedClusterCount);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        if (gridSize.x <= 1) {
            //now SoA reducedClusterCount is reduced to length 1 so we have the count of clusterId's
            CUDA_CHECK(
                cudaMemcpy(d_clusterCount + clusterId, reducedClusterCount, sizeof(double), cudaMemcpyDeviceToDevice
                ));
            CUDA_CHECK(cudaFree(reducedClusterCount));
            continue;
        }
        CUDA_CHECK(cudaMalloc(&preReducedClusterCount, gridSize.x * sizeof(double)));
        std::swap(preReducedClusterCount, reducedClusterCount);
        currentLength = static_cast<int>(gridSize.x);

        auto iter = 0;
        while (true) {
            gridSize = dim3((currentLength + blockSize.x - 1) / blockSize.x);
            reducePoints<<<gridSize, blockSize>>>(currentLength, k_, n_, preReducedClusterCount, reducedClusterCount);
            KERNEL_CHECK();
            CUDA_CHECK(cudaDeviceSynchronize());
            if (gridSize.x <= 1) {
                //now SoA reducedClusterCount is reduced to length 1 so we have the count of clusterId's
                CUDA_CHECK(
                    cudaMemcpy(d_clusterCount + clusterId, reducedClusterCount, sizeof(double), cudaMemcpyDeviceToDevice
                    ));

                CUDA_CHECK(cudaFree(preReducedClusterCount)); //so we dont free the pointsCopy
                CUDA_CHECK(cudaFree(reducedClusterCount));
                break;
            }
            std::swap(preReducedClusterCount, reducedClusterCount);
            currentLength = static_cast<int>(gridSize.x);
            iter++;
        }
    }
    CUDA_CHECK(cudaFree(d_partialPointsCopy));
}


/*
void SumClustersImpl::updateClusters(const double *d_points, double *d_clusters, const int *d_membership) const {
    auto d_pointsCopy = CudaResource<double>(N_ * n_);

    auto reducePointsInitialBlockSize = dim3(256, 4);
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
*/


void SumClustersImpl::printCurrentState(const double *d_points, const int *d_membership, const double *d_clusters) const {
    auto p_p = new double[N_ * n_];
    auto p_c = new double[k_ * n_];
    auto p_mem = new int[N_];
    CUDA_CHECK(cudaMemcpy(p_p, d_points, N_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_c, d_clusters, k_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(p_mem, d_membership, N_ * sizeof(int), cudaMemcpyDeviceToHost));
    std::cout << "points and membership" << std::endl;
    for (int i = 0; i < N_; i++) {
        std::cout << p_mem[i] << " :  ";
        for (int j = 0; j < n_; j++) {
            std::cout << p_p[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "clusters" << std::endl;
    for (int i = 0; i < k_; i++) {
        for (int j = 0; j < n_; j++) {
            std::cout << p_c[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    delete[] p_p;
    delete[] p_c;
    delete[] p_mem;
}

void SumClustersImpl::printClusterMetadata(const double *d_clusterSums, const double *d_clusterCount) const {
    auto c_clusterSums = new double[k_ * n_];
    CUDA_CHECK(cudaMemcpy(c_clusterSums, d_clusterSums, k_ * n_ * sizeof(double), cudaMemcpyDeviceToHost));
    auto c_clusterCount = new double[k_];
    CUDA_CHECK(cudaMemcpy(c_clusterCount, d_clusterCount, k_ * sizeof(double), cudaMemcpyDeviceToHost));
    std::cout << "cluster count and sums" << std::endl;
    for (int i = 0; i < k_; i++) {
        std::cout << c_clusterCount[i] << " : ";
        for (int j = 0; j < n_; j++) {
            std::cout << c_clusterSums[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    delete[] c_clusterSums;
    delete[] c_clusterCount;
}
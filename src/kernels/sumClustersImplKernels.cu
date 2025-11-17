//
// Created by patryk on 11/15/25.
//

#include <cuda/std/cfloat>

__global__ void updatePoints(
    int N,
    int k,
    int n,
    const double* d_points,
    const double* d_clusters,
    int* d_membership
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= N) return;

    //updating distance from all cluster centroids
    auto min_dist = DBL_MAX;
    int closest_cluster = -1;
    for (int cluster_id = 0; cluster_id < k; cluster_id++) {
        double dist = 0.0;
        for (int i = 0; i < n; ++i) {
            auto diff = d_points[i * N + pointId] - d_clusters[cluster_id * k + i];
            dist += diff * diff;
        }

        //finding new closest cluster
        if (dist < min_dist) {
            min_dist = dist;
            closest_cluster = cluster_id;
        }
    }

    //if point did not change clusters we finish, otherwise we change the membership array
    if (closest_cluster != d_membership[pointId]) {
        d_membership[pointId] = closest_cluster;
    }
}

__global__ void membershipChanges(
    int N,
    int k,
    int n,
    int* d_old_membership,
    const int* d_membership
    ) {
    auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= N) return;
    d_old_membership[pointId] = (d_old_membership[pointId] != d_membership[pointId]) ? 1 : 0;
}

__global__ void countMembershipChanges(
    int N,
    int k,
    int n,
    int* d_membershipChangesMarked,
    int* d_blockResults
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= N) return;

    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (gap >= blockDim.x && threadIdx.x == 0) {
            d_blockResults[blockIdx.x] = d_membershipChangesMarked[pointId];
            return;
        }
        d_membershipChangesMarked[pointId] += d_membershipChangesMarked[pointId + gap];
        gap <<= 1;
        __syncthreads();
    }
}

__global__ void sumPointsInitial(
    int N,
    int k,
    int n,
    const int clusterId,
    const int* d_membership,
    double* d_pointsCopy,
    double* d_blockResults
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;

    __syncthreads();
    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (gap >= blockDim.x && threadIdx.x == 0) {
            d_blockResults[blockIdx.x] = d_pointsCopy[dimId * N + pointId];
            return;
        }
        auto sum = 0.0;
        if (d_membership[pointId] == clusterId) {
            sum += d_pointsCopy[dimId * N + pointId];
        }
        if (d_membership[pointId + gap] == clusterId) {
            sum += d_pointsCopy[dimId * N + pointId + gap];
        }
        d_pointsCopy[dimId * N + pointId] = sum;
        gap <<= 1;
        __syncthreads();
    }
}

__global__ void reducePoints(
    int N,
    int k,
    int n,
    double* d_input,
    double* d_blockResults
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;

    __syncthreads();
    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (gap >= blockDim.x && threadIdx.x == 0) {
            d_blockResults[blockIdx.x] = d_input[dimId * N + pointId];
            return;
        }
        d_input[dimId * N + pointId] += d_input[dimId * N + pointId + gap];
        gap <<= 1;
        __syncthreads();
    }
}


__global__ void countPointsInitial(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy,
    double* d_blockResults
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;

    __syncthreads();
    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (gap >= blockDim.x && threadIdx.x == 0) {
            d_blockResults[blockIdx.x] = d_pointsCopy[dimId * N + pointId];
            return;
        }
        double sum = 0;
        if (d_membership[pointId] == clusterId) {
            sum += 1;
        }
        if (d_membership[pointId + gap] == clusterId) {
            sum += 1;
        }
        d_pointsCopy[dimId * N + pointId] = sum;
        gap <<= 1;
        __syncthreads();
    }
}

__global__ void updateClusterCentroid(
    int clusterId,
    int n,
    double* d_cluster,
    const double* clusterSums,
    const double* clusterCount
    ) {
    auto dimId = blockIdx.x * blockDim.x + threadIdx.x;
    if (dimId >= n) return;
    d_cluster[clusterId * n + dimId] = clusterSums[dimId] / *clusterCount;
}
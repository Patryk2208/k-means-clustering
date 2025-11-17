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
    int* d_membershipChangesMarked
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= N) return;

    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0 || gap >= blockDim.x) {
            return;
        }
        d_membershipChangesMarked[pointId] += d_membershipChangesMarked[pointId + gap];
        gap <<= 1;
        __syncthreads();
    }
}

__global__ void pointsSum(
    int N,
    int k,
    int n,
    double* d_points_copy,
    const int* d_membership
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto clusterId = blockIdx.y * blockDim.y + threadIdx.y;
    const auto dimId = blockIdx.z * blockDim.z + threadIdx.z;
    if (pointId >= N || clusterId >= k || dimId >= n) return;

    __syncthreads();
    int gap = 1;
    while (true) {
        if (pointId % (gap * 2) != 0 || gap >= blockDim.x) {
            return;
        }
        auto sum = 0.0;
        if (d_membership[pointId] == clusterId) {
            sum += d_points_copy[dimId * N + pointId];
        }
        if (d_membership[pointId + gap] == clusterId) {
            sum += d_points_copy[dimId * N + pointId + gap];
        }
        d_points_copy[dimId * N + pointId] = sum;
        gap <<= 1;
        __syncthreads();
    }
}

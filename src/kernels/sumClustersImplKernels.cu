//
// Created by patryk on 11/15/25.
//

#include <cstdio>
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
            auto diff = d_points[pointId * n + i] - d_clusters[cluster_id * n + i];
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
    const int size,
    int* d_input,
    int* d_output
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= size) return;

    int gap = 1;
    while (true) {
        if ((gap >= size || gap >= blockDim.x) && threadIdx.x == 0) {
            d_output[blockIdx.x] = d_input[pointId];
            return;
        }
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (pointId + gap < size) {
            d_input[pointId] += d_input[pointId + gap];
        }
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

    int gap = 1;
    if (pointId % (gap * 2) != 0) {
        return;
    }
    auto sum = 0.0;
    if (d_membership[pointId] == clusterId) {
        sum += d_pointsCopy[dimId * N + pointId];
    }
    if (pointId + gap < N && d_membership[pointId + gap] == clusterId) {
        sum += d_pointsCopy[dimId * N + pointId + gap];
    }
    //printf("at blockId=%d pointId=%d and clusterId=%d, gap=%d, membership was %d, membership + gap waws %d, sum was %f\n",
    //    blockIdx.x, pointId, clusterId, gap, d_membership[pointId], pointId + gap < N ? d_membership[pointId + gap] : -1, sum);
    d_pointsCopy[dimId * N + pointId] = sum;
    gap <<= 1;
    __syncthreads();
    while (true) {
        if ((gap >= N || gap >= blockDim.x) && threadIdx.x == 0) {
            //printf("blockId=%d, dimId=%d, pointId=%d, writing %f at %d\n", blockIdx.x, dimId, threadIdx.x, d_pointsCopy[dimId * N + pointId], dimId * gridDim.x + blockIdx.x);
            d_blockResults[dimId * gridDim.x + blockIdx.x] = d_pointsCopy[dimId * N + pointId];
            return;
        }
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (pointId + gap < N) {
            d_pointsCopy[dimId * N + pointId] += d_pointsCopy[dimId * N + pointId + gap];
        }
        //printf("at blockId=%d pointId=%d, dimId=%d, clusterId=%d, gap=%d, to [%d]:%f added [%d]:%f\n",
        //    blockIdx.x, pointId, dimId, clusterId, gap, dimId * N + pointId, d_pointsCopy[dimId * N + pointId], dimId * N + pointId + gap, d_pointsCopy[dimId * N + pointId + gap]);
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

    int gap = 1;
    while (true) {
        if ((gap >= N || gap >= blockDim.x) && threadIdx.x == 0) {
            //printf("dimId = %d, pointId = %d, writing %f at %d\n", dimId, threadIdx.x, d_input[dimId * N + pointId], dimId * gridDim.x + blockIdx.x);
            d_blockResults[dimId * gridDim.x + blockIdx.x] = d_input[dimId * N + pointId];
            return;
        }
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (pointId + gap < N) {
            d_input[dimId * N + pointId] += d_input[dimId * N + pointId + gap];
        }
        //printf("at pointId=%d, dimId=%d, gap=%d, to [%d]:%f added [%d]:%f\n",
        //    pointId, dimId, gap, dimId * N + pointId, d_input[dimId * N + pointId], dimId * N + pointId + gap, d_input[dimId * N + pointId + gap]);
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

    int gap = 1;
    if (pointId % (gap * 2) != 0) {
        return;
    }
    double sum = 0;
    if (d_membership[pointId] == clusterId) {
        sum += 1;
    }
    if (pointId + gap < N && d_membership[pointId + gap] == clusterId) {
        sum += 1;
    }
    //printf("at pointId=%d and clusterId=%d, gap=%d, membership was %d, membership + gap waws %d, count was %f\n",
    //    pointId, clusterId, gap, d_membership[pointId], pointId + gap < N ? d_membership[pointId + gap] : -1, sum);
    d_pointsCopy[dimId * N + pointId] = sum;
    gap <<= 1;
    __syncthreads();
    while (true) {
        if ((gap >= N || gap >= blockDim.x) && threadIdx.x == 0) {
            //printf("dimId = %d, pointId = %d, writing %f at %d\n", dimId, threadIdx.x, d_pointsCopy[dimId * N + pointId], dimId * gridDim.x + blockIdx.x);
            d_blockResults[dimId * gridDim.x + blockIdx.x] = d_pointsCopy[dimId * N + pointId];
            return;
        }
        if (pointId % (gap * 2) != 0) {
            return;
        }
        if (pointId + gap < N) {
            d_pointsCopy[dimId * N + pointId] += d_pointsCopy[dimId * N + pointId + gap];
        }
        //printf("at pointId=%d, dimId=%d, clusterId=%d, gap=%d, to [%d]:%f added [%d]:%f\n",
        //    pointId, dimId, clusterId, gap, dimId * N + pointId, d_pointsCopy[dimId * N + pointId], dimId * N + pointId + gap, d_pointsCopy[dimId * N + pointId + gap]);
        gap <<= 1;
        __syncthreads();
    }
}

__global__ void updateClusterCentroid(
    int k,
    int n,
    double* d_cluster,
    const double* clusterSums,
    const double* clusterCount
    ) {
    auto clusterId = blockIdx.x * blockDim.x + threadIdx.x;
    auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (dimId >= n || clusterId >= k) return;
    d_cluster[clusterId * n + dimId] = clusterSums[clusterId * n + dimId] / clusterCount[clusterId];
}
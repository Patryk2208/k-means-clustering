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
    extern __shared__ double sharedMemory[];
    // Layout of shared memory:
    // first k*n doubles: d_clusters - readonly
    double* d_clustersShared = sharedMemory;
    //shared memory initialization
    for (auto idx = threadIdx.x; idx < k * n; idx += blockDim.x) {
        d_clustersShared[idx] = d_clusters[idx];
    }
    __syncthreads();
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointId >= N) return;

    //updating distance from all cluster centroids
    auto min_dist = DBL_MAX;
    int closest_cluster = -1;
    for (int cluster_id = 0; cluster_id < k; cluster_id++) {
        double dist = 0.0;
        for (int i = 0; i < n; ++i) {
            auto diff = d_points[i * N + pointId] - d_clustersShared[cluster_id * n + i];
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
    d_old_membership[pointId] = d_old_membership[pointId] != d_membership[pointId];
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

__global__ void preparePointsForSumReduction(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;
    if (d_membership[pointId] != clusterId) {
        d_pointsCopy[dimId * N + pointId] = 0.0;
    }
}

__global__ void reducePoints(
    int N,
    int k,
    int n,
    double* d_input,
    double* d_blockResults
    ) {
    extern __shared__ double sharedMemory[];
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;
    // Layout of shared memory:
    // first blockDim.x * blockDim.y doubles: d_input for the block
    double* d_inputShared = sharedMemory;
    //shared memory initialization
    d_inputShared[threadIdx.y * blockDim.x + threadIdx.x] = d_input[dimId * N + pointId];
    //printf("blockId=%d, at pointId=%d, dimId=%d, at %d, loaded %f from %d\n", blockIdx.x, pointId, dimId, threadIdx.y * blockDim.x + threadIdx.x, d_input[dimId * N + pointId], dimId * N + pointId);

    __syncthreads();

    for (auto offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset && pointId + offset < N) {
            d_inputShared[threadIdx.y * blockDim.x + threadIdx.x] += d_inputShared[
                threadIdx.y * blockDim.x + threadIdx.x + offset];
            //printf("blockId=%d, at pointId=%d, dimId=%d, offset=%d, so in block threadIdx.x=%d, threadIdx.y=%d, to [%d]:%f added [%d]:%f\n", blockIdx.x,
            //    pointId, dimId, offset, threadIdx.x, threadIdx.y, threadIdx.y * blockDim.x + threadIdx.x, d_inputShared[threadIdx.y * blockDim.x + threadIdx.x],
            //    threadIdx.y * blockDim.x + threadIdx.x + offset, d_inputShared[threadIdx.y * blockDim.x + threadIdx.x + offset]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        //printf("blockId=%d, dimId=%d, threadIdx.x=%d, at res %d writing %f at %d\n", blockIdx.x, dimId, threadIdx.x, dimId * gridDim.x + blockIdx.x, d_inputShared[threadIdx.y * blockDim.x + threadIdx.x], threadIdx.y * blockDim.x + threadIdx.x);
        d_blockResults[dimId * gridDim.x + blockIdx.x] = d_inputShared[threadIdx.y * blockDim.x + threadIdx.x];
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

__global__ void preparePointsForCountReduction(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy
    ) {
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;
    d_pointsCopy[dimId * N + pointId] = d_membership[pointId] == clusterId;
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
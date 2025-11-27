//
// Created by patryk on 11/15/25.
//

#include <cstdio>
#include <types.hpp>
#include <cuda/std/cfloat>

//profiling changes ordered per commit and independently, so each commit has change 2, 3, ...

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

    //loading all dims of a point once for memory efficiency, !!!only for our n<20 requirement 25->40
    double point[MAX_DIMENSIONS];
    for (int i = 0; i < n; ++i) {
        point[i] = d_points[i * N + pointId];
    }

    //updating distance from all cluster centroids
    auto min_dist = DBL_MAX;
    int closest_cluster = -1;
    for (int cluster_id = 0; cluster_id < k; cluster_id++) {
        double dist = 0.0;
        for (int i = 0; i < n; ++i) {
            auto diff = point[i] - d_clustersShared[cluster_id * n + i];
            dist = fma(diff, diff, dist); //change 3
        }

        //finding new closest cluster
        if (dist < min_dist) {
            min_dist = dist;
            closest_cluster = cluster_id;
        }
    }

    //if point did not change clusters we finish, otherwise we change the membership array
    //change 2, we always write for better coalescing
    d_membership[pointId] = closest_cluster;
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

//change 5
__global__ void countMembershipChanges(
    const int size,
    int* d_input,
    int* d_output
    ) {
    extern __shared__ int sharedMemoryInt[];
    const auto pointId = blockIdx.x * 2 * blockDim.x + threadIdx.x; //change 4
    if (pointId >= size) return;
    // Layout of shared memory:
    // first blockDim.x ints: d_input for the block
    int* d_inputShared = sharedMemoryInt;
    //shared memory initialization
    int shmAdd = 0; //change 4 halfing the grid size 25->40
    if (pointId + blockDim.x < size) {
        shmAdd = d_input[pointId + blockDim.x];
    }
    d_inputShared[threadIdx.x] = d_input[pointId] + shmAdd;
    //printf("blockId=%d, at pointId=%d, at %d, loaded %d from %d\n", blockIdx.x, pointId, threadIdx.x, d_input[pointId], pointId);

    __syncthreads();

    for (auto offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset && pointId + offset < size) {
            d_inputShared[threadIdx.x] += d_inputShared[threadIdx.x + offset];
            //printf("blockId=%d, at pointId=%d, offset=%d, so to [%d]:%d added [%d]:%d\n", blockIdx.x,
            //    pointId, offset, threadIdx.x, d_inputShared[threadIdx.x], threadIdx.x + offset, d_inputShared[threadIdx.x + offset]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        //printf("blockId=%d, at res %d writing %d at %d\n", blockIdx.x, blockIdx.x, d_inputShared[threadIdx.x], threadIdx.x);
        d_output[blockIdx.x] = d_inputShared[threadIdx.x];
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

__global__ void reducePoints(
    int N,
    int k,
    int n,
    double* d_input,
    double* d_blockResults
    ) {
    extern __shared__ double sharedMemory[];
    const auto pointId = blockIdx.x * 2 * blockDim.x + threadIdx.x; //change 4
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (pointId >= N || dimId >= n) return;
    // Layout of shared memory:
    // first blockDim.x * blockDim.y doubles: d_input for the block
    double* d_inputShared = sharedMemory;
    //shared memory initialization
    double shmAdd = 0.0; //change 4 halfing the grid size 25->40
    if (pointId + blockDim.x < N) {
        shmAdd = d_input[dimId * N + pointId + blockDim.x];
    }
    d_inputShared[threadIdx.y * blockDim.x + threadIdx.x] = d_input[dimId * N + pointId] + shmAdd;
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
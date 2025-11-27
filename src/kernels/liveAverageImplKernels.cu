//
// Created by patryk on 11/15/25.
//

#include "kernels/liveAverageImplKernels.cuh"

#include <types.hpp>
#include <cuda/std/atomic>
#include <cuda/std/cfloat>

__global__ void calculateInitialMemberships(
    int N,
    int k,
    int n,
    const double *d_points,
    int *d_membership,
    const double *d_clusters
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

    //loading all dims of a point once for memory efficiency, !!!only for our n<20 requirement, change 3 30->40%mem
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
            dist = fma(diff, diff, dist);
        }

        //finding new closest cluster
        if (dist < min_dist) {
            min_dist = dist;
            closest_cluster = cluster_id;
        }
    }
    d_membership[pointId] = closest_cluster;
}


__global__ void updatePoints(
    const int N,
    const int k,
    const int n,
    int* d_membershipChanges,
    const double *d_points,
    const double *d_clusters,
    int *d_membership,
    double *d_clusterSums,
    int *d_clusterCount
    ) {
    extern __shared__ double sharedMemory[];
    // Layout of shared memory:
    // first k*n doubles: d_clusters - readonly
    // next k*n doubles: d_clusterSums - helper for faster atomic writes
    // next k ints: d_clusterCount - helper for faster atomic writes
    // next int for d_membershipChanges - helper for faster atomic writes
    double* d_clustersShared = sharedMemory;
    double* d_clusterSumsShared = sharedMemory + k * n;
    int* d_clusterCountShared = (int*)(sharedMemory + 2 * (k * n));
    int* d_membershipChangesShared = ((int*)(sharedMemory + 2 * (k * n))) + k;
    //shared memory initialization
    for (auto idx = threadIdx.x; idx < k * n; idx += blockDim.x) {
        d_clustersShared[idx] = d_clusters[idx];
    }
    for (auto idx = threadIdx.x; idx < k * n; idx += blockDim.x) {
        d_clusterSumsShared[idx] = 0.0;
    }
    for (auto idx = threadIdx.x; idx < k; idx += blockDim.x) {
        d_clusterCountShared[idx] = 0;
    }
    if (threadIdx.x == 0) {
        *d_membershipChangesShared = 0;
    }
    __syncthreads();
    const auto pointId = blockIdx.x * blockDim.x + threadIdx.x;
    auto isThreadInBounds = pointId < N;

    if (isThreadInBounds) {
        //loading all dims of a point once for memory efficiency, !!!only for our n<20 requirement, change 3 30->40%mem
        //best memory bandwidth but slower!!!
        /*double point[MAX_DIMENSIONS];
        for (int i = 0; i < n; ++i) {
            point[i] = d_points[pointId * n + i];
        }*/

        //updating distance from all cluster centroids
        auto min_dist = DBL_MAX;
        int closest_cluster = -1;
        for (int cluster_id = 0; cluster_id < k; cluster_id++) {
            double dist = 0.0;
            for (int i = 0; i < n; ++i) {
                auto diff = d_points[i * N + pointId]/*point[i]*/ - d_clustersShared[cluster_id * n + i];
                dist = fma(diff, diff, dist);
            }

            //finding new closest cluster
            if (dist < min_dist) {
                min_dist = dist;
                closest_cluster = cluster_id;
            }
        }
        //change 2, only one read call to d_membership
        const auto pointMembership = d_membership[pointId];
        d_membership[pointId] = closest_cluster;

        //if point did not change clusters we finish, otherwise we do this
        //we can do all atomics with _block option as they are in shared memory of the block
        if (closest_cluster != pointMembership) {

            //we increment changes of clusters for the stop condition
            atomicAdd_block(d_membershipChangesShared, 1);

            //since it changed clusters we add to the new cluster's sum and subtract from the old cluster's sum atomically
            //this way we do not need to calculate the new centroid averages later
            atomicAdd_block(&d_clusterCountShared[closest_cluster], 1);
            atomicSub_block(&d_clusterCountShared[pointMembership], 1);
            for (auto i = 0; i < n; ++i) {
                const auto val = d_points[i * N + pointId];
                atomicAdd_block(&d_clusterSumsShared[closest_cluster * n + i], val/*point[i]*/);
                atomicAdd_block(&d_clusterSumsShared[pointMembership * n + i], -val/*point[i]*/);
            }
        }
    }
    __syncthreads();
    for (auto idx = threadIdx.x; idx < k * n; idx += blockDim.x) {
        if (d_clusterSumsShared[idx] != 0.0) {
            atomicAdd(&d_clusterSums[idx], d_clusterSumsShared[idx]);
        }
    }
    for (auto idx = threadIdx.x; idx < k; idx += blockDim.x) {
        if (d_clusterCountShared[idx] != 0) {
            atomicAdd(&d_clusterCount[idx], d_clusterCountShared[idx]);
        }
    }
    if (threadIdx.x == 0) {
        atomicAdd(d_membershipChanges, *d_membershipChangesShared);
    }
}

__global__ void updateClusters(
    const int N,
    const int k,
    const int n,
    const int fallbackIndexForEmtpyClusterCase,
    const double *d_points,
    double *d_clusters,
    double *d_clusterSums,
    const int *d_clusterCount
    ) {
    const auto clusterId = blockIdx.x * blockDim.x + threadIdx.x;
    const auto dimId = blockIdx.y * blockDim.y + threadIdx.y;
    if (clusterId >= k || dimId >= n) return;

    //thanks to the live average calculation all we need to do is just assign new centroid positions
    const auto clusterCount = d_clusterCount[clusterId];
    if (clusterCount == 0) {
        d_clusters[clusterId * n + dimId] = d_points[fallbackIndexForEmtpyClusterCase * n + dimId];
        d_clusterSums[clusterId * n + dimId] = 0.0;
    }
    else {
        d_clusters[clusterId * n + dimId] = d_clusterSums[clusterId * n + dimId] / clusterCount;
    }
}
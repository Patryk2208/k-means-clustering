//
// Created by patryk on 11/15/25.
//

#include "kernels/liveAverageImplKernels.cuh"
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

    //if point did not change clusters we finish, otherwise we do this
    if (closest_cluster != d_membership[pointId]) {

        //we increment changes of clusters for the stop condition
        atomicAdd(d_membershipChanges, 1);

        //since it changed clusters we add to the new cluster's sum and subtract from the old cluster's sum atomically
        //this way we do not need to calculate the new centroid averages later
        atomicAdd(&d_clusterCount[closest_cluster], 1);
        atomicSub(&d_clusterCount[d_membership[pointId]], 1);
        for (auto i = 0; i < n; ++i) {
            const auto val = d_points[pointId * n + i];
            atomicAdd(&d_clusterSums[closest_cluster * n + i], val);
            atomicAdd(&d_clusterSums[d_membership[pointId] * n + i], -val); //todo find atomicSub for doubles
        }

        d_membership[pointId] = closest_cluster;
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
    //todo divide into n * k threads so thread per dim of a kernel not per kernel, extremely minimal optimization though
    const auto clusterId = blockIdx.x * blockDim.x + threadIdx.x;
    if (clusterId >= k) return;

    //thanks to the live average calculation all we need to do is just assign new centroid positions
    const auto clusterCount = d_clusterCount[clusterId];
    if (clusterCount == 0) {
        for (auto i = 0; i < n; ++i) {
            d_clusters[clusterId * n + i] = d_points[fallbackIndexForEmtpyClusterCase * n + i];
            d_clusterSums[clusterId * n + i] = 0.0;
        }
    }
    for (auto i = 0; i < n; ++i) {
        const auto newPos = d_clusterSums[clusterId * n + i] / clusterCount;
        d_clusters[clusterId * n + i] = newPos;
    }
}

__global__ void determineInitialClusterAverages(
    int N,
    int k,
    int n,
    const double* d_points,
    const double* d_clusters,
    const int* d_membership,
    double* d_clusterSums,
    int* d_clusterCount
    ) {

}
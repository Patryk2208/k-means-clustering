//
// Created by patryk on 11/15/25.
//

#ifndef LIVEAVERAGEIMPLKERNELS_CUH
#define LIVEAVERAGEIMPLKERNELS_CUH

__global__ void calculateInitialMemberships(
    int N,
    int k,
    int n,
    const double *d_points,
    int *d_membership,
    const double *d_clusters
    );

/**
 * Calculates the distance from the centroids, then if membership was changed, it updates the block-scoped counters for
 * membership changes, cluster sums and cluster counts, then at the end, it updates the global counters once
 * @param N
 * @param k
 * @param n
 * @param d_membershipChanges
 * @param d_points
 * @param d_clusters
 * @param d_membership
 * @param d_clusterSums
 * @param d_clusterCount
 */
__global__ void updatePoints(
    int N,
    int k,
    int n,
    int* d_membershipChanges,
    const double* d_points,
    const double* d_clusters,
    int* d_membership,
    double* d_clusterSums,
    int* d_clusterCount
    );

__global__ void updateClusters(
    int N,
    int k,
    int n,
    int fallbackIndexForEmtpyClusterCase,
    const double* d_points,
    double* d_clusters,
    double* d_clusterSums,
    const int* d_clusterCount
    );

#endif //LIVEAVERAGEIMPL_CUH

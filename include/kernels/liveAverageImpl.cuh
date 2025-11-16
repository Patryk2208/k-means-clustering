//
// Created by patryk on 11/15/25.
//

#ifndef LIVEAVERAGEIMPL_CUH
#define LIVEAVERAGEIMPL_CUH
#include "cuda_runtime.h"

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
    const double* d_clusters,
    double* d_clusterSums,
    int* d_clusterCount
    );

//todo simple reduction sum can be done with thrust for now
__global__ void determineInitialClusterAverages(
    int N,
    int k,
    int n,
    const double* d_points,
    const double* d_clusters,
    const int* d_membership,
    double* d_clusterSums,
    int* d_clusterCount
    );

#endif //LIVEAVERAGEIMPL_CUH

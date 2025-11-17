//
// Created by patryk on 11/15/25.
//

#ifndef SUMCLUSTERSIMPL_CUH
#define SUMCLUSTERSIMPL_CUH

#include <cuda_runtime.h>

__global__ void updatePoints(
    int N,
    int k,
    int n,
    const double* d_points,
    const double* d_clusters,
    int* d_membership
    );

__global__ void membershipChanges(
    int N,
    int k,
    int n,
    int* d_old_membership,
    const int* d_membership
    );

__global__ void countMembershipChanges(
    int N,
    int k,
    int n,
    int* d_membershipChangesMarked,
    int* d_blockResults
    );

__global__ void sumPointsInitial(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy,
    double* d_blockResults
    );

__global__ void reducePoints(
    int N,
    int k,
    int n,
    double* d_input,
    double* d_blockResults
    );

__global__ void countPointsInitial(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy,
    double* d_blockResults
    );

__device__ void updateCluster(
    int clusterId,
    int n,
    double* d_cluster,
    const double* clusterSums,
    double clusterCount
    );

#endif //SUMCLUSTERSIMPL_CUH

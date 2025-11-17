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
    int* d_membershipChangesMarked
    );

__global__ void pointsSum(
    int N,
    int k,
    int n,
    double* d_points_copy,
    const double* d_clusters,
    const int* d_membership
    );

#endif //SUMCLUSTERSIMPL_CUH

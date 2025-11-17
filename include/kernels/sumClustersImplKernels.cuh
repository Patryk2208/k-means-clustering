//
// Created by patryk on 11/15/25.
//

#ifndef SUMCLUSTERSIMPLKERNELS_CUH
#define SUMCLUSTERSIMPLKERNELS_CUH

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

__global__ void updateClusterCentroid(
    int clusterId,
    int n,
    double* d_cluster,
    const double* clusterSums,
    const double* clusterCount
    );

#endif //SUMCLUSTERSIMPLKERNELS_CUH

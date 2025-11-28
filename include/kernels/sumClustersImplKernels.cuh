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

/**
 * Simple reduction
 * @param size
 * @param d_input
 * @param d_output
 */
__global__ void countMembershipChanges(
    int size,
    int* d_input,
    int* d_output
    );

//simplified in place just zeroing wrong clusters
__global__ void preparePointsForSumReduction(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy
    );


/**
 * 2-dimensional reduction that reduces all dimension of an array of points in parallel
 * @param N
 * @param k
 * @param n
 * @param d_input
 * @param d_blockResults
 */
__global__ void reducePoints(
    int N,
    int k,
    int n,
    double* d_input,
    double* d_blockResults
    );

//simplified in place just zeroing wrong clusters and one-ing right ones
__global__ void preparePointsForCountReduction(
    int N,
    int k,
    int n,
    int clusterId,
    const int* d_membership,
    double* d_pointsCopy
    );

__global__ void updateClusterCentroid(
    int k,
    int n,
    double* d_cluster,
    const double* clusterSums,
    const double* clusterCount
    );

#endif //SUMCLUSTERSIMPLKERNELS_CUH

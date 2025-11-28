//
// Created by patryk on 11/15/25.
//

#ifndef SUMCLUSTERSIMPL_HPP
#define SUMCLUSTERSIMPL_HPP
#include "baseAlg.hpp"

struct AlgData;

class SumClustersImpl final : public BaseAlg {
public:
    SumClustersImpl(const AlgData &data, double *result_clusters, int *result_membership, int maxIterations,
                    int threshold): BaseAlg(data, result_clusters, result_membership, maxIterations, threshold) {}
    ~SumClustersImpl() override = default;
    void run() override;
private:
    /**
     * we store previous membership layout, compare it in parllel to the current and reduce to get the change amount
     * @param d_oldMembership
     * @param d_membership
     * @return
     */
    int getMembershipChanges(int* d_oldMembership, const int* d_membership) const;

    /**
     * computes cluster sums and count, then just updates clusters' centroids
     * @param d_points
     * @param d_clusters
     * @param d_membership
     */
    void updateClusters(const double* d_points, double* d_clusters, const int* d_membership) const;
    /**
     * O(k) which is not efficient, copies the points, zeros all that are not from the current cluster and reduces them
     * @param d_points
     * @param d_membership
     * @param d_clusterSums
     */
    void reduceClusterSums(const double* d_points, const int* d_membership, double* d_clusterSums) const;
    /**
     * O(k), not efficient, copies the points, 1-in the cluster, 0-not in the cluster, then reduces to get the count
     * @param d_points
     * @param d_membership
     * @param d_clusterCount
     */
    void reduceClusterCount(const double* d_points, const int* d_membership, double* d_clusterCount) const;

    void printCurrentState(const double *d_points, const int *d_membership, const double *d_clusters) const;
    void printClusterMetadata(const double *d_clusterSums, const double *d_clusterCount) const;
};

#endif //SUMCLUSTERSIMPL_HPP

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
    int getMembershipChanges(int* d_oldMembership, const int* d_membership) const;

    void updateClusters(const double* d_points, double* d_clusters, const int* d_membership) const;
    void reduceClusterSums(const double* d_points, const int* d_membership, double* d_clusterSums) const;
    void reduceClusterCount(const double* d_points, const int* d_membership, double* d_clusterCount) const;

    void printCurrentState(const double *d_points, const int *d_membership, const double *d_clusters) const;
    void printClusterMetadata(const double *d_clusterSums, const double *d_clusterCount) const;
};

#endif //SUMCLUSTERSIMPL_HPP

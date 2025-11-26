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
    void run() const override;
private:
    void convertPointsToSoA(const double* d_points, double* d_pointsSoA) const;

    int getMembershipChanges(int* d_oldMembership, const int* d_membership) const;
    int reduceMembershipChanges() const;
    //int recursiveReduceMembershipChanges(int currentLength, int* d_input) const;

    void updateClusters(const double* d_points, double* d_clusters, const int* d_membership) const;
    void reduceClusterSums(const double* d_points, const int* d_membership, double* d_clusterSums) const;
    void reduceClusterCount(const double* d_points, const int* d_membership, double* d_clusterCount) const;
    //void recursiveReduceClusterSum(int clusterId, int currentLength, double* result, double* d_input) const;
    //void recursiveReduceClusterCount(int clusterId, int currentLength, double* clusterCount, double* d_input) const;

    void printCurrentState(const double *d_points, const int *d_membership, const double *d_clusters) const;
    void printClusterMetadata(const double *d_clusterSums, const double *d_clusterCount) const;
};

#endif //SUMCLUSTERSIMPL_HPP

//
// Created by patryk on 11/16/25.
//

#ifndef CPUIMPL_HPP
#define CPUIMPL_HPP
#include "baseAlg.hpp"

class CpuImpl final : public BaseAlg {
    public:
    CpuImpl(const AlgData &data, double *result_clusters, int *result_membership, int maxIterations,
            int threshold): BaseAlg(data, result_clusters, result_membership, maxIterations, threshold) {
    }
    ~CpuImpl() override = default;
    void run() const override;
private:
    void assignInitialMemberships(const double *c_points, int *c_membership, const double *c_clusters) const;
    void precomputeClusterAverages(const double *c_points, const int *c_membership,
                                   double *c_clusterSums, int *c_clusterCount) const;
    void updatePoints(int *c_membershipChanges, const double *c_points, const double *c_clusters, int *c_membership,
                      double *c_clusterSums, int *c_clusterCount) const;
    void updateClusters(const double *c_points, double *c_clusters,
                        double *c_clusterSums, const int *c_clusterCount) const;
    void print() const;
    void printClusterMetadata(const double* c_clusterSums, const int* c_clusterCount) const;
};

#endif //CPUIMPL_HPP

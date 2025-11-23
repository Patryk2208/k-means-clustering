//
// Created by patryk on 11/15/25.
//

#ifndef LIVEAVERAGEIMPL_HPP
#define LIVEAVERAGEIMPL_HPP
#include "baseAlg.hpp"

struct AlgData;

class LiveAverageImpl final : public BaseAlg {
public:
    LiveAverageImpl(const AlgData &data, double *result_clusters, int *result_membership, int maxIterations,
                    int threshold): BaseAlg(data, result_clusters, result_membership, maxIterations, threshold) {}

    ~LiveAverageImpl() override = default;

    void run() const override;
private:
    void assignInitialMemberships(const double* d_points, int* d_membership, const double* d_clusters) const;
    void computeClusterSumsAndCount(const double *d_points, const int *d_membership, const double* d_clusters,//temp
        double *d_clusterSums, int *d_clusterCount) const;
    int pointUpdate(int* d_membershipChanges, const double *d_points, int *d_membership, const double *d_clusters, double *d_clusterSums,
                     int *d_clusterCount) const;
    void clusterUpdate(const double *d_points, double *d_clusters, double *d_clusterSums,
                       const int *d_clusterCount) const;
    void printCurrentState(const double* d_points, const int* d_membership, const double* d_clusters) const;
    void printClusterMetadata(const double *d_clusterSums, const int *d_clusterCount) const;
};

#endif //LIVEAVERAGEIMPL_HPP

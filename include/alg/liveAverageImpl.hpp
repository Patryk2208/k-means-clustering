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

    void run() override;
private:
    /**
     * straightforward, had to be decoupled from update points because it does not calculate live average yet
     * @param d_points
     * @param d_membership
     * @param d_clusters
     */
    void assignInitialMemberships(const double* d_points, int* d_membership, const double* d_clusters) const;
    /**
     * summing the points with respect to the clusters, done with thrust, scan by key then reduce by key for each
     * dimension, which is probably not ideal, because we could parallelize that but it's called only once
     * @param d_points
     * @param d_membership
     * @param d_clusters
     * @param d_clusterSums
     * @param d_clusterCount
     */
    void computeClusterSumsAndCount(const double *d_points, const int *d_membership, const double* d_clusters,//temp
        double *d_clusterSums, int *d_clusterCount) const;
    /**
     * updates membership of points and when a membership changes it keeps track of the sum and count of points in a
     * cluster, this unfortunately requires atomics, but is an extreme optimization, especially for big k and not many
     * membership changes in late iterations
     * @param d_membershipChanges
     * @param d_points
     * @param d_membership
     * @param d_clusters
     * @param d_clusterSums
     * @param d_clusterCount
     * @return
     */
    int pointUpdate(int* d_membershipChanges, const double *d_points, int *d_membership, const double *d_clusters, double *d_clusterSums,
                     int *d_clusterCount) const;
    /**
     * since we have the sums and count, it just updates each clusters' centroids
     * @param d_points
     * @param d_clusters
     * @param d_clusterSums
     * @param d_clusterCount
     */
    void clusterUpdate(const double *d_points, double *d_clusters, double *d_clusterSums,
                       const int *d_clusterCount) const;
    void printCurrentState(const double* d_points, const int* d_membership, const double* d_clusters) const;
    void printClusterMetadata(const double *d_clusterSums, const int *d_clusterCount) const;
};

#endif //LIVEAVERAGEIMPL_HPP

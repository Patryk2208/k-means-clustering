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
    void computeClusterSumsAndCount(const double *d_points, const int *d_membership,
        double *d_clusterSums, int *d_clusterCounts) const;
};

#endif //LIVEAVERAGEIMPL_HPP

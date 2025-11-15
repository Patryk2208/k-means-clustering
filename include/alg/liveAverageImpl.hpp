//
// Created by patryk on 11/15/25.
//

#ifndef LIVEAVERAGEIMPL_HPP
#define LIVEAVERAGEIMPL_HPP
#include "baseAlg.hpp"

struct AlgData;

class LiveAverageImpl final : public BaseAlg {
public:
    LiveAverageImpl(const AlgData& data, int maxIterations, int threshold): BaseAlg(data, maxIterations, threshold) {}
    ~LiveAverageImpl() override;

    void run() override;
    void computeClusterSumsAndCount(const double *d_points, const int *d_membership,
        double *d_cluster_sums, int *d_cluster_counts);
};

#endif //LIVEAVERAGEIMPL_HPP

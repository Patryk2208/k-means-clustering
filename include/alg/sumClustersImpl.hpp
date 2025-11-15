//
// Created by patryk on 11/15/25.
//

#ifndef SUMCLUSTERSIMPL_HPP
#define SUMCLUSTERSIMPL_HPP
#include "baseAlg.hpp"

struct AlgData;

class SumClustersImpl final : public BaseAlg {
public:
    SumClustersImpl(const AlgData& data, int maxIterations, int threshold): BaseAlg(data, maxIterations, threshold) {};
    ~SumClustersImpl() override;

    void preprocessData();

    void run() override;
};

#endif //SUMCLUSTERSIMPL_HPP

//
// Created by patryk on 11/15/25.
//

#ifndef SUMCLUSTERSIMPL_H
#define SUMCLUSTERSIMPL_H
#include "baseAlg.hpp"

class SumClustersImpl final : public BaseAlg {
public:
    SumClustersImpl();
    ~SumClustersImpl() override;

    void preprocessData() override;

    void run() override;
};

#endif //SUMCLUSTERSIMPL_H

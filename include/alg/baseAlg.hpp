//
// Created by patryk on 11/15/25.
//

#ifndef BASEALG_HPP
#define BASEALG_HPP
#include "types.h"

class BaseAlg {
protected:
    int maxIterations;
    int membershipChangesThreshold;
    int N; //points count
    int n; //dim
    int k; //cluster count
    nPoint* points; //points
public:
    BaseAlg(const AlgData &data, int maxIterations, int threshold) : N(data.N), n(data.n), k(data.k),
        points(data.points), membershipChangesThreshold(threshold), maxIterations(maxIterations) {}
    virtual ~BaseAlg();
    virtual void run() = 0;
};

#endif //BASEALG_HPP

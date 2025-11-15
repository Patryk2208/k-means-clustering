//
// Created by patryk on 11/15/25.
//

#ifndef BASEALG_HPP
#define BASEALG_HPP
#include "types.h"

class BaseAlg {
protected:
    int maxIterations_;
    int membershipChangesThreshold_;
    int N_; //points_ count
    int n_; //dim
    int k_; //cluster count
    nPoint* points_; //points_
public:
    BaseAlg(const AlgData &data, int maxIterations, int threshold) : N_(data.N), n_(data.n), k_(data.k),
        points_(data.points), membershipChangesThreshold_(threshold), maxIterations_(maxIterations) {}
    virtual ~BaseAlg();
    virtual void run() = 0;
};

#endif //BASEALG_HPP

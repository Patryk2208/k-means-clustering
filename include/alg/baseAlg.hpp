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
    double* c_points_;
    double* c_clusters_;
    int* c_membership_;
public:
    BaseAlg(const AlgData &data, double *result_clusters, int *result_membership, int maxIterations,
            int threshold) : N_(data.N_), n_(data.n_), k_(data.k_), membershipChangesThreshold_(threshold),
                             maxIterations_(maxIterations), c_points_(data.points_), c_clusters_(result_clusters),
                             c_membership_(result_membership) {}
    virtual ~BaseAlg() = 0;
    virtual void run() const = 0;
};

#endif //BASEALG_HPP

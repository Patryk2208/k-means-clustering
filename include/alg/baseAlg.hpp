//
// Created by patryk on 11/15/25.
//

#ifndef BASEALG_HPP
#define BASEALG_HPP
#include <macros.cuh>
#include "alg/timer.hpp"
#include <rendering/openGLRenderer.hpp>

#include "types.hpp"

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

    BaseRenderer* renderer_ = nullptr;
    Timer timer_ = Timer();
    Timer fullTime_ = Timer();
public:
    BaseAlg(const AlgData &data, double *result_clusters, int *result_membership, int maxIterations,
    int threshold) : membershipChangesThreshold_(threshold), maxIterations_(maxIterations), N_(data.N_), n_(data.n_),
                     k_(data.k_), c_points_(data.points_), c_clusters_(result_clusters),
                     c_membership_(result_membership) {}
    virtual ~BaseAlg() = default;
    virtual void run() = 0;
    //rendering interface
    void setRenderer(BaseRenderer* renderer);
    void deleteRenderer();
    void startRenderer() const;
    void requestNextRender(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const;
    void cedeControlToVisualization(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const;
    CudaResource<double> requestPointsAllocation(size_t data_size) const;
    CudaResource<double> requestClusterAllocation(size_t data_size) const;
    CudaResource<int> requestMembershipAllocation(size_t data_size) const;
};

#endif //BASEALG_HPP

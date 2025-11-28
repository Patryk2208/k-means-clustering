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
    /**
     * main strategy based function for running a version of the algorithm
     */
    virtual void run() = 0;
    //rendering interface
    void setRenderer(BaseRenderer* renderer);
    void deleteRenderer();
    /**
     * confirms the points/clusters/memberships common cuda-opengl resources have been initialized
     */
    void startRenderer() const;
    /**
     * unmaps all interop memory, then request next frame from the renderer to provide an animation of the process of
     * finding centroids
     * @param d_points
     * @param d_clusters
     * @param d_membership
     */
    void requestNextRender(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const;
    /**
     * after the algorithm has ended the calculations it unmaps all memory and starts a normal interative openGL
     * visualization
     * @param d_points
     * @param d_clusters
     * @param d_membership
     */
    void cedeControlToVisualization(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const;
    /**
     * requests the renderer(if exists) to provide cudaResource for mapping (points/clusters/memberships)
     */
    CudaResource<double> requestPointsAllocation(size_t data_size) const;
    CudaResource<double> requestClusterAllocation(size_t data_size) const;
    CudaResource<int> requestMembershipAllocation(size_t data_size) const;
};

#endif //BASEALG_HPP

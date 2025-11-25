//
// Created by patryk on 11/24/25.
//

#include "alg/baseAlg.hpp"

CudaResource<double> BaseAlg::requestPointsAllocation(size_t data_size) const {
    if (renderer_) {
        return renderer_->registerCudaResourcePoints(data_size);
    }
    return CudaResource<double>(data_size);
}

CudaResource<double> BaseAlg::requestClusterAllocation(size_t data_size) const {
    if (renderer_) {
        return renderer_->registerCudaResourceClusters(data_size);
    }
    return CudaResource<double>(data_size);
}

CudaResource<int> BaseAlg::requestMembershipAllocation(size_t data_size) const {
    if (renderer_) {
        return renderer_->registerCudaResourceMembership(data_size);
    }
    return CudaResource<int>(data_size);
}

void BaseAlg::requestNextRender(CudaResource<double> d_points, CudaResource<double> d_cluster, CudaResource<int> d_membership) const {
    d_points.unmapResource();
    d_cluster.unmapResource();
    d_membership.unmapResource();
    renderer_->changeFrame();
}




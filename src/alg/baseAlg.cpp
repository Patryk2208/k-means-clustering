//
// Created by patryk on 11/24/25.
//

#include "alg/baseAlg.hpp"

void BaseAlg::setRenderer(BaseRenderer *renderer) {
    renderer_ = renderer;
}

void BaseAlg::deleteRenderer() {
    delete renderer_;
}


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

void BaseAlg::startRenderer() const {
    if (renderer_) {
        renderer_->startRenderer();
    }
}

void BaseAlg::requestNextRender(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const {
    if (renderer_) {
        d_points.unmapResource();
        d_clusters.unmapResource();
        d_membership.unmapResource();
        renderer_->changeFrame();
    }
}


void BaseAlg::cedeControlToVisualization(CudaResource<double>& d_points, CudaResource<double>& d_clusters, CudaResource<int>& d_membership) const {
    if (renderer_) {
        d_points.unmapResource();
        d_clusters.unmapResource();
        d_membership.unmapResource();
        renderer_->startDecoupled();
    }
}



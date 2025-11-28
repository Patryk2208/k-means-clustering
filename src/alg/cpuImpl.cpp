//
// Created by patryk on 11/16/25.
//

#include "alg/cpuImpl.hpp"

#include <iostream>
#include <limits>
#include <random>
#include <app/logger.hpp>

void CpuImpl::run() {
    Logger::info("Running CPU algorithm");
    //host variables init
    //c_points, c_clusters and c_membership already initialized
    //c_points is N * n in AoS mode

    fullTime_.start();
    auto c_membershipChanges = 0;

    for (int i = 0; i < N_; ++i) {
        c_membership_[i] = -1;
    }

    for (int i = 0; i < k_; ++i) {
        for (int j = 0; j < n_; ++j) {
            c_clusters_[i * n_ + j] = c_points_[i * n_ + j];
        }
    }

    auto c_clusterSums = new double[n_ * k_];
    for (int i = 0; i < k_; i++) {
        for (int j = 0; j < n_; j++) {
            c_clusterSums[i * n_ + j] = 0;
        }
    }

    auto c_clusterCount = new int[k_];
    for (int i = 0; i < k_; i++) {
        c_clusterCount[i] = 0;
    }

    auto render_points = requestPointsAllocation(N_ * n_);
    auto render_clusters = requestClusterAllocation(k_ * n_);
    auto render_membership = requestMembershipAllocation(N_);
    startRenderer();

    //main kernel computations
    int counter = 0;
    assignInitialMemberships(c_points_, c_membership_, c_clusters_);
    precomputeClusterAverages(c_points_, c_membership_, c_clusterSums, c_clusterCount);
    updateClusters(c_points_, c_clusters_, c_clusterSums, c_clusterCount);

    {
        //we have to copy the current progress
        CUDA_CHECK(cudaMemcpy(render_points.get(), c_points_, N_ * n_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(render_clusters.get(), c_clusters_, k_ * n_ * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(render_membership.get(), c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));
        requestNextRender(render_points, render_clusters, render_membership);
    }

    printf("precomputing\n");
    while (true) {
        c_membershipChanges = 0;
        updatePoints(&c_membershipChanges, c_points_, c_clusters_, c_membership_, c_clusterSums, c_clusterCount);
        if (counter >= maxIterations_ || c_membershipChanges <= membershipChangesThreshold_)
            break;
        updateClusters(c_points_, c_clusters_, c_clusterSums, c_clusterCount);
        ++counter;
        printf("iteration %d, changes: %d\n", counter, c_membershipChanges);
        {
            CUDA_CHECK(cudaMemcpy(render_points.get(), c_points_, N_ * n_ * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(render_clusters.get(), c_clusters_, k_ * n_ * sizeof(double), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(render_membership.get(), c_membership_, N_ * sizeof(int), cudaMemcpyHostToDevice));
            requestNextRender(render_points, render_clusters, render_membership);
        }
    }

    delete[] c_clusterSums;
    delete[] c_clusterCount;
    fullTime_.stop();
    Logger::info("entire algorithm part elapsed: " + std::to_string(fullTime_.elapsedTime()) + "milliseconds");
    cedeControlToVisualization(render_points, render_clusters, render_membership);
}


void CpuImpl::assignInitialMemberships(const double *c_points, int *c_membership, const double *c_clusters) const {
    for (int pointId = 0; pointId < N_; pointId++) {
        auto min_dist = std::numeric_limits<double>::max();
        int closest_cluster = -1;
        for (int clusterId = 0; clusterId < k_; clusterId++) {
            double dist = 0.0;
            for (int i = 0; i < n_; ++i) {
                auto diff = c_points[pointId * n_ + i] - c_clusters[clusterId * n_ + i];
                dist += diff * diff;
            }

            //finding closest cluster
            if (dist < min_dist) {
                min_dist = dist;
                closest_cluster = clusterId;
            }
        }
        c_membership[pointId] = closest_cluster;
    }
}

void CpuImpl::precomputeClusterAverages(const double *c_points, const int* c_membership,
    double *c_clusterSums, int *c_clusterCount) const {
    for (auto i = 0; i < N_; i++) {
        c_clusterCount[c_membership[i]]++;
        for (int j = 0; j < n_; j++) {
            c_clusterSums[c_membership[i] * n_ + j] += c_points[i * n_ + j];
        }
    }
}

void CpuImpl::updatePoints(int *c_membershipChanges, const double *c_points, const double *c_clusters,
                           int *c_membership, double *c_clusterSums, int *c_clusterCount) const {
    for (int pointId = 0; pointId < N_; pointId++) {
        auto min_dist = std::numeric_limits<double>::max();
        int closest_cluster = -1;
        for (int clusterId = 0; clusterId < k_; clusterId++) {
            double dist = 0.0;
            for (int i = 0; i < n_; ++i) {
                auto diff = c_points[pointId * n_ + i] - c_clusters[clusterId * n_ + i];
                dist += diff * diff;
            }

            //finding new closest cluster
            if (dist < min_dist) {
                min_dist = dist;
                closest_cluster = clusterId;
            }
        }

        //if point did not change clusters we finish, otherwise we do this
        if (closest_cluster != c_membership[pointId]) {

            //we increment changes of clusters for the stop condition
            (*c_membershipChanges)++;

            //since it changed clusters we add to the new cluster's sum and subtract from the old cluster's sum
            //this way we do not need to calculate the new centroid averages later
            c_clusterCount[closest_cluster]++;
            c_clusterCount[c_membership[pointId]]--;
            for (auto i = 0; i < n_; ++i) {
                const auto val = c_points[pointId * n_ + i];
                c_clusterSums[c_membership[pointId] * n_ + i] -= val;
                c_clusterSums[closest_cluster * n_ + i] += val;
            }

            c_membership[pointId] = closest_cluster;
        }

    }
}

void CpuImpl::updateClusters(const double *c_points, double *c_clusters,
                             double *c_clusterSums, const int *c_clusterCount) const {
    for (auto clusterId = 0; clusterId < k_; clusterId++) {
        const auto clusterCount = c_clusterCount[clusterId];
        if (clusterCount == 0) {
            auto gen = std::default_random_engine(std::random_device{}());
            auto randomPointIndex = std::uniform_int_distribution(0, N_)(gen);
            for (auto i = 0; i < n_; ++i) {
                const auto newPos = c_points[randomPointIndex * n_ + i];
                c_clusters[clusterId * n_ + i] = newPos;
                c_clusterSums[clusterId * n_ + i] = 0.0;
            }
        }
        for (auto i = 0; i < n_; ++i) {
            const auto newPos = c_clusterSums[clusterId * n_ + i] / clusterCount;
            c_clusters[clusterId * n_ + i] = newPos;
        }
    }
}

void CpuImpl::print() const {
    std::cout << "points and membership" << std::endl;
    for (int i = 0; i < N_; i++) {
        std::cout << c_membership_[i] << " : ";
        for (int j = 0; j < n_; j++) {
            std::cout << c_points_[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }

    std::cout << "clusters" << std::endl;
    for (int i = 0; i < k_; i++) {
        for (int j = 0; j < n_; j++) {
            std::cout << c_clusters_[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

void CpuImpl::printClusterMetadata(const double *c_clusterSums, const int *c_clusterCount) const {
    std::cout << "cluster count and sums" << std::endl;
    for (int i = 0; i < k_; i++) {
        std::cout << c_clusterCount[i] << " : ";
        for (int j = 0; j < n_; j++) {
            std::cout << c_clusterSums[i * n_ + j] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}


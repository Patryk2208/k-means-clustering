//
// Created by patryk on 11/16/25.
//

#include "alg/cpuImpl.hpp"

#include <limits>

void CpuImpl::run() const {
    //host variables init
    //c_points, c_clusters and c_membership already initialized

    auto c_membershipChanges = 0;

    auto c_clusterSums = new double[n_ * k_];
    for (int i = 0; i < k_; i++) {
        for (int j = 0; j < n_; j++) {
            c_clusterSums[i * k_ + j] = 0;
        }
    }

    auto c_clusterCount = new int[k_];
    for (int i = 0; i < k_; i++) {
        c_clusterCount[i] = 0;
    }

    //main kernel computations
    int counter = 0;
    updatePoints(&c_membershipChanges, c_points_, c_clusters_, c_membership_, c_clusterSums, c_clusterCount);
    precomputeClusterAverages(c_points_, c_membership_, c_clusterSums, c_clusterCount);
    while (true) {
        updatePoints(&c_membershipChanges, c_points_, c_clusters_, c_membership_, c_clusterSums, c_clusterCount);
        if (counter >= maxIterations_ || c_membershipChanges <= membershipChangesThreshold_)
            break;
        updateClusters(&c_membershipChanges, c_clusters_, c_membership_, c_clusterSums, c_clusterCount);
        ++counter;
    }

CLEANUP:
    delete[] c_clusterSums;
    delete[] c_clusterCount;
}


void CpuImpl::precomputeClusterAverages(const double *c_points, const int *c_membership,
                                        double *c_clusterSums, int *c_clusterCount) const {
    for (auto i = 0; i < N_; i++) {
        for (int j = 0; j < n_; j++) {
            c_clusterSums[c_membership[i] * k_ + j] += c_points[i * N_ + j];
            c_clusterCount[c_membership[i] * k_ + j]++;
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
                auto diff = c_points[pointId * N_ + i] - c_clusters[clusterId * k_ + i];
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
                const auto val = c_points[pointId * N_ + i];
                c_clusterSums[c_membership[pointId] * N_ + i] -= val;
                c_clusterSums[closest_cluster * N_ + i] += val;
            }

            c_membership[pointId] = closest_cluster;
        }

    }
}

void CpuImpl::updateClusters(const int *c_membershipChanges, double *c_clusters, const int *c_membership,
                             const double *c_clusterSums, const int *c_clusterCount) const {
    for (auto clusterId = 0; clusterId < k_; clusterId++) {
        const auto clusterCount = c_clusterCount[clusterId];
        for (auto i = 0; i < n_; ++i) {
            const auto newPos = c_clusterSums[clusterId * k_ + i] / clusterCount;
            c_clusters[clusterId * k_ + i] = newPos;
        }
    }
}


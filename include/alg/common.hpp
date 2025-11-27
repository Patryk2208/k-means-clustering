//
// Created by patryk on 11/17/25.
//

#ifndef COMMON_HPP
#define COMMON_HPP

#include <thrust/for_each.h>
#include <thrust/execution_policy.h>

struct aos_to_soa_converter {
    int N;
    int n;
    const double* points_aos;
    double* points_soa;

    __host__ __device__
    aos_to_soa_converter(int N, int n, const double *points_aos, double *points_soa): N(N), n(n),
        points_aos(points_aos), points_soa(points_soa) {}

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_soa[dim * N + pointId] = points_aos[pointId * n + dim];
        }
    }
};

struct soa_to_aos_converter {
    int N;
    int n;
    const double* points_soa;
    double* points_aos;

    __host__ __device__
    soa_to_aos_converter(int N, int n, const double *points_soa, double *points_aos): N(N), n(n),
        points_soa(points_soa), points_aos(points_aos) {}

    __host__ __device__ void operator()(int pointId) const {
        for (int dim = 0; dim < n; ++dim) {
            points_aos[pointId * n + dim] = points_soa[dim * N + pointId];
        }
    }
};

inline void convertPointsToSoA(int N, int n, const double *d_points, double *d_pointsSoA) {
    thrust::for_each(
        thrust::device,
        thrust::make_counting_iterator(0),
        thrust::make_counting_iterator(N),
        aos_to_soa_converter(N, n, d_points, d_pointsSoA)
    );
}

#endif //COMMON_HPP

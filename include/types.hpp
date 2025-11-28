//
// Created by patryk on 11/15/25.

#ifndef TYPES_HPP
#define TYPES_HPP

#define MIN_POINTS 2
#define MAX_POINTS 5e7
#define MIN_DIMENSIONS 1
#define MAX_DIMENSIONS 20
#define MIN_CLUSTERS 2
#define MAX_CLUSTERS 20

/**
 * defines the layout of the input file read by the cpu
 */
struct AlgData {
    int N_; // points count
    int n_; //dimensions of a point
    int k_; //cluster count
    double* points_; //points read from file in AoS

    AlgData() : N_(0), n_(0), k_(0), points_(nullptr) {}
    AlgData(const AlgData&) = delete;
    AlgData& operator=(const AlgData&) = delete;
    AlgData(AlgData&& other) noexcept
        : N_(other.N_), n_(other.n_), k_(other.k_), points_(other.points_) {
        other.points_ = nullptr;
        other.N_ = other.n_ = other.k_ = 0;
    }

    ~AlgData() {
        clear();
    }

    bool allocatePoints() {
        if (N_ <= 0 || n_ <= 0) return false;
        clear();
        points_ = new double[N_ * n_];
        return true;
    }

    void clear() {
        delete[] points_;
        points_ = nullptr;
    }
};

#endif //TYPES_HPP
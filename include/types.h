//
// Created by patryk on 11/15/25.
//

#ifndef TYPES_H
#define TYPES_H

#endif //TYPES_H

typedef struct AlgData {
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
} AlgData;
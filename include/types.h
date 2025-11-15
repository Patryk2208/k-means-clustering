//
// Created by patryk on 11/15/25.
//

#ifndef TYPES_H
#define TYPES_H

#endif //TYPES_H

typedef struct nPoint {
    int n; //dim
    double* p;

    nPoint() : n(0), p(nullptr) {}
    nPoint(const nPoint&) = delete;
    nPoint& operator=(const nPoint&) = delete;
    nPoint(nPoint&& other) noexcept : n(other.n), p(other.p) {
        other.p = nullptr;
        other.n = 0;
    }

    ~nPoint() {
        delete[] p;
    }
} nPoint;

typedef struct AlgData {
    int N; // points count
    int n; //dimensions of a point
    int k; //cluster count
    nPoint* points;

    AlgData() : N(0), n(0), k(0), points(nullptr) {}
    AlgData(const AlgData&) = delete;
    AlgData& operator=(const AlgData&) = delete;
    AlgData(AlgData&& other) noexcept
        : N(other.N), n(other.n), k(other.k), points(other.points) {
        other.points = nullptr;
        other.N = other.n = other.k = 0;
    }

    ~AlgData() {
        clear();
    }

    bool allocatePoints() {
        if (N <= 0 || n <= 0) return false;
        clear();
        points = new nPoint[N];

        for (int i = 0; i < N; ++i) {
            points[i].n = n;
            points[i].p = new double[n];
            if (!points[i].p) {
                for (int j = 0; j < i; ++j) {
                    delete[] points[j].p;
                }
                delete[] points;
                points = nullptr;
                return false;
            }
        }
        return true;
    }

    void clear() {
        delete[] points;
        points = nullptr;
    }
} AlgData;
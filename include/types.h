//
// Created by patryk on 11/15/25.
//

#ifndef TYPES_H
#define TYPES_H

#endif //TYPES_H

typedef struct nPoint {
    int n; //dim
    double* p;
} nPoint;

typedef struct AlgData {
    int N; // points count
    int n; //dimensions of a point
    int k; //cluster count
    nPoint* points;
} AlgData;
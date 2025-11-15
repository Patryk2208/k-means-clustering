//
// Created by patryk on 11/15/25.
//

#ifndef BASEALG_H
#define BASEALG_H

class BaseAlg {
private:

public:
    BaseAlg();
    virtual ~BaseAlg();
    virtual void preprocessData() = 0;
    virtual void run() = 0;
};

#endif //BASEALG_H

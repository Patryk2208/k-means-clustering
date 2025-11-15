//
// Created by patryk on 11/15/25.
//

#ifndef LIVEAVERAGEIMPL_H
#define LIVEAVERAGEIMPL_H
#include "baseAlg.hpp"

class LiveAverageImpl final : public BaseAlg {
public:
    LiveAverageImpl();
    ~LiveAverageImpl() override;

    void preprocessData() override;

    void run() override;
};

#endif //LIVEAVERAGEIMPL_H

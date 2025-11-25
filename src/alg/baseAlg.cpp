//
// Created by patryk on 11/24/25.
//

#include "alg/baseAlg.hpp"

void BaseAlg::requestNextRender() const {
    renderer_->unmapAllResources();
    renderer_-> render();
}

template<typename T>
CudaResource<T> BaseAlg::requestDataAllocation(size_t data_size) const {
    //todo
}




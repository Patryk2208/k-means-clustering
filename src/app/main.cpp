//
// Created by patryk on 11/15/25.
//


#include "alg/baseAlg.hpp"
#include "alg/cpuImpl.hpp"
#include "alg/liveAverageImpl.hpp"
#include "alg/sumClustersImpl.hpp"
#include "app/dataParser.hpp"
#include "app/logger.hpp"
#include "app/programConfig.hpp"
#include "rendering/openGLRenderer.hpp"

int main(int argc, char** argv) {
    try {
        Logger::warn("Application started");
        auto dataParser = DataParser();
        BaseAlg* alg = nullptr;
        auto& config = dataParser.parse(argc, argv);
        auto result_clusters = new double[config.data_.k_ * config.data_.n_];
        auto result_membership = new int[config.data_.N_];
        if (config.computationMethod_ == "cpu") {
            alg = new CpuImpl(config.data_, result_clusters, result_membership, config.maxIterations_,
                              config.threshold_);
        }
        else if (config.computationMethod_ == "gpu1") {
            alg = new LiveAverageImpl(config.data_, result_clusters, result_membership, config.maxIterations_,
                                      config.threshold_);
        }
        else if (config.computationMethod_ == "gpu2") {
            alg = new SumClustersImpl(config.data_, result_clusters, result_membership, config.maxIterations_,
                                      config.threshold_);
        }
        else
            return EXIT_FAILURE;
        alg->run();
        dataParser.writeResults(result_membership, result_clusters);
        delete alg;
        delete[] result_clusters;
        delete[] result_membership;
        return EXIT_SUCCESS;
    }
    catch (const std::exception& e) {
        Logger::error(e.what());
        return EXIT_FAILURE;
    }
}

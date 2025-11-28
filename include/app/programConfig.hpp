//
// Created by patryk on 11/15/25.

#ifndef APPCONFIG_HPP
#define APPCONFIG_HPP
#include <string>
#include "types.hpp"

/**
 * Helper struct containing the parameters of the cli
 */
struct ProgramConfig {
    std::string inputFile_;
    std::string outputFile_;
    std::string logFile_;
    AlgData data_;
    int maxIterations_ = 0;
    int threshold_ = 0;
    std::string fileFormat_;
    std::string computationMethod_;
    bool verbose_ = false;
    bool display_ = false;

    ProgramConfig() = default;
};

#endif //APPCONFIG_HPP

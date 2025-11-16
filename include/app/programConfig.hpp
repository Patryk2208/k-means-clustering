//
// Created by patryk on 11/15/25.
//

#ifndef APPCONFIG_HPP
#define APPCONFIG_HPP
#include <string>
#include "types.h"

typedef struct ProgramConfig {
    std::string inputFile_;
    std::string outputFile_;
    AlgData data_ = AlgData();
    int maxIterations_ = 0;
    int threshold_ = 0;
    std::string fileFormat_;
    std::string computationMethod_;
    bool verbose_ = false;
    bool display_ = false;

    ProgramConfig() = default;
} ProgramConfig;

#endif //APPCONFIG_HPP

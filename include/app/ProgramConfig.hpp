//
// Created by patryk on 11/15/25.
//

#ifndef APPCONFIG_HPP
#define APPCONFIG_HPP
#include <string>
#include "types.h"

typedef struct ProgramConfig {
    std::string inputFile;
    std::string outputFile;
    AlgData data = AlgData();
    int maxIterations = 0;
    int threshold = 0;
    bool binaryFileFormat = false;
    bool verbose = false;
    bool display = false;

    ProgramConfig() = default;
} ProgramConfig;

#endif //APPCONFIG_HPP

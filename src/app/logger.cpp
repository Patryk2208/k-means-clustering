//
// Created by patryk on 11/17/25.
//

#include "app/logger.hpp"


int Logger::verbosity = 0;

void Logger::debug(const std::string& msg) {
    if (verbosity >= 1) std::cout << "[DEBUG] " << msg << "\n";
}

void Logger::info(const std::string& msg) {
    std::cout << "[INFO] " << msg << "\n";
}

void Logger::warn(const std::string& msg) {
    std::cerr << "[WARN] " << msg << "\n";
}

void Logger::error(const std::string& msg) {
    std::cerr << "[ERROR] " << msg << "\n";
}

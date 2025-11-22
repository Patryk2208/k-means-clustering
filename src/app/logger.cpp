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
    std::cout << "[WARN] " << msg << "\n";
}

void Logger::error(const std::string& msg) {
    std::cout << "[ERROR] " << msg << "\n";
}

void Logger::debug(const char* msg) {
    if (verbosity >= 1) printf("[DEBUG] %s\n", msg);
}

void Logger::info(const char* msg) {
    printf("[INFO] %s\n", msg);
}

void Logger::warn(const char* msg) {
    printf("[WARN] %s\n", msg);
}

void Logger::error(const char* msg) {
    printf("[ERROR] %s\n", msg);
}


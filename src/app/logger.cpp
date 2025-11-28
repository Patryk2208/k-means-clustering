//
// Created by patryk on 11/17/25.
//

#include "app/logger.hpp"


int Logger::verbosity_ = 0;

std::string Logger::logFile_ = "";

void Logger::debug(const std::string& msg) {
    logFile_ += msg + "\n";
    if (verbosity_ >= 1) std::cout << "[DEBUG] " << msg << "\n";
}

void Logger::info(const std::string& msg) {
    logFile_ += msg + "\n";
    std::cout << "[INFO] " << msg << "\n";
}

void Logger::warn(const std::string& msg) {
    logFile_ += msg + "\n";
    std::cout << "[WARN] " << msg << "\n";
}

void Logger::error(const std::string& msg) {
    logFile_ += msg + "\n";
    std::cout << "[ERROR] " << msg << "\n";
}

void Logger::debug(const char* msg) {
    logFile_ += msg;
    logFile_ += "\n";
    if (verbosity_ >= 1) printf("[DEBUG] %s\n", msg);
}

void Logger::info(const char* msg) {
    logFile_ += msg;
    logFile_ += "\n";
    printf("[INFO] %s\n", msg);
}

void Logger::warn(const char* msg) {
    logFile_ += msg;
    logFile_ += "\n";
    printf("[WARN] %s\n", msg);
}

void Logger::error(const char* msg) {
    logFile_ += msg;
    logFile_ += "\n";
    printf("[ERROR] %s\n", msg);
}


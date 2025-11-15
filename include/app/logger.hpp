//
// Created by patryk on 11/15/25.
//

#ifndef LOGGER_HPP
#define LOGGER_HPP
#include <iostream>

class Logger {
public:
    static int verbosity;

    static void debug(const std::string& msg) {
        if (verbosity >= 1) std::cout << "[DEBUG] " << msg << "\n";
    }

    static void info(const std::string& msg) {
        std::cout << "[INFO] " << msg << "\n";
    }

    static void warn(const std::string& msg) {
        std::cerr << "[WARN] " << msg << "\n";
    }

    static void error(const std::string& msg) {
        std::cerr << "[ERROR] " << msg << "\n";
    }
};

#endif //LOGGER_HPP

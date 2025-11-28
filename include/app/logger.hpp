//
// Created by patryk on 11/15/25.

#ifndef LOGGER_HPP
#define LOGGER_HPP
#include <iostream>

/**
 * Simple static Logger for varying verbosity and storing teh logFile string
 */
class Logger {
public:
    static int verbosity_;

    static std::string logFile_;

    static void debug(const std::string& msg);

    static void info(const std::string& msg);

    static void warn(const std::string& msg);

    static void error(const std::string& msg);

    static void debug(const char* msg);

    static void info(const char* msg);

    static void warn(const char* msg);

    static void error(const char* msg);
};

#endif //LOGGER_HPP

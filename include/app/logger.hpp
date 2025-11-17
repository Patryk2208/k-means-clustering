//
// Created by patryk on 11/15/25.
//

#ifndef LOGGER_HPP
#define LOGGER_HPP
#include <iostream>

class Logger {
public:
    static int verbosity;

    static void debug(const std::string& msg);

    static void info(const std::string& msg);

    static void warn(const std::string& msg);

    static void error(const std::string& msg);
};

#endif //LOGGER_HPP

//
// Created by patryk on 11/15/25.
//

#ifndef DATAPARSER_HPP
#define DATAPARSER_HPP
#include "logger.hpp"
#include "ProgramConfig.hpp"
#include "CLI/App.hpp"


class DataParser {
private:
    CLI::App app_;
    ProgramConfig appConfig_;
    Logger logger_;
public:
    DataParser();
    ~DataParser() = default;
    ProgramConfig& parse(int argc, char **argv);
    void getDataFromFile();
    void readBinaryData();
    void readTextData();
};

#endif //DATAPARSER_HPP

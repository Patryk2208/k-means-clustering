//
// Created by patryk on 11/15/25.
//

#ifndef DATAPARSER_HPP
#define DATAPARSER_HPP
#include "logger.hpp"
#include "programConfig.hpp"
#include "CLI/App.hpp"


class DataParser {
private:
    CLI::App app_;
    ProgramConfig appConfig_;
public:
    DataParser();
    ~DataParser() = default;
    ProgramConfig& parse(int argc, char **argv);
    void getDataFromFile();
    void readBinaryData();
    void readTextData();

    void writeResults(const int* membership, const double* clusters);
};

#endif //DATAPARSER_HPP

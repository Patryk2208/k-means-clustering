//
// Created by patryk on 11/15/25.

#ifndef DATAPARSER_HPP
#define DATAPARSER_HPP
#include "programConfig.hpp"
#include "CLI/App.hpp"


/**
 * Simple data parsing interface for the cli using cli11 library
 */
class DataParser {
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
    void writeLog() const;
};

#endif //DATAPARSER_HPP

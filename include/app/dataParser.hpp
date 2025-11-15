//
// Created by patryk on 11/15/25.
//

#ifndef DATAPARSER_H
#define DATAPARSER_H
#include "CLI/TypeTools.hpp"


class DataParser {
    const char* filename;
public:
    DataParser(const char* f): filename(f) {}
    ~DataParser();
    void parse();
};

#endif //DATAPARSER_H

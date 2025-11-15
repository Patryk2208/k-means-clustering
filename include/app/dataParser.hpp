//
// Created by patryk on 11/15/25.
//

#ifndef DATAPARSER_HPP
#define DATAPARSER_HPP
#include "types.h"
#include "CLI/TypeTools.hpp"


class DataParser {
    const char* filename;
public:
    DataParser(const char* f): filename(f) {}
    ~DataParser();
    AlgData parse();
};

#endif //DATAPARSER_HPP

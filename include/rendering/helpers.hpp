//
// Created by patryk on 11/25/25.
//

#ifndef HELPERS_HPP
#define HELPERS_HPP
#include <fstream>
#include <sstream>

inline std::string parseShaderToString(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw new std::runtime_error("Failed to open shader file: %s" + filepath + "\n");
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

#endif //HELPERS_HPP

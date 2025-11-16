//
// Created by patryk on 11/15/25.
//
#include "app/dataParser.hpp"
#include <string>
#include <format>

#include "CLI/ExtraValidators.hpp"

DataParser::DataParser() :
app_("Parallel k-means algorithm on cuda", "KMeans"),
appConfig_() {
    app_.allow_extras(false);
    app_.set_help_all_flag("--help,--help-all", "Show all help");

    app_.add_option("data_format", appConfig_.fileFormat_,
        "text or binary file format for input data")
        ->required()
        ->check(CLI::IsMember({"txt", "bin"}));

    app_.add_option("computation_method", appConfig_.computationMethod_,
        "computation method, choose either cpu, gpu1 or gpu2")
        ->required()
        ->check(CLI::IsMember({"cpu", "gpu1", "gpu2"}));

    app_.add_option("input_file", appConfig_.inputFile_,
        "Input file to process")
        ->required()
        ->check(CLI::ExistingFile);

    app_.add_option("output_file", appConfig_.outputFile_,
        "Output file for results")
        ->required()
        ->check(CLI::ExistingFile);

    app_.add_option("maxIter", appConfig_.maxIterations_,
        "Maximum number of iterations of the k-means algorithm")
        ->check(CLI::Range(0, 500))
        ->default_val(100);

    app_.add_option("threshold", appConfig_.threshold_,
        "Threshold for cluster membership changes in the k-means algorithm")
        ->check(CLI::Range(0, 50))
        ->default_val(0);

    app_.add_flag("-v,--verbose", appConfig_.verbose_, "Verbose output");
    app_.add_flag("-d,--display", appConfig_.display_,
        "Display output, only in 2 or 3 dimensions");

    app_.set_version_flag("-V,--version", "1.0.0");
}


ProgramConfig& DataParser::parse(int argc, char **argv) {
    try {
        app_.parse(argc, argv);
        Logger::verbosity = appConfig_.verbose_ ? 1 : 0;
        getDataFromFile();
    }
    catch (const CLI::ParseError &e) {
        Logger::error(e.what());
        Logger::error(app_.help());
        throw;
    }
    catch (const std::exception &e) {
        Logger::error(e.what());
        Logger::error(app_.help());
        throw;
    }
    return appConfig_;
}

void DataParser::getDataFromFile() {
    appConfig_.data_.clear();

    if (appConfig_.fileFormat_ == "bin") {
        readBinaryData();
    } else {
        readTextData();
    }

    if (appConfig_.data_.N_ <= 0 || appConfig_.data_.n_ <= 0 || appConfig_.data_.k_ <= 0 || !appConfig_.data_.points_) {
        throw std::runtime_error("Invalid data loaded from file");
    }

    Logger::debug(std::format("Successfully loaded {} points with {} dimensions, {} clusters\n", appConfig_.data_.N_,
                              appConfig_.data_.n_, appConfig_.data_.k_));
}

void DataParser::readTextData() {
    FILE* file = fopen(appConfig_.inputFile_.c_str(), "r");
    if (!file) {
        throw std::runtime_error("Cannot open input file: " + appConfig_.inputFile_);
    }

    struct FileGuard {
        FILE* f;
        FileGuard(FILE* file) : f(file) {}
        ~FileGuard() { if (f) if (fclose(f) != 0) throw std::runtime_error("Failed to close file"); }
    } guard(file);

    int N, n, k;
    if (fscanf(file, "%d %d %d", &N, &n, &k) != 3) {
        throw std::runtime_error("Failed to read file header (N, n, k)");
    }

    if (N < 1 || N > 5e7 || n < 1 || n > 20 || k < 1 || k > 20) {
        throw std::runtime_error("Invalid dimensions in file header");
    }

    appConfig_.data_.N_ = N;
    appConfig_.data_.n_ = n;
    appConfig_.data_.k_ = k;

    if (!appConfig_.data_.allocatePoints()) {
        throw std::runtime_error("Failed to allocate memory for points");
    }

    for (int i = 0; i < N; ++i) {
        for (int dim = 0; dim < n; ++dim) {
            if (fscanf(file, "%lf", &appConfig_.data_.points_[i * N + dim]) != 1) {
                throw std::runtime_error(std::format("Failed to read coordinate [{}, {}]", i, dim));
            }
        }
    }

    Logger::debug("Data loading successful");
}

void DataParser::readBinaryData() {
    FILE* file = fopen(appConfig_.inputFile_.c_str(), "rb");
    if (!file) {
        throw std::runtime_error("Cannot open binary input file: " + appConfig_.inputFile_);
    }

    struct FileGuard {
        FILE* f;
        FileGuard(FILE* file) : f(file) {}
        ~FileGuard() { if (f) if (fclose(f) != 0) throw std::runtime_error("Failed to close file"); }
    } guard(file);

    int header[3];
    if (fread(header, sizeof(int), 3, file) != 3) {
        throw std::runtime_error("Failed to read binary file header");
    }

    int N = header[0];
    int n = header[1];
    int k = header[2];

    if (N < 1 || N > 5e7 || n < 1 || n > 20 || k < 1 || k > 20) {
        throw std::runtime_error("Invalid dimensions in binary file header");
    }

    appConfig_.data_.N_ = N;
    appConfig_.data_.n_ = n;
    appConfig_.data_.k_ = k;

    if (!appConfig_.data_.allocatePoints()) {
        throw std::runtime_error("Failed to allocate memory for points");
    }

    size_t total_doubles = N * n;
    std::unique_ptr<double[]> buffer(appConfig_.data_.points_);

    if (fread(buffer.get(), sizeof(double), total_doubles, file) != total_doubles) {
        throw std::runtime_error("Failed to read binary points data");
    }

    Logger::debug("Data loading successful");
}

void DataParser::writeResults(const int* membership, const double* clusters) {
    Logger::debug("Writing results to: " + appConfig_.outputFile_);
    
    FILE* file = fopen(appConfig_.outputFile_.c_str(), "w");
    if (!file) {
        Logger::error("Cannot open output file: " + appConfig_.outputFile_);
        throw std::runtime_error("Cannot open output file");
    }
    
    struct FileGuard {
        FILE* f;
        FileGuard(FILE* file) : f(file) {}
        ~FileGuard() { if (f) if (fclose(f) != 0) throw std::runtime_error("Failed to close file"); }
    } guard(file);

    Logger::debug(std::format("Writing {} centroids with {} dimensions", appConfig_.data_.k_, appConfig_.data_.n_));
    
    for (int clusterId = 0; clusterId < appConfig_.data_.k_; ++clusterId) {
        for (int dim = 0; dim < appConfig_.data_.n_; ++dim) {
            if (fprintf(file, "%.17f", clusters[clusterId * appConfig_.data_.k_ + dim]) < 0) {
                throw std::runtime_error("Failed to write centroid data");
            }

            if (dim < appConfig_.data_.n_ - 1) {
                if (fputc(' ', file) == EOF) {
                    throw std::runtime_error("Failed to write space separator");
                }
            }
        }
        
        if (fputc('\n', file) == EOF) {
            throw std::runtime_error("Failed to write newline");
        }
    }

    Logger::debug(std::format("Writing {} cluster assignments", appConfig_.data_.N_));
    
    for (int pointId = 0; pointId < appConfig_.data_.N_; ++pointId) {
        if (fprintf(file, "%d\n", membership[pointId]) < 0) {
            throw std::runtime_error("Failed to write cluster assignment");
        }
    }
    
    Logger::debug(std::format("Successfully wrote results to: {}", appConfig_.outputFile_));
    
    Logger::debug(std::format("Results format: {} centroids + {} assignments = {} total lines",
                     appConfig_.data_.k_, appConfig_.data_.N_, appConfig_.data_.k_ + appConfig_.data_.N_));
}

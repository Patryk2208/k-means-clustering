//
// Created by patryk on 11/15/25.
//
#include "app/dataParser.hpp"

DataParser::DataParser() :
app_("Parallel k-means algorithm on cuda", "kMeans"),
appConfig_(),
logger_() {
    app_.allow_extras(false);
    app_.set_help_all_flag("--help,--help-all", "Show all help");

    app_.add_option("input", appConfig_.inputFile, "Input file to process")
        ->required()
        ->check(CLI::ExistingFile);

    app_.add_option("output", appConfig_.outputFile, "Output file for results")
        ->required()
        ->check(CLI::ExistingFile);

    app_.add_option("maxIter", appConfig_.maxIterations,
        "Maximum number of iterations of the k-means algorithm")
        ->check(CLI::Range(0, 100))
        ->default_val(50);

    app_.add_option("threshold", appConfig_.threshold,
        "Threshold for cluster membership changes in the k-means algorithm")
        ->check(CLI::Range(0, 10))
        ->default_val(0);

    app_.add_flag("-v,--verbose", appConfig_.verbose, "Verbose output");
    app_.add_flag("-d,--display", appConfig_.display,
        "Display output, only in 2 or 3 dimensions");
    app_.add_flag("-b,--binary", appConfig_.binaryFileFormat,
        "Binary input file format");

    app_.set_version_flag("-V,--version", "1.0.0");
}


ProgramConfig& DataParser::parse(int argc, char **argv) {
    try {
        app_.parse(argc, argv);
        logger_.verbosity = appConfig_.verbose ? 1 : 0;
        getDataFromFile();
    }
    catch (const CLI::ParseError &e) {
        logger_.error(e.what());
        logger_.error(app_.help());
        throw e;
    }
    catch (const std::exception &e) {
        logger_.error(e.what());
        logger_.error(app_.help());
        throw e;
    }
    return appConfig_;
}

void DataParser::getDataFromFile() {
    appConfig_.data.clear();

    if (appConfig_.binaryFileFormat) {
        readBinaryData();
    } else {
        readTextData();
    }

    if (appConfig_.data.N <= 0 || appConfig_.data.n <= 0 || appConfig_.data.k <= 0 || !appConfig_.data.points) {
        throw std::runtime_error("Invalid data loaded from file");
    }

    logger_.debug("Successfully loaded " + appConfig_.data.N + " points with " + appConfig_.data.n +
        " dimensions, " + appConfig_.data.k + " clusters\n");
}

void DataParser::readTextData() {
    FILE* file = fopen(appConfig_.inputFile.c_str(), "r");
    if (!file) {
        throw std::runtime_error("Cannot open input file: " + appConfig_.inputFile);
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

    appConfig_.data.N = N;
    appConfig_.data.n = n;
    appConfig_.data.k = k;

    if (!appConfig_.data.allocatePoints()) {
        throw std::runtime_error("Failed to allocate memory for points");
    }

    for (int i = 0; i < N; ++i) {
        for (int dim = 0; dim < n; ++dim) {
            if (fscanf(file, "%lf", &appConfig_.data.points[i].p[dim]) != 1) {
                throw std::runtime_error(
                    std::string("Failed to read coordinate [") +
                    std::to_string(i) + "][" + std::to_string(dim) + "]"
                );
            }
        }
    }

    logger_.debug("Data loading successful");
}

void DataParser::readBinaryData() {
    FILE* file = fopen(appConfig_.inputFile.c_str(), "rb");
    if (!file) {
        throw std::runtime_error("Cannot open binary input file: " + appConfig_.inputFile);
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

    appConfig_.data.N = N;
    appConfig_.data.n = n;
    appConfig_.data.k = k;

    if (!appConfig_.data.allocatePoints()) {
        throw std::runtime_error("Failed to allocate memory for points");
    }

    size_t total_doubles = N * n;
    std::unique_ptr<double[]> buffer(new double[total_doubles]);

    if (fread(buffer.get(), sizeof(double), total_doubles, file) != total_doubles) {
        throw std::runtime_error("Failed to read binary points data");
    }

    size_t idx = 0;
    for (int i = 0; i < N; ++i) {
        for (int dim = 0; dim < n; ++dim) {
            appConfig_.data.points[i].p[dim] = buffer[idx++];
        }
    }

    logger_.debug("Data loading successful");
}

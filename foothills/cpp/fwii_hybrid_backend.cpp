#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "shot3_broad_filter.hpp"

#include <omp.h>

#ifndef FWII_NO_MPI
#include <mpi.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr double D1_M2 = 1.0 / 12.0;
constexpr double D1_M1 = -2.0 / 3.0;
constexpr double D1_P1 = 2.0 / 3.0;
constexpr double D1_P2 = -1.0 / 12.0;
constexpr double D2_M2 = -1.0 / 12.0;
constexpr double D2_M1 = 4.0 / 3.0;
constexpr double D2_0 = -5.0 / 2.0;
constexpr double D2_P1 = 4.0 / 3.0;
constexpr double D2_P2 = -1.0 / 12.0;

struct MpiContext {
    int rank = 0;
    int size = 1;
#ifndef FWII_NO_MPI
    bool initialized = false;
#endif

    MpiContext(int& argc, char**& argv) {
#ifndef FWII_NO_MPI
        int provided = 0;
        if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
            throw std::runtime_error("MPI_Init_thread failed");
        }
        initialized = true;
        if (provided < MPI_THREAD_FUNNELED) {
            throw std::runtime_error("MPI implementation does not provide MPI_THREAD_FUNNELED");
        }
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
#else
        (void)argc;
        (void)argv;
#endif
    }

    ~MpiContext() {
#ifndef FWII_NO_MPI
        if (initialized) {
            MPI_Finalize();
        }
#endif
    }

    void barrier() const {
#ifndef FWII_NO_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
    }

    void abort_all(int error_code) const {
#ifndef FWII_NO_MPI
        MPI_Abort(MPI_COMM_WORLD, error_code);
#else
        (void)error_code;
#endif
    }

    double reduce_sum(double local, int root = 0) const {
#ifndef FWII_NO_MPI
        double result = 0.0;
        MPI_Reduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, root, MPI_COMM_WORLD);
        return result;
#else
        (void)root;
        return local;
#endif
    }

    double reduce_max(double local, int root = 0) const {
#ifndef FWII_NO_MPI
        double result = 0.0;
        MPI_Reduce(&local, &result, 1, MPI_DOUBLE, MPI_MAX, root, MPI_COMM_WORLD);
        return result;
#else
        (void)root;
        return local;
#endif
    }

    void reduce_sum_array(const double* local, double* global, std::size_t count, int root = 0) const {
#ifndef FWII_NO_MPI
        constexpr std::size_t chunk_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
        std::size_t offset = 0;
        while (offset < count) {
            const int chunk = static_cast<int>(std::min(chunk_max, count - offset));
            MPI_Reduce(
                const_cast<double*>(local + offset),
                global == nullptr ? nullptr : global + offset,
                chunk,
                MPI_DOUBLE,
                MPI_SUM,
                root,
                MPI_COMM_WORLD
            );
            offset += static_cast<std::size_t>(chunk);
        }
#else
        (void)root;
        if (global != nullptr && global != local) {
            std::memcpy(global, local, count * sizeof(double));
        }
#endif
    }
};

struct Arguments {
    fs::path case_dir;
    std::string mode;
    fs::path rx_path;
    fs::path rz_path;
    fs::path output_dir;
    fs::path output_file;
    int shot = -1;
    bool time_filter_enabled = false;
    bool vz_six = false;
    bool matched_broad = false;
    bool matched_gaussian = false;
    bool trace_energies = false;
    bool gaussian_lowpass = false;
    double butterworth_hz = 0.0;
    double time_filter_pass_hz = 0.0;
    double time_filter_stop_hz = 0.0;
};

[[noreturn]] void usage_error(const std::string& message) {
    std::ostringstream stream;
    stream << message << "\nUsage: fwii_hybrid_backend --case DIR --mode "
           << "generate-observed|evaluate|forward-shot "
           << "[--rx FILE --rz FILE --output DIR] "
           << "[--shot I --output-file FILE] "
           << "[--time-filter-pass-hz F1 --time-filter-stop-hz F2 [--gaussian-lowpass] | --matched-broad | --matched-gaussian [--trace-energies] | --butterworth3-hz FC]";
    throw std::runtime_error(stream.str());
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments args;
    bool filter_pass_set = false, filter_stop_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key(argv[i]);
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage_error("missing value after " + key);
            }
            return std::string(argv[++i]);
        };
        if (key == "--case") {
            args.case_dir = next();
        } else if (key == "--mode") {
            args.mode = next();
        } else if (key == "--rx") {
            args.rx_path = next();
        } else if (key == "--rz") {
            args.rz_path = next();
        } else if (key == "--output") {
            args.output_dir = next();
        } else if (key == "--output-file") {
            args.output_file = next();
        } else if (key == "--shot") {
            args.shot = std::stoi(next());
        } else if (key == "--matched-broad") {
            args.matched_broad = true;
        } else if (key == "--gaussian-lowpass") {
            args.gaussian_lowpass = true;
        } else if (key == "--matched-gaussian") {
            args.matched_gaussian = true;
        } else if (key == "--trace-energies") {
            args.trace_energies = true;
        } else if (key == "--vz-six-window") {
            args.vz_six = true;
        } else if (key == "--time-filter-pass-hz" || key == "--time-filter-stop-hz" || key == "--butterworth3-hz") {
            const std::string value = next();
            std::size_t consumed = 0;
            const double frequency = std::stod(value, &consumed);
            if (consumed != value.size() || !std::isfinite(frequency))
                usage_error("invalid frequency after " + key);
            if (key == "--butterworth3-hz") {
                if (args.butterworth_hz != 0.0 || frequency <= 0.0) usage_error("expected one positive Butterworth cutoff");
                args.butterworth_hz = frequency;
            } else if (key == "--time-filter-pass-hz") {
                if (filter_pass_set) usage_error("duplicate " + key);
                args.time_filter_pass_hz = frequency;
                filter_pass_set = true;
            } else {
                if (filter_stop_set) usage_error("duplicate " + key);
                args.time_filter_stop_hz = frequency;
                filter_stop_set = true;
            }
        } else if (key == "--help" || key == "-h") {
            usage_error("help requested");
        } else {
            usage_error("unknown argument: " + key);
        }
    }
    if (args.case_dir.empty()) {
        usage_error("--case is required");
    }
    if (args.mode.empty()) {
        usage_error("--mode is required");
    }
    if (filter_pass_set != filter_stop_set)
        usage_error("time filtering requires both --time-filter-pass-hz and --time-filter-stop-hz");
    args.time_filter_enabled = filter_pass_set && filter_stop_set;
    if (args.trace_energies && !args.matched_gaussian)
        usage_error("--trace-energies requires --matched-gaussian");
    if (args.butterworth_hz > 0.0 && (args.mode != "evaluate" || args.time_filter_enabled ||
        args.gaussian_lowpass || args.matched_broad || args.matched_gaussian || args.vz_six))
        usage_error("--butterworth3-hz is a standalone evaluation filter");
    if (args.gaussian_lowpass && (!args.time_filter_enabled || args.matched_broad || args.matched_gaussian || args.vz_six))
        usage_error("--gaussian-lowpass requires just the two low-pass corners");
    if ((args.matched_broad || args.matched_gaussian) &&
        (args.mode != "evaluate" || args.vz_six || args.time_filter_enabled ||
         (args.matched_broad && args.matched_gaussian)))
        usage_error("matched filters are mutually exclusive, standalone evaluate-only filters");
    if (args.vz_six && !args.time_filter_enabled) usage_error("v-Z preprocessing requires a low-pass stage");
    if (args.time_filter_enabled &&
        (args.mode != "evaluate" || !(0.0 < args.time_filter_pass_hz &&
                                     args.time_filter_pass_hz < args.time_filter_stop_hz)))
        usage_error("time filtering is evaluate-only and requires 0 < pass_hz < stop_hz");
    if (args.mode == "evaluate") {
        if (args.rx_path.empty() || args.rz_path.empty() || args.output_dir.empty()) {
            usage_error("evaluate requires --rx, --rz, and --output");
        }
    } else if (args.mode == "forward-shot") {
        if (args.shot < 0 || args.rx_path.empty() || args.rz_path.empty() || args.output_file.empty()) {
            usage_error("forward-shot requires --shot, --rx, --rz, and --output-file");
        }
    } else if (args.mode != "generate-observed") {
        usage_error("unsupported mode: " + args.mode);
    }
    return args;
}

std::map<std::string, std::string> read_meta(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("cannot open metadata: " + path.string());
    }
    std::string line;
    if (!std::getline(stream, line) ||
        (line != "FWII_HYBRID_CASE_V1" &&
         line != "FWII_HYBRID_CASE_V2" &&
         line != "FWII_HYBRID_CASE_V3")) {
        throw std::runtime_error("unsupported case metadata header: " + path.string());
    }
    std::map<std::string, std::string> result;
    while (std::getline(stream, line)) {
        if (line.empty()) {
            continue;
        }
        const auto pos = line.find('=');
        if (pos == std::string::npos) {
            throw std::runtime_error("invalid metadata line: " + line);
        }
        result[line.substr(0, pos)] = line.substr(pos + 1);
    }
    return result;
}

template <typename T>
std::vector<T> read_raw(const fs::path& path, std::size_t expected) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open binary file: " + path.string());
    }
    const auto bytes = static_cast<std::size_t>(stream.tellg());
    if (bytes != expected * sizeof(T)) {
        std::ostringstream message;
        message << path << " has " << bytes << " bytes; expected "
                << expected * sizeof(T);
        throw std::runtime_error(message.str());
    }
    stream.seekg(0);
    std::vector<T> data(expected);
    if (bytes > 0) {
        stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    }
    if (!stream) {
        throw std::runtime_error("failed reading binary file: " + path.string());
    }
    return data;
}

template <typename T>
void write_raw_atomic(const fs::path& path, const T* data, std::size_t count) {
    fs::create_directories(path.parent_path());
    const fs::path temporary = path.string() + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) {
            throw std::runtime_error("cannot create output: " + temporary.string());
        }
        if (count > 0) {
            stream.write(
                reinterpret_cast<const char*>(data),
                static_cast<std::streamsize>(count * sizeof(T))
            );
        }
        if (!stream) {
            throw std::runtime_error("failed writing output: " + temporary.string());
        }
    }
    std::error_code error;
    fs::remove(path, error);
    fs::rename(temporary, path);
}

void write_text_atomic(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    const fs::path temporary = path.string() + ".tmp";
    {
        std::ofstream stream(temporary, std::ios::trunc);
        if (!stream) {
            throw std::runtime_error("cannot create output: " + temporary.string());
        }
        stream << text;
        if (!stream) {
            throw std::runtime_error("failed writing output: " + temporary.string());
        }
    }
    std::error_code error;
    fs::remove(path, error);
    fs::rename(temporary, path);
}

template <typename T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t count) { allocate(count); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept { swap(other); }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            release();
            swap(other);
        }
        return *this;
    }
    ~Buffer() { release(); }

    void allocate(std::size_t count) {
        release();
        count_ = count;
        if (count_ == 0) {
            return;
        }
        void* raw = nullptr;
        const int code = posix_memalign(&raw, 64, count_ * sizeof(T));
        if (code != 0 || raw == nullptr) {
            throw std::bad_alloc();
        }
        data_ = static_cast<T*>(raw);
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    std::size_t size() const { return count_; }
    T& operator[](std::size_t index) { return data_[index]; }
    const T& operator[](std::size_t index) const { return data_[index]; }

private:
    T* data_ = nullptr;
    std::size_t count_ = 0;

    void release() {
        std::free(data_);
        data_ = nullptr;
        count_ = 0;
    }
    void swap(Buffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(count_, other.count_);
    }
};

template <typename T>
void parallel_fill(T* data, std::size_t count, T value) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(count); ++i) {
        data[static_cast<std::size_t>(i)] = value;
    }
}

template <typename T>
void parallel_copy(T* destination, const T* source, std::size_t count) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(count); ++i) {
        destination[static_cast<std::size_t>(i)] = source[static_cast<std::size_t>(i)];
    }
}

struct CsrMatrix {
    std::int64_t nrows = 0;
    std::vector<std::int64_t> rowptr;
    std::vector<std::int64_t> colind;
    std::vector<double> values;
    std::vector<std::int64_t> nonempty_rows;

    static CsrMatrix load(const fs::path& directory, const std::string& name, std::int64_t nrows) {
        CsrMatrix matrix;
        matrix.nrows = nrows;
        matrix.rowptr = read_raw<std::int64_t>(
            directory / (name + ".rowptr.i64"), static_cast<std::size_t>(nrows + 1)
        );
        const auto nnz = static_cast<std::size_t>(matrix.rowptr.back());
        matrix.colind = read_raw<std::int64_t>(directory / (name + ".colind.i64"), nnz);
        matrix.values = read_raw<double>(directory / (name + ".values.f64"), nnz);
        matrix.nonempty_rows.reserve(std::min<std::size_t>(nnz, static_cast<std::size_t>(nrows)));
        for (std::int64_t row = 0; row < nrows; ++row) {
            if (matrix.rowptr[static_cast<std::size_t>(row)] !=
                matrix.rowptr[static_cast<std::size_t>(row + 1)]) {
                matrix.nonempty_rows.push_back(row);
            }
        }
        return matrix;
    }

    void add(const double* input, double* output) const {
#pragma omp parallel for schedule(static)
        for (std::int64_t k = 0; k < static_cast<std::int64_t>(nonempty_rows.size()); ++k) {
            const std::int64_t row = nonempty_rows[static_cast<std::size_t>(k)];
            double sum = 0.0;
            const std::int64_t begin = rowptr[static_cast<std::size_t>(row)];
            const std::int64_t end = rowptr[static_cast<std::size_t>(row + 1)];
            for (std::int64_t item = begin; item < end; ++item) {
                sum += values[static_cast<std::size_t>(item)] *
                       input[static_cast<std::size_t>(colind[static_cast<std::size_t>(item)])];
            }
            output[static_cast<std::size_t>(row)] += sum;
        }
    }
};

struct ModelData {
    std::vector<double> velocity;
    std::vector<double> velocity_squared;
    std::vector<double> gx;
    std::vector<double> gz;
    std::vector<double> ax;
    std::vector<double> bx;
    std::vector<double> az;
    std::vector<double> bz;
    std::vector<std::int64_t> active_cpml_x;
    std::vector<double> active_cpml_x_a;
    std::vector<double> active_cpml_x_b;
    std::vector<std::int64_t> active_cpml_z;
    std::vector<double> active_cpml_z_a;
    std::vector<double> active_cpml_z_b;
};

struct EffectiveGradients {
    Buffer<double> gx;
    Buffer<double> gz;

    EffectiveGradients(
        const ModelData& model,
        const double* mx,
        const double* mz,
        std::size_t nspace
    ) : gx(nspace), gz(nspace) {
#pragma omp parallel for schedule(static)
        for (std::int64_t id_signed = 0;
             id_signed < static_cast<std::int64_t>(nspace);
             ++id_signed) {
            const std::size_t id = static_cast<std::size_t>(id_signed);
            gx[id] = model.gx[id] - 2.0 * mx[id];
            gz[id] = model.gz[id] - 2.0 * mz[id];
        }
    }
};

struct CaseData {
    fs::path root;
    int nx = 0;
    int nz = 0;
    int nt = 0;
    int nshots = 0;
    int checkpoint_interval = 0;
    int derivative_float_bytes = 4;
    bool has_data_weights = false;
    fwii::GaussianResponse observed_response = fwii::GaussianResponse::None;
    std::string inversion_data_mode = "full";
    double dx = 0.0;
    double dz = 0.0;
    double dt = 0.0;
    double inv_dx = 0.0;
    double inv_dz = 0.0;
    double inv_dx2 = 0.0;
    double inv_dz2 = 0.0;
    double dt2 = 0.0;
    std::size_t nspace = 0;

    std::vector<std::uint8_t> active;
    ModelData true_model;
    ModelData inv_model;
    std::vector<double> true_rx;
    std::vector<double> true_rz;

    CsrMatrix dx_corr;
    CsrMatrix dz_corr;
    CsrMatrix dxx_corr;
    CsrMatrix dzz_corr;
    CsrMatrix dx_corr_t;
    CsrMatrix dz_corr_t;
    CsrMatrix dxx_corr_t;
    CsrMatrix dzz_corr_t;

    std::vector<std::int32_t> source_iz;
    std::vector<std::int32_t> source_ix;
    std::vector<std::int64_t> source_id;
    std::vector<double> source_scale;
    std::vector<double> wavelet;
    std::vector<std::int64_t> receiver_offsets;
    std::vector<std::int32_t> receiver_iz;
    std::vector<std::int32_t> receiver_ix;
    std::vector<std::int64_t> receiver_id;

    static ModelData load_model(const fs::path& directory, const std::string& prefix,
                                std::size_t nspace, int nx, int nz,
                                const std::vector<std::uint8_t>& active) {
        ModelData model;
        model.velocity = read_raw<double>(directory / (prefix + "_velocity.f64"), nspace);
        model.gx = read_raw<double>(directory / (prefix + "_gx.f64"), nspace);
        model.gz = read_raw<double>(directory / (prefix + "_gz.f64"), nspace);
        model.ax = read_raw<double>(directory / (prefix + "_cpml_ax.f64"), static_cast<std::size_t>(nx));
        model.bx = read_raw<double>(directory / (prefix + "_cpml_bx.f64"), static_cast<std::size_t>(nx));
        model.az = read_raw<double>(directory / (prefix + "_cpml_az.f64"), static_cast<std::size_t>(nz));
        model.bz = read_raw<double>(directory / (prefix + "_cpml_bz.f64"), static_cast<std::size_t>(nz));
        model.velocity_squared.resize(nspace);
        // Startup-only initialization is intentionally serial.  This avoids moving
        // the returned vectors while OpenMP runtimes or race detectors still retain
        // worker bookkeeping for the initialization region; it has no measurable
        // impact on the time-stepping workload.
        for (std::size_t i = 0; i < nspace; ++i) {
            const double value = model.velocity[i];
            model.velocity_squared[i] = value * value;
        }
        model.active_cpml_x.reserve(nspace / 8);
        model.active_cpml_x_a.reserve(nspace / 8);
        model.active_cpml_x_b.reserve(nspace / 8);
        model.active_cpml_z.reserve(nspace / 8);
        model.active_cpml_z_a.reserve(nspace / 8);
        model.active_cpml_z_b.reserve(nspace / 8);
        for (int iz = 0; iz < nz; ++iz) {
            const bool z_cpml = std::abs(model.az[static_cast<std::size_t>(iz)]) > 0.0;
            const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(nx);
            for (int ix = 0; ix < nx; ++ix) {
                const std::size_t id = row + static_cast<std::size_t>(ix);
                if (active[id] == 0) {
                    continue;
                }
                if (std::abs(model.ax[static_cast<std::size_t>(ix)]) > 0.0) {
                    model.active_cpml_x.push_back(static_cast<std::int64_t>(id));
                    model.active_cpml_x_a.push_back(model.ax[static_cast<std::size_t>(ix)]);
                    model.active_cpml_x_b.push_back(model.bx[static_cast<std::size_t>(ix)]);
                }
                if (z_cpml) {
                    model.active_cpml_z.push_back(static_cast<std::int64_t>(id));
                    model.active_cpml_z_a.push_back(model.az[static_cast<std::size_t>(iz)]);
                    model.active_cpml_z_b.push_back(model.bz[static_cast<std::size_t>(iz)]);
                }
            }
        }
        return model;
    }

    explicit CaseData(const fs::path& case_dir, const std::string& mode)
        : root(fs::absolute(case_dir)) {
        const auto meta = read_meta(root / "case.meta");
        auto get = [&](const std::string& key) -> const std::string& {
            const auto iterator = meta.find(key);
            if (iterator == meta.end()) {
                throw std::runtime_error("missing case metadata key: " + key);
            }
            return iterator->second;
        };
        nx = std::stoi(get("nx"));
        nz = std::stoi(get("nz"));
        nt = std::stoi(get("nt"));
        nshots = std::stoi(get("nshots"));
        checkpoint_interval = std::stoi(get("checkpoint_interval"));
        derivative_float_bytes = std::stoi(get("derivative_float_bytes"));
        dx = std::stod(get("dx"));
        dz = std::stod(get("dz"));
        dt = std::stod(get("dt"));
        const auto observed = meta.find("observed_boundary");
        if (observed != meta.end()) {
            if (observed->second == "FS") observed_response = fwii::GaussianResponse::FreeSurface;
            else if (observed->second == "AB") observed_response = fwii::GaussianResponse::AbsorbingTop;
            else throw std::runtime_error("observed_boundary must be FS or AB");
        }
        const auto data_weight_mode_iter = meta.find("data_weight_mode");
        const std::string data_weight_mode =
            data_weight_mode_iter == meta.end() ? "none" : data_weight_mode_iter->second;
        if (data_weight_mode == "provided") {
            has_data_weights = true;
        } else if (data_weight_mode == "none") {
            has_data_weights = false;
        } else {
            throw std::runtime_error("unsupported data_weight_mode: " + data_weight_mode);
        }
        const auto inversion_data_mode_iter = meta.find("inversion_data_mode");
        inversion_data_mode = (
            inversion_data_mode_iter == meta.end()
                ? "full"
                : inversion_data_mode_iter->second
        );
        if (inversion_data_mode != "full") {
            throw std::runtime_error(
                "unsupported inversion_data_mode: " + inversion_data_mode
            );
        }
        if (nx < 5 || nz < 5 || nt < 1 || nshots < 1 || checkpoint_interval < 1) {
            throw std::runtime_error("invalid case dimensions or checkpoint interval");
        }
        if (derivative_float_bytes != 4 && derivative_float_bytes != 8) {
            throw std::runtime_error("derivative_float_bytes must be 4 or 8");
        }
        nspace = static_cast<std::size_t>(nx) * static_cast<std::size_t>(nz);
        inv_dx = 1.0 / dx;
        inv_dz = 1.0 / dz;
        inv_dx2 = inv_dx * inv_dx;
        inv_dz2 = inv_dz * inv_dz;
        dt2 = dt * dt;

        const fs::path directory = root / "static";
        active = read_raw<std::uint8_t>(directory / "active.u8", nspace);
        if (mode == "generate-observed") {
            true_model = load_model(directory, "true", nspace, nx, nz, active);
            true_rx = read_raw<double>(directory / "true_rx.f64", nspace);
            true_rz = read_raw<double>(directory / "true_rz.f64", nspace);
        } else {
            inv_model = load_model(directory, "inv", nspace, nx, nz, active);
        }

        // Every mode needs the forward IBM corrections.  Only objective/gradient
        // evaluation needs the exported exact transposes, so avoid duplicating
        // those large sparse arrays in observed-generation and snapshot jobs.
        const auto n = static_cast<std::int64_t>(nspace);
        dx_corr = CsrMatrix::load(directory, "corr_dx", n);
        dz_corr = CsrMatrix::load(directory, "corr_dz", n);
        dxx_corr = CsrMatrix::load(directory, "corr_dxx", n);
        dzz_corr = CsrMatrix::load(directory, "corr_dzz", n);
        if (mode == "evaluate") {
            dx_corr_t = CsrMatrix::load(directory, "corr_dx_t", n);
            dz_corr_t = CsrMatrix::load(directory, "corr_dz_t", n);
            dxx_corr_t = CsrMatrix::load(directory, "corr_dxx_t", n);
            dzz_corr_t = CsrMatrix::load(directory, "corr_dzz_t", n);
        }

        source_iz = read_raw<std::int32_t>(directory / "source_iz.i32", static_cast<std::size_t>(nshots));
        source_ix = read_raw<std::int32_t>(directory / "source_ix.i32", static_cast<std::size_t>(nshots));
        source_id.resize(static_cast<std::size_t>(nshots));
        for (int shot = 0; shot < nshots; ++shot) {
            source_id[static_cast<std::size_t>(shot)] =
                static_cast<std::int64_t>(source_iz[static_cast<std::size_t>(shot)]) * nx +
                static_cast<std::int64_t>(source_ix[static_cast<std::size_t>(shot)]);
        }
        source_scale = read_raw<double>(directory / "source_scale.f64", static_cast<std::size_t>(nshots));
        wavelet = read_raw<double>(directory / "wavelet.f64", static_cast<std::size_t>(nt));
        receiver_offsets = read_raw<std::int64_t>(
            directory / "receiver_offsets.i64", static_cast<std::size_t>(nshots + 1)
        );
        const std::size_t total_receivers = static_cast<std::size_t>(receiver_offsets.back());
        receiver_iz = read_raw<std::int32_t>(directory / "receiver_iz.i32", total_receivers);
        receiver_ix = read_raw<std::int32_t>(directory / "receiver_ix.i32", total_receivers);
        receiver_id.resize(total_receivers);
        for (std::size_t receiver = 0; receiver < total_receivers; ++receiver) {
            receiver_id[receiver] = static_cast<std::int64_t>(receiver_iz[receiver]) * nx +
                                    static_cast<std::int64_t>(receiver_ix[receiver]);
        }
    }

    std::size_t receiver_count(int shot) const {
        return static_cast<std::size_t>(receiver_offsets[static_cast<std::size_t>(shot + 1)] -
                                        receiver_offsets[static_cast<std::size_t>(shot)]);
    }

    std::size_t receiver_begin(int shot) const {
        return static_cast<std::size_t>(receiver_offsets[static_cast<std::size_t>(shot)]);
    }
};

void base_d1_d2_x(
    const CaseData& c,
    const double* __restrict__ input,
    double* __restrict__ d1,
    double* __restrict__ d2,
    bool transpose_d1
) {
    const double c_m2 = (transpose_d1 ? -D1_M2 : D1_M2) * c.inv_dx;
    const double c_m1 = (transpose_d1 ? -D1_M1 : D1_M1) * c.inv_dx;
    const double c_p1 = (transpose_d1 ? -D1_P1 : D1_P1) * c.inv_dx;
    const double c_p2 = (transpose_d1 ? -D1_P2 : D1_P2) * c.inv_dx;
#pragma omp parallel for schedule(static)
    for (int iz = 0; iz < c.nz; ++iz) {
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
        for (int ix = 0; ix < 2; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = ix >= 2 ? input[id - 2] : 0.0;
            const double vm1 = ix >= 1 ? input[id - 1] : 0.0;
            const double v0 = input[id];
            const double vp1 = ix + 1 < c.nx ? input[id + 1] : 0.0;
            const double vp2 = ix + 2 < c.nx ? input[id + 2] : 0.0;
            d1[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
            d2[id] = c.inv_dx2 *
                     (D2_M2 * vm2 + D2_M1 * vm1 + D2_0 * v0 +
                      D2_P1 * vp1 + D2_P2 * vp2);
        }
#pragma omp simd
        for (int ix = 2; ix < c.nx - 2; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = input[id - 2];
            const double vm1 = input[id - 1];
            const double v0 = input[id];
            const double vp1 = input[id + 1];
            const double vp2 = input[id + 2];
            d1[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
            d2[id] = c.inv_dx2 *
                     (D2_M2 * vm2 + D2_M1 * vm1 + D2_0 * v0 +
                      D2_P1 * vp1 + D2_P2 * vp2);
        }
        for (int ix = c.nx - 2; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = input[id - 2];
            const double vm1 = input[id - 1];
            const double v0 = input[id];
            const double vp1 = ix + 1 < c.nx ? input[id + 1] : 0.0;
            const double vp2 = ix + 2 < c.nx ? input[id + 2] : 0.0;
            d1[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
            d2[id] = c.inv_dx2 *
                     (D2_M2 * vm2 + D2_M1 * vm1 + D2_0 * v0 +
                      D2_P1 * vp1 + D2_P2 * vp2);
        }
    }
}

void base_d1_d2_z(
    const CaseData& c,
    const double* __restrict__ input,
    double* __restrict__ d1,
    double* __restrict__ d2,
    bool transpose_d1
) {
    const double c_m2 = (transpose_d1 ? -D1_M2 : D1_M2) * c.inv_dz;
    const double c_m1 = (transpose_d1 ? -D1_M1 : D1_M1) * c.inv_dz;
    const double c_p1 = (transpose_d1 ? -D1_P1 : D1_P1) * c.inv_dz;
    const double c_p2 = (transpose_d1 ? -D1_P2 : D1_P2) * c.inv_dz;
#pragma omp parallel for schedule(static)
    for (int iz = 2; iz < c.nz - 2; ++iz) {
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
#pragma omp simd
        for (int ix = 0; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = input[id - 2ULL * c.nx];
            const double vm1 = input[id - static_cast<std::size_t>(c.nx)];
            const double v0 = input[id];
            const double vp1 = input[id + static_cast<std::size_t>(c.nx)];
            const double vp2 = input[id + 2ULL * c.nx];
            d1[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
            d2[id] = c.inv_dz2 *
                     (D2_M2 * vm2 + D2_M1 * vm1 + D2_0 * v0 +
                      D2_P1 * vp1 + D2_P2 * vp2);
        }
    }
    const std::array<int, 4> boundary_rows{0, 1, c.nz - 2, c.nz - 1};
#pragma omp parallel for schedule(static)
    for (int boundary = 0; boundary < 4; ++boundary) {
        const int iz = boundary_rows[static_cast<std::size_t>(boundary)];
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
#pragma omp simd
        for (int ix = 0; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = iz >= 2 ? input[id - 2ULL * c.nx] : 0.0;
            const double vm1 = iz >= 1 ? input[id - static_cast<std::size_t>(c.nx)] : 0.0;
            const double v0 = input[id];
            const double vp1 = iz + 1 < c.nz ? input[id + static_cast<std::size_t>(c.nx)] : 0.0;
            const double vp2 = iz + 2 < c.nz ? input[id + 2ULL * c.nx] : 0.0;
            d1[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
            d2[id] = c.inv_dz2 *
                     (D2_M2 * vm2 + D2_M1 * vm1 + D2_0 * v0 +
                      D2_P1 * vp1 + D2_P2 * vp2);
        }
    }
}

void base_d1_x(
    const CaseData& c,
    const double* __restrict__ input,
    double* __restrict__ output,
    bool transpose
) {
    const double c_m2 = (transpose ? -D1_M2 : D1_M2) * c.inv_dx;
    const double c_m1 = (transpose ? -D1_M1 : D1_M1) * c.inv_dx;
    const double c_p1 = (transpose ? -D1_P1 : D1_P1) * c.inv_dx;
    const double c_p2 = (transpose ? -D1_P2 : D1_P2) * c.inv_dx;
#pragma omp parallel for schedule(static)
    for (int iz = 0; iz < c.nz; ++iz) {
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
        for (int ix = 0; ix < 2; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = ix >= 2 ? input[id - 2] : 0.0;
            const double vm1 = ix >= 1 ? input[id - 1] : 0.0;
            const double vp1 = ix + 1 < c.nx ? input[id + 1] : 0.0;
            const double vp2 = ix + 2 < c.nx ? input[id + 2] : 0.0;
            output[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
        }
#pragma omp simd
        for (int ix = 2; ix < c.nx - 2; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            output[id] = c_m2 * input[id - 2] + c_m1 * input[id - 1] +
                         c_p1 * input[id + 1] + c_p2 * input[id + 2];
        }
        for (int ix = c.nx - 2; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = input[id - 2];
            const double vm1 = input[id - 1];
            const double vp1 = ix + 1 < c.nx ? input[id + 1] : 0.0;
            const double vp2 = ix + 2 < c.nx ? input[id + 2] : 0.0;
            output[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
        }
    }
}

void base_d1_z(
    const CaseData& c,
    const double* __restrict__ input,
    double* __restrict__ output,
    bool transpose
) {
    const double c_m2 = (transpose ? -D1_M2 : D1_M2) * c.inv_dz;
    const double c_m1 = (transpose ? -D1_M1 : D1_M1) * c.inv_dz;
    const double c_p1 = (transpose ? -D1_P1 : D1_P1) * c.inv_dz;
    const double c_p2 = (transpose ? -D1_P2 : D1_P2) * c.inv_dz;
#pragma omp parallel for schedule(static)
    for (int iz = 2; iz < c.nz - 2; ++iz) {
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
#pragma omp simd
        for (int ix = 0; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            output[id] = c_m2 * input[id - 2ULL * c.nx] +
                         c_m1 * input[id - static_cast<std::size_t>(c.nx)] +
                         c_p1 * input[id + static_cast<std::size_t>(c.nx)] +
                         c_p2 * input[id + 2ULL * c.nx];
        }
    }
    const std::array<int, 4> boundary_rows{0, 1, c.nz - 2, c.nz - 1};
#pragma omp parallel for schedule(static)
    for (int boundary = 0; boundary < 4; ++boundary) {
        const int iz = boundary_rows[static_cast<std::size_t>(boundary)];
        const std::size_t row = static_cast<std::size_t>(iz) * static_cast<std::size_t>(c.nx);
#pragma omp simd
        for (int ix = 0; ix < c.nx; ++ix) {
            const std::size_t id = row + static_cast<std::size_t>(ix);
            const double vm2 = iz >= 2 ? input[id - 2ULL * c.nx] : 0.0;
            const double vm1 = iz >= 1 ? input[id - static_cast<std::size_t>(c.nx)] : 0.0;
            const double vp1 = iz + 1 < c.nz ? input[id + static_cast<std::size_t>(c.nx)] : 0.0;
            const double vp2 = iz + 2 < c.nz ? input[id + 2ULL * c.nx] : 0.0;
            output[id] = c_m2 * vm2 + c_m1 * vm1 + c_p1 * vp1 + c_p2 * vp2;
        }
    }
}

void derivative_d1_x(const CaseData& c, const double* input, double* output, bool transpose) {
    base_d1_x(c, input, output, transpose);
    (transpose ? c.dx_corr_t : c.dx_corr).add(input, output);
}

void derivative_d1_z(const CaseData& c, const double* input, double* output, bool transpose) {
    base_d1_z(c, input, output, transpose);
    (transpose ? c.dz_corr_t : c.dz_corr).add(input, output);
}

void derivative_d1_d2_x(const CaseData& c, const double* input, double* d1, double* d2, bool transpose) {
    base_d1_d2_x(c, input, d1, d2, transpose);
    (transpose ? c.dx_corr_t : c.dx_corr).add(input, d1);
    // D2 stencil and its correction are symmetric only in the base part; use exported transpose.
    (transpose ? c.dxx_corr_t : c.dxx_corr).add(input, d2);
}

void derivative_d1_d2_z(const CaseData& c, const double* input, double* d1, double* d2, bool transpose) {
    base_d1_d2_z(c, input, d1, d2, transpose);
    (transpose ? c.dz_corr_t : c.dz_corr).add(input, d1);
    (transpose ? c.dzz_corr_t : c.dzz_corr).add(input, d2);
}

struct ForwardWorkspace {
    std::array<Buffer<double>, 3> p;
    int previous = 0;
    int current = 1;
    int next = 2;
    Buffer<double> mem_px;
    Buffer<double> mem_pxx;
    Buffer<double> mem_pz;
    Buffer<double> mem_pzz;
    Buffer<double> px;
    Buffer<double> pxx;
    Buffer<double> pz;
    Buffer<double> pzz;
    Buffer<double> temporary;

    explicit ForwardWorkspace(std::size_t n)
        : p{Buffer<double>(n), Buffer<double>(n), Buffer<double>(n)},
          mem_px(n), mem_pxx(n), mem_pz(n), mem_pzz(n),
          px(n), pxx(n), pz(n), pzz(n), temporary(n) {
        reset();
    }

    void reset() {
        for (auto& item : p) {
            parallel_fill(item.data(), item.size(), 0.0);
        }
        parallel_fill(mem_px.data(), mem_px.size(), 0.0);
        parallel_fill(mem_pxx.data(), mem_pxx.size(), 0.0);
        parallel_fill(mem_pz.data(), mem_pz.size(), 0.0);
        parallel_fill(mem_pzz.data(), mem_pzz.size(), 0.0);
        previous = 0;
        current = 1;
        next = 2;
    }

    double* p_previous() { return p[static_cast<std::size_t>(previous)].data(); }
    double* p_current() { return p[static_cast<std::size_t>(current)].data(); }
    double* p_next() { return p[static_cast<std::size_t>(next)].data(); }
    const double* p_previous() const { return p[static_cast<std::size_t>(previous)].data(); }
    const double* p_current() const { return p[static_cast<std::size_t>(current)].data(); }

    void advance() {
        const int old_previous = previous;
        previous = current;
        current = next;
        next = old_previous;
    }
};

struct CheckpointStore {
    std::size_t nspace = 0;
    int interval = 0;
    int nt = 0;
    int count = 0;
    Buffer<double> states;

    CheckpointStore(std::size_t n, int interval_value, int nt_value)
        : nspace(n), interval(interval_value), nt(nt_value),
          count((nt_value + interval_value - 1) / interval_value),
          states(static_cast<std::size_t>(count) * 6ULL * n) {}

    double* state(int checkpoint, int component) {
        return states.data() +
               (static_cast<std::size_t>(checkpoint) * 6ULL + static_cast<std::size_t>(component)) * nspace;
    }
    const double* state(int checkpoint, int component) const {
        return states.data() +
               (static_cast<std::size_t>(checkpoint) * 6ULL + static_cast<std::size_t>(component)) * nspace;
    }

    void save(int checkpoint, const ForwardWorkspace& workspace) {
        parallel_copy(state(checkpoint, 0), workspace.p_previous(), nspace);
        parallel_copy(state(checkpoint, 1), workspace.p_current(), nspace);
        parallel_copy(state(checkpoint, 2), workspace.mem_px.data(), nspace);
        parallel_copy(state(checkpoint, 3), workspace.mem_pxx.data(), nspace);
        parallel_copy(state(checkpoint, 4), workspace.mem_pz.data(), nspace);
        parallel_copy(state(checkpoint, 5), workspace.mem_pzz.data(), nspace);
    }

    void load(int checkpoint, ForwardWorkspace& workspace) const {
        workspace.previous = 0;
        workspace.current = 1;
        workspace.next = 2;
        parallel_copy(workspace.p[0].data(), state(checkpoint, 0), nspace);
        parallel_copy(workspace.p[1].data(), state(checkpoint, 1), nspace);
        parallel_fill(workspace.p[2].data(), nspace, 0.0);
        parallel_copy(workspace.mem_px.data(), state(checkpoint, 2), nspace);
        parallel_copy(workspace.mem_pxx.data(), state(checkpoint, 3), nspace);
        parallel_copy(workspace.mem_pz.data(), state(checkpoint, 4), nspace);
        parallel_copy(workspace.mem_pzz.data(), state(checkpoint, 5), nspace);
    }
};

void forward_step(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* gz_effective,
    int shot,
    int time_index,
    ForwardWorkspace& w
) {
    const double* p = w.p_current();
    derivative_d1_d2_x(c, p, w.px.data(), w.pxx.data(), false);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_x.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_x[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double updated = model.active_cpml_x_b[index] * w.mem_px[id] +
                               model.active_cpml_x_a[index] * w.px[id];
        w.mem_px[id] = updated;
        w.px[id] += updated;
    }
    derivative_d1_x(c, w.mem_px.data(), w.temporary.data(), false);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        w.pxx[id] += w.temporary[id];
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_x.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_x[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double updated = model.active_cpml_x_b[index] * w.mem_pxx[id] +
                               model.active_cpml_x_a[index] * w.pxx[id];
        w.mem_pxx[id] = updated;
        w.pxx[id] += updated;
    }

    derivative_d1_d2_z(c, p, w.pz.data(), w.pzz.data(), false);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_z.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_z[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double updated = model.active_cpml_z_b[index] * w.mem_pz[id] +
                               model.active_cpml_z_a[index] * w.pz[id];
        w.mem_pz[id] = updated;
        w.pz[id] += updated;
    }
    derivative_d1_z(c, w.mem_pz.data(), w.temporary.data(), false);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        w.pzz[id] += w.temporary[id];
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_z.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_z[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double updated = model.active_cpml_z_b[index] * w.mem_pzz[id] +
                               model.active_cpml_z_a[index] * w.pzz[id];
        w.mem_pzz[id] = updated;
        w.pzz[id] += updated;
    }

    const double* previous = w.p_previous();
    const double* current = w.p_current();
    double* next = w.p_next();
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        if (c.active[id] == 0) {
            next[id] = 0.0;
            continue;
        }
        const double spatial = w.pxx[id] + w.pzz[id] +
                               gx_effective[id] * w.px[id] +
                               gz_effective[id] * w.pz[id];
        next[id] = 2.0 * current[id] - previous[id] +
                   c.dt2 * model.velocity_squared[id] * spatial;
    }
    const std::size_t source_id = static_cast<std::size_t>(c.source_id[static_cast<std::size_t>(shot)]);
    next[source_id] += c.dt2 * model.velocity_squared[source_id] *
                       c.source_scale[static_cast<std::size_t>(shot)] *
                       c.wavelet[static_cast<std::size_t>(time_index)];
    w.advance();
}

std::vector<double> forward_shot(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* gz_effective,
    int shot,
    ForwardWorkspace& workspace,
    CheckpointStore* checkpoints
) {
    workspace.reset();
    const std::size_t nrec = c.receiver_count(shot);
    const std::size_t rec_begin = c.receiver_begin(shot);
    std::vector<double> data(static_cast<std::size_t>(c.nt) * nrec);
    int checkpoint_index = 0;
    for (int it = 0; it < c.nt; ++it) {
        if (checkpoints != nullptr && it % c.checkpoint_interval == 0) {
            checkpoints->save(checkpoint_index++, workspace);
        }
        const double* current = workspace.p_current();
        // Receiver sampling is deliberately serial: nrec is tiny compared with
        // the 2-D grid, so creating an OpenMP workshare at every time step is
        // slower than this contiguous loop.
        for (std::size_t ir = 0; ir < nrec; ++ir) {
            const std::size_t global = rec_begin + ir;
            const std::size_t id = static_cast<std::size_t>(c.receiver_id[global]);
            data[static_cast<std::size_t>(it) * nrec + ir] = current[id];
        }
        forward_step(c, model, gx_effective, gz_effective, shot, it, workspace);
    }
    return data;
}

struct AdjointWorkspace {
    Buffer<double> adj_current;
    Buffer<double> adj_next;
    Buffer<double> adj_previous_out;
    Buffer<double> adj_current_out;
    Buffer<double> adj_spatial;
    Buffer<double> adj_from_spatial;
    Buffer<double> adj_mem_px;
    Buffer<double> adj_mem_pxx;
    Buffer<double> adj_mem_pz;
    Buffer<double> adj_mem_pzz;
    Buffer<double> temp1;
    Buffer<double> temp2;
    Buffer<double> temp3;
    Buffer<double> temp4;

    explicit AdjointWorkspace(std::size_t n)
        : adj_current(n), adj_next(n), adj_previous_out(n), adj_current_out(n),
          adj_spatial(n), adj_from_spatial(n), adj_mem_px(n), adj_mem_pxx(n),
          adj_mem_pz(n), adj_mem_pzz(n), temp1(n), temp2(n), temp3(n), temp4(n) {
        reset();
    }

    void reset() {
        parallel_fill(adj_current.data(), adj_current.size(), 0.0);
        parallel_fill(adj_next.data(), adj_next.size(), 0.0);
        parallel_fill(adj_mem_px.data(), adj_mem_px.size(), 0.0);
        parallel_fill(adj_mem_pxx.data(), adj_mem_pxx.size(), 0.0);
        parallel_fill(adj_mem_pz.data(), adj_mem_pz.size(), 0.0);
        parallel_fill(adj_mem_pzz.data(), adj_mem_pzz.size(), 0.0);
    }
};

void axis_transpose_x(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* adj_spatial,
    Buffer<double>& adj_mem_first,
    Buffer<double>& adj_mem_second,
    AdjointWorkspace& a
) {
    // Outside CPML, the second-driver adjoint is simply adj_spatial and the
    // memory adjoints remain zero. Only touch the compact active-CPML strip.
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp2[id] = adj_spatial[id];
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_x.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_x[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double total = adj_spatial[id] + adj_mem_second[id];
        a.temp2[id] = adj_spatial[id] + model.active_cpml_x_a[index] * total;
        adj_mem_second[id] = model.active_cpml_x_b[index] * total;
    }
    // temp3 = D2^T(second_driver), temp4 = D1^T(second_driver).
    derivative_d1_d2_x(c, a.temp2.data(), a.temp4.data(), a.temp3.data(), true);

    // temp2 = adj_first = (gx - 2*mx) * adj_spatial.
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp2[id] = gx_effective[id] * adj_spatial[id];
    }
    // temp1 = D1^T(adj_first); add to pressure adjoint.
    derivative_d1_x(c, a.temp2.data(), a.temp1.data(), true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp3[id] += a.temp1[id];
        a.temp4[id] += a.temp2[id] + adj_mem_first[id];
    }
    // Apply memory mask and propagate first-memory recurrence backward.
    parallel_fill(a.temp2.data(), c.nspace, 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_x.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_x[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double total = a.temp4[id];
        adj_mem_first[id] = model.active_cpml_x_b[index] * total;
        a.temp2[id] = model.active_cpml_x_a[index] * total;
    }
    derivative_d1_x(c, a.temp2.data(), a.temp1.data(), true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.adj_from_spatial[id] += a.temp3[id] + a.temp1[id];
    }
}

void axis_transpose_z(
    const CaseData& c,
    const ModelData& model,
    const double* gz_effective,
    const double* adj_spatial,
    Buffer<double>& adj_mem_first,
    Buffer<double>& adj_mem_second,
    AdjointWorkspace& a
) {
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp2[id] = adj_spatial[id];
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_z.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_z[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double total = adj_spatial[id] + adj_mem_second[id];
        a.temp2[id] = adj_spatial[id] + model.active_cpml_z_a[index] * total;
        adj_mem_second[id] = model.active_cpml_z_b[index] * total;
    }
    derivative_d1_d2_z(c, a.temp2.data(), a.temp4.data(), a.temp3.data(), true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp2[id] = gz_effective[id] * adj_spatial[id];
    }
    derivative_d1_z(c, a.temp2.data(), a.temp1.data(), true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.temp3[id] += a.temp1[id];
        a.temp4[id] += a.temp2[id] + adj_mem_first[id];
    }
    parallel_fill(a.temp2.data(), c.nspace, 0.0);
#pragma omp parallel for schedule(static)
    for (std::int64_t k = 0;
         k < static_cast<std::int64_t>(model.active_cpml_z.size());
         ++k) {
        const std::size_t id = static_cast<std::size_t>(
            model.active_cpml_z[static_cast<std::size_t>(k)]
        );
        const std::size_t index = static_cast<std::size_t>(k);
        const double total = a.temp4[id];
        adj_mem_first[id] = model.active_cpml_z_b[index] * total;
        a.temp2[id] = model.active_cpml_z_a[index] * total;
    }
    derivative_d1_z(c, a.temp2.data(), a.temp1.data(), true);
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.adj_from_spatial[id] += a.temp3[id] + a.temp1[id];
    }
}

void reverse_step(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* gz_effective,
    AdjointWorkspace& a
) {
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        const double q = c.active[id] != 0 ? a.adj_next[id] : 0.0;
        a.adj_spatial[id] = c.dt2 * model.velocity_squared[id] * q;
        a.adj_from_spatial[id] = 0.0;
        a.adj_previous_out[id] = -q;
    }
    axis_transpose_x(
        c, model, gx_effective, a.adj_spatial.data(), a.adj_mem_px, a.adj_mem_pxx, a
    );
    axis_transpose_z(
        c, model, gz_effective, a.adj_spatial.data(), a.adj_mem_pz, a.adj_mem_pzz, a
    );
#pragma omp parallel for schedule(static)
    for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
        const std::size_t id = static_cast<std::size_t>(id_signed);
        a.adj_current_out[id] = (c.active[id] != 0 ? a.adj_current[id] : 0.0) +
                                2.0 * (c.active[id] != 0 ? a.adj_next[id] : 0.0) +
                                a.adj_from_spatial[id];
    }
}

template <typename DerivativeType>
void gradient_from_checkpoints_typed(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* gz_effective,
    int shot,
    const std::vector<double>& residual,
    const CheckpointStore& checkpoints,
    ForwardWorkspace& forward_workspace,
    AdjointWorkspace& adjoint,
    double* aggregate_gradient_x,
    double* aggregate_gradient_z
) {
    const int max_block = std::min(c.checkpoint_interval, c.nt);
    Buffer<DerivativeType> px_block(static_cast<std::size_t>(max_block) * c.nspace);
    Buffer<DerivativeType> pz_block(static_cast<std::size_t>(max_block) * c.nspace);
    adjoint.reset();

    const std::size_t nrec = c.receiver_count(shot);
    const std::size_t rec_begin = c.receiver_begin(shot);
    auto inject = [&](int time_index, double* field) {
        const double* residual_row = residual.data() + static_cast<std::size_t>(time_index) * nrec;
        // Keep the original np.add.at semantics even if a diagnostic acquisition
        // contains duplicate receiver indices.  The loop is small and runs once
        // per time step, so serial execution also avoids OpenMP launch overhead.
        for (std::size_t ir = 0; ir < nrec; ++ir) {
            const std::size_t global = rec_begin + ir;
            const std::size_t id = static_cast<std::size_t>(c.receiver_id[global]);
            field[id] += -c.dt * residual_row[ir];
        }
    };
    inject(c.nt - 1, adjoint.adj_current.data());

    for (int checkpoint_index = checkpoints.count - 1; checkpoint_index >= 0; --checkpoint_index) {
        const int start = checkpoint_index * c.checkpoint_interval;
        const int stop = std::min(start + c.checkpoint_interval, c.nt);
        const int block_length = stop - start;
        checkpoints.load(checkpoint_index, forward_workspace);
        for (int local = 0; local < block_length; ++local) {
            const int it = start + local;
            forward_step(
                c, model, gx_effective, gz_effective, shot, it, forward_workspace
            );
            DerivativeType* px_destination = px_block.data() + static_cast<std::size_t>(local) * c.nspace;
            DerivativeType* pz_destination = pz_block.data() + static_cast<std::size_t>(local) * c.nspace;
#pragma omp parallel for schedule(static)
            for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
                const std::size_t id = static_cast<std::size_t>(id_signed);
                px_destination[id] = static_cast<DerivativeType>(forward_workspace.px[id]);
                pz_destination[id] = static_cast<DerivativeType>(forward_workspace.pz[id]);
            }
        }
        for (int it = stop - 1; it >= start; --it) {
            const int local = it - start;
            reverse_step(c, model, gx_effective, gz_effective, adjoint);
            const DerivativeType* px_source = px_block.data() + static_cast<std::size_t>(local) * c.nspace;
            const DerivativeType* pz_source = pz_block.data() + static_cast<std::size_t>(local) * c.nspace;
#pragma omp parallel for schedule(static)
            for (std::int64_t id_signed = 0; id_signed < static_cast<std::int64_t>(c.nspace); ++id_signed) {
                const std::size_t id = static_cast<std::size_t>(id_signed);
                aggregate_gradient_x[id] += -2.0 * adjoint.adj_spatial[id] *
                                            static_cast<double>(px_source[id]);
                aggregate_gradient_z[id] += -2.0 * adjoint.adj_spatial[id] *
                                            static_cast<double>(pz_source[id]);
            }
            if (it > 0) {
                std::swap(adjoint.adj_current, adjoint.adj_previous_out);
                std::swap(adjoint.adj_next, adjoint.adj_current_out);
                inject(it - 1, adjoint.adj_current.data());
            }
        }
    }
}

void gradient_from_checkpoints(
    const CaseData& c,
    const ModelData& model,
    const double* gx_effective,
    const double* gz_effective,
    int shot,
    const std::vector<double>& residual,
    const CheckpointStore& checkpoints,
    ForwardWorkspace& forward_workspace,
    AdjointWorkspace& adjoint,
    double* aggregate_gradient_x,
    double* aggregate_gradient_z
) {
    if (c.derivative_float_bytes == 4) {
        gradient_from_checkpoints_typed<float>(
            c, model, gx_effective, gz_effective, shot, residual, checkpoints,
            forward_workspace,
            adjoint, aggregate_gradient_x, aggregate_gradient_z
        );
    } else {
        gradient_from_checkpoints_typed<double>(
            c, model, gx_effective, gz_effective, shot, residual, checkpoints,
            forward_workspace,
            adjoint, aggregate_gradient_x, aggregate_gradient_z
        );
    }
}

std::vector<double> load_observed_shot(const CaseData& c, int shot) {
    const std::size_t count = static_cast<std::size_t>(c.nt) * c.receiver_count(shot);
    std::ostringstream filename;
    filename << "shot_" << std::setw(4) << std::setfill('0') << shot << ".f64";
    return read_raw<double>(c.root / "observed" / filename.str(), count);
}

std::vector<double> load_data_weight_shot(const CaseData& c, int shot) {
    const std::size_t count = static_cast<std::size_t>(c.nt) * c.receiver_count(shot);
    std::ostringstream filename;
    filename << "shot_" << std::setw(4) << std::setfill('0') << shot << ".f64";
    auto weights = read_raw<double>(
        c.root / "static" / "data_weights" / filename.str(), count
    );
    for (const double weight : weights) {
        if (!std::isfinite(weight) || weight < -1.0e-12 || weight > 1.0 + 1.0e-12) {
            throw std::runtime_error("data weight file contains values outside [0,1]");
        }
    }
    return weights;
}

void generate_observed(const CaseData& c, const MpiContext& mpi) {
    const fs::path observed_dir = c.root / "observed";
    if (mpi.rank == 0) {
        fs::create_directories(observed_dir);
        std::error_code error;
        fs::remove(observed_dir / "COMPLETE", error);
    }
    mpi.barrier();

    ForwardWorkspace workspace(c.nspace);
    EffectiveGradients effective(
        c.true_model, c.true_rx.data(), c.true_rz.data(), c.nspace
    );
    const auto start_all = std::chrono::steady_clock::now();
    for (int shot = mpi.rank; shot < c.nshots; shot += mpi.size) {
        const auto start = std::chrono::steady_clock::now();
        auto data = forward_shot(
            c, c.true_model, effective.gx.data(), effective.gz.data(), shot,
            workspace, nullptr
        );
        std::ostringstream filename;
        filename << "shot_" << std::setw(4) << std::setfill('0') << shot << ".f64";
        write_raw_atomic(observed_dir / filename.str(), data.data(), data.size());
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start
        ).count();
        std::cout << "[rank " << mpi.rank << "] observed shot " << (shot + 1)
                  << "/" << c.nshots << " receivers=" << c.receiver_count(shot)
                  << " elapsed=" << std::fixed << std::setprecision(3) << elapsed << " s\n"
                  << std::flush;
    }
    mpi.barrier();
    if (mpi.rank == 0) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_all
        ).count();
        std::ostringstream complete;
        complete << "signature=" << read_meta(c.root / "case.meta").at("signature") << "\n"
                 << "wall_seconds=" << std::setprecision(17) << elapsed << "\n";
        write_text_atomic(observed_dir / "COMPLETE", complete.str());
        std::cout << "[observed complete] wall_seconds=" << elapsed << "\n" << std::flush;
    }
}

fwii::VzWindow vz_window(const CaseData& c,int shot,bool enabled) {
    fwii::VzWindow w;
    if (!enabled) return w;
    // Physical top-left of the frozen sigma30 Vp (edge-extended); same reference used by the shot-31 preview.
    constexpr double vref=4391.234114493153, radius=112.5, delay=.175, f=15.;
    const double pi=std::acos(-1.);
    const int n=std::lround(.5/c.dt);
    if (n<1 || n>=c.nt) throw std::runtime_error("0.5 s end taper does not fit");
    for(int i=0;i<=n;++i) w.tail.push_back(.5*(1.+std::cos(pi*i/n)));
    for(std::size_t j=0;j<c.receiver_count(shot);++j) {
        const auto k=c.receiver_offsets[shot]+j;
        const double r=std::hypot((c.receiver_ix[k]-c.source_ix[shot])*c.dx,(c.receiver_iz[k]-c.source_iz[shot])*c.dz);
        if(r>=radius) continue;
        const double s=.5*(1.+std::cos(pi*r/radius)), t0=delay+r/vref;
        std::vector<double> values;
        for(int i=0;i<c.nt && i*c.dt<t0+2./f;++i) {
            const double phase=std::clamp((i*c.dt-t0)*f-1.,0.,1.);
            values.push_back(1.-s*.5*(1.+std::cos(pi*phase)));
        }
        w.early.emplace_back(static_cast<int>(j),std::move(values));
    }
    return w;
}

class SurveyTimeFilter {
    const CaseData& c_;
    bool vz_,fs_;
    const fs::path trace_dir_;
    static fwii::GaussianResponse gaussian_response(const CaseData& c, bool fs) {
        if (c.observed_response != fwii::GaussianResponse::None) return c.observed_response;
        return fs ? fwii::GaussianResponse::FreeSurface : fwii::GaussianResponse::AbsorbingTop;
    }
    fwii::TemporalLowpass plain_;
    std::unique_ptr<fwii::BroadKernels> broad_;
public:
    SurveyTimeFilter(const CaseData& c,const Arguments& args,bool fs)
        : c_(c),vz_(args.vz_six),fs_(fs),trace_dir_(args.trace_energies ? args.output_dir : fs::path{}),
          plain_(c.nt,c.dt,args.time_filter_enabled,
          args.time_filter_pass_hz,args.time_filter_stop_hz,args.vz_six,
          (args.matched_gaussian || args.gaussian_lowpass) ? gaussian_response(c,fs)
                                : fwii::GaussianResponse::None, args.gaussian_lowpass, args.butterworth_hz) {
        if(args.matched_broad) broad_=std::make_unique<fwii::BroadKernels>(c.nt,c.dt,fs);
    }
    bool enabled() const { return broad_ || plain_.enabled(); }
    std::string json() const {
        if(!broad_) return plain_.json();
        return std::string(R"({"kind":"shot3_broad_shape_v1","reference_nfft":24010,"self_adjoint":false,"boundary":")")
               +(fs_?"FS":"AB")+R"("})";
    }
    fwii::TemporalMisfit misfit(int shot,std::vector<double>& syn,std::vector<double>& obs,
                                const std::vector<double>& weights) const {
        const int nr=c_.receiver_count(shot);
        if (!trace_dir_.empty()) {
            std::vector<double> energies;
            const auto stats = fwii::filtered_temporal_misfit(plain_,syn,obs,weights,nr,{},&energies);
            std::ostringstream name;
            name << "trace_energy_" << std::setw(4) << std::setfill('0') << shot << ".f64";
            write_raw_atomic(trace_dir_ / name.str(), energies.data(), energies.size());
            return stats;
        }
        if(!broad_) return fwii::filtered_temporal_misfit(plain_,syn,obs,weights,nr,vz_window(c_,shot,vz_));
        std::vector<double> offsets(nr);
        for(int j=0;j<nr;++j) offsets[j]=(c_.receiver_ix[c_.receiver_offsets[shot]+j]-c_.source_ix[shot])*c_.dx;
        return fwii::filtered_temporal_misfit(fwii::BroadShot(*broad_,offsets),syn,obs,weights,nr);
    }
};

void evaluate_case(const CaseData& c, const Arguments& args, const MpiContext& mpi) {
    const auto start_all = std::chrono::steady_clock::now();
    const SurveyTimeFilter time_filter(c,args,true);
    const auto mx = read_raw<double>(args.rx_path, c.nspace);
    const auto mz = read_raw<double>(args.rz_path, c.nspace);
    EffectiveGradients effective(c.inv_model, mx.data(), mz.data(), c.nspace);
    Buffer<double> local_gradient_x(c.nspace);
    Buffer<double> local_gradient_z(c.nspace);
    parallel_fill(local_gradient_x.data(), c.nspace, 0.0);
    parallel_fill(local_gradient_z.data(), c.nspace, 0.0);
    ForwardWorkspace forward_workspace(c.nspace);
    AdjointWorkspace adjoint(c.nspace);
    CheckpointStore checkpoints(c.nspace, c.checkpoint_interval, c.nt);

    double local_objective = 0.0;
    double local_residual_norm = 0.0;
    double local_data_norm = 0.0;
    double local_weight_squared_sum = 0.0;
    double local_shot_seconds = 0.0;
    double local_raw_objective = 0.0, local_raw_data_norm = 0.0;
    double local_raw_unweighted_objective = 0.0, local_raw_unweighted_data_norm = 0.0;

    for (int shot = mpi.rank; shot < c.nshots; shot += mpi.size) {
        const auto shot_start = std::chrono::steady_clock::now();
        // Reuse the synthetic buffer for the residual to avoid allocating a
        // third nt-by-nreceiver array for every shot.
        auto residual = forward_shot(
            c, c.inv_model, effective.gx.data(), effective.gz.data(), shot,
            forward_workspace, &checkpoints
        );
        auto observed = load_observed_shot(c, shot);
        std::vector<double> data_weights;
        if (c.has_data_weights) {
            data_weights = load_data_weight_shot(c, shot);
        }
        if (residual.size() != observed.size()) {
            throw std::runtime_error("synthetic and observed sizes differ");
        }
        double residual_sum = 0.0;
        double data_sum = 0.0;
        double weight_squared_sum = 0.0;
        if (time_filter.enabled()) {
            const auto stats = time_filter.misfit(shot,residual,observed,data_weights);
            local_objective += stats.objective;
            local_residual_norm += 2.0 * stats.objective;
            local_data_norm += stats.data_norm;
            local_weight_squared_sum += stats.weight_squared_sum;
            local_raw_objective += stats.raw_objective;
            local_raw_data_norm += stats.raw_data_norm;
            local_raw_unweighted_objective += stats.raw_unweighted_objective;
            local_raw_unweighted_data_norm += stats.raw_unweighted_data_norm;
        } else {
            // Keep the legacy accumulation/order and adjoint source unchanged.
            double unweighted_residual_sum = 0.0, unweighted_data_sum = 0.0;
            for (std::size_t i = 0; i < residual.size(); ++i) {
                const double observed_value = observed[i];
                const double synthetic_value = residual[i];
                const double raw_residual = observed_value - synthetic_value;
                const double weight = c.has_data_weights ? data_weights[i] : 1.0;
                const double weight_squared = weight * weight;
                residual[i] = weight_squared * raw_residual;
                residual_sum += weight_squared * raw_residual * raw_residual;
                data_sum += weight_squared * observed_value * observed_value;
                weight_squared_sum += weight_squared;
                unweighted_residual_sum += raw_residual * raw_residual;
                unweighted_data_sum += observed_value * observed_value;
            }
            const double shot_residual = c.dt * residual_sum;
            local_objective += 0.5 * shot_residual;
            local_residual_norm += shot_residual;
            local_data_norm += c.dt * data_sum;
            local_weight_squared_sum += weight_squared_sum;
            local_raw_unweighted_objective += 0.5 * c.dt * unweighted_residual_sum;
            local_raw_unweighted_data_norm += c.dt * unweighted_data_sum;
        }
        gradient_from_checkpoints(
            c, c.inv_model, effective.gx.data(), effective.gz.data(), shot,
            residual, checkpoints, forward_workspace, adjoint,
            local_gradient_x.data(), local_gradient_z.data()
        );
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - shot_start
        ).count();
        local_shot_seconds += elapsed;
        std::cout << "[rank " << mpi.rank << "] evaluated shot " << (shot + 1)
                  << "/" << c.nshots << " receivers=" << c.receiver_count(shot)
                  << " elapsed=" << std::fixed << std::setprecision(3) << elapsed << " s\n"
                  << std::flush;
    }

    const double objective = mpi.reduce_sum(local_objective);
    const double residual_norm = mpi.reduce_sum(local_residual_norm);
    const double data_norm = mpi.reduce_sum(local_data_norm);
    const double raw_objective = time_filter.enabled() ? mpi.reduce_sum(local_raw_objective) : objective;
    const double raw_data_norm = time_filter.enabled() ? mpi.reduce_sum(local_raw_data_norm) : data_norm;
    const double raw_unweighted_objective = mpi.reduce_sum(local_raw_unweighted_objective);
    const double raw_unweighted_data_norm = mpi.reduce_sum(local_raw_unweighted_data_norm);
    const double weight_squared_sum = mpi.reduce_sum(local_weight_squared_sum);
    const double max_rank_shot_seconds = mpi.reduce_max(local_shot_seconds);

    Buffer<double> global_gradient_x;
    Buffer<double> global_gradient_z;
    if (mpi.rank == 0) {
        global_gradient_x.allocate(c.nspace);
        global_gradient_z.allocate(c.nspace);
    }
    mpi.reduce_sum_array(
        local_gradient_x.data(), mpi.rank == 0 ? global_gradient_x.data() : nullptr, c.nspace
    );
    mpi.reduce_sum_array(
        local_gradient_z.data(), mpi.rank == 0 ? global_gradient_z.data() : nullptr, c.nspace
    );

    if (mpi.rank == 0) {
        fs::create_directories(args.output_dir);
        write_raw_atomic(args.output_dir / "grad_rx.f64", global_gradient_x.data(), c.nspace);
        write_raw_atomic(args.output_dir / "grad_rz.f64", global_gradient_z.data(), c.nspace);
        const double wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_all
        ).count();
        double gradient_max_abs = 0.0;
        for (std::size_t i = 0; i < c.nspace; ++i) {
            gradient_max_abs = std::max(gradient_max_abs, std::abs(global_gradient_x[i]));
            gradient_max_abs = std::max(gradient_max_abs, std::abs(global_gradient_z[i]));
        }
        std::ostringstream json;
        json << std::setprecision(17)
             << "{\n"
             << "  \"objective\": " << objective << ",\n"
             << "  \"residual_norm\": " << residual_norm << ",\n"
             << "  \"data_norm\": " << data_norm << ",\n"
             << "  \"raw_objective\": " << raw_objective << ",\n"
             << "  \"raw_data_norm\": " << raw_data_norm << ",\n"
             << "  \"raw_unweighted_objective\": " << raw_unweighted_objective << ",\n"
             << "  \"raw_unweighted_data_norm\": " << raw_unweighted_data_norm << ",\n"
             << "  \"time_filter\": " << time_filter.json() << ",\n"
             << "  \"gradient_max_abs\": " << gradient_max_abs << ",\n"
             << "  \"wall_seconds\": " << wall_seconds << ",\n"
             << "  \"max_rank_accumulated_shot_seconds\": " << max_rank_shot_seconds << ",\n"
             << "  \"inversion_data_mode\": \"" << c.inversion_data_mode << "\",\n"
             << "  \"data_weight_mode\": \"" << (c.has_data_weights ? "provided" : "none") << "\",\n"
             << "  \"data_weight_squared_sum\": " << weight_squared_sum << ",\n"
             << "  \"mpi_ranks\": " << mpi.size << ",\n"
             << "  \"omp_threads\": " << omp_get_max_threads() << ",\n"
             << "  \"nshots\": " << c.nshots << ",\n"
             << "  \"checkpoint_interval\": " << c.checkpoint_interval << ",\n"
             << "  \"derivative_float_bytes\": " << c.derivative_float_bytes << "\n"
             << "}\n";
        write_text_atomic(args.output_dir / "stats.json", json.str());
        write_text_atomic(args.output_dir / "COMPLETE", "ok\n");
        std::cout << "[evaluation complete] objective=" << std::setprecision(12) << objective
                  << " wall_seconds=" << wall_seconds << "\n" << std::flush;
    }
}

void forward_one_shot(const CaseData& c, const Arguments& args, const MpiContext& mpi) {
    if (args.shot < 0 || args.shot >= c.nshots) {
        throw std::runtime_error("forward-shot index is outside [0,nshots)");
    }
    if (mpi.rank == 0) {
        const auto mx = read_raw<double>(args.rx_path, c.nspace);
        const auto mz = read_raw<double>(args.rz_path, c.nspace);
        EffectiveGradients effective(c.inv_model, mx.data(), mz.data(), c.nspace);
        ForwardWorkspace workspace(c.nspace);
        auto data = forward_shot(
            c, c.inv_model, effective.gx.data(), effective.gz.data(), args.shot,
            workspace, nullptr
        );
        write_raw_atomic(args.output_file, data.data(), data.size());
    }
    mpi.barrier();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        MpiContext mpi(argc, argv);
        try {
            const Arguments args = parse_arguments(argc, argv);
            omp_set_dynamic(0);
            const auto load_start = std::chrono::steady_clock::now();
            CaseData case_data(args.case_dir, args.mode);
            const double load_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - load_start
            ).count();
            if (mpi.rank == 0) {
                std::cout << "[backend] mode=" << args.mode
                          << " grid=" << case_data.nz << "x" << case_data.nx
                          << " nt=" << case_data.nt
                          << " shots=" << case_data.nshots
                          << " MPI=" << mpi.size
                          << " OpenMP=" << omp_get_max_threads()
                          << " inversion_data_mode=" << case_data.inversion_data_mode
                          << " load_seconds=" << std::fixed << std::setprecision(3)
                          << load_seconds << "\n" << std::flush;
            }
            if (args.mode == "generate-observed") {
                generate_observed(case_data, mpi);
            } else if (args.mode == "evaluate") {
                evaluate_case(case_data, args, mpi);
            } else if (args.mode == "forward-shot") {
                forward_one_shot(case_data, args, mpi);
            } else {
                throw std::runtime_error("unreachable mode");
            }
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "[fwii_hybrid_backend rank " << mpi.rank
                      << " error] " << error.what() << "\n" << std::flush;
            mpi.abort_all(1);
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "[fwii_hybrid_backend initialization error] "
                  << error.what() << "\n";
        return 1;
    }
}

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Config {
  int m = 256;
  int k = 256;
  int n = 256;
  int seed = 0;
  float value_range = 1.0f;
  int workspace_mb = 64;
  bool verify = true;
  int verify_samples = 4096;
  bool fast_accum = false;
  bool show_values = true;
  std::string a_file;
  std::string b_file;
  std::string d_file;
};

const char* cublas_status_name(cublasStatus_t status) {
  switch (status) {
    case CUBLAS_STATUS_SUCCESS:
      return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED:
      return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED:
      return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE:
      return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH:
      return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR:
      return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED:
      return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR:
      return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED:
      return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR:
      return "CUBLAS_STATUS_LICENSE_ERROR";
    default:
      return "CUBLAS_STATUS_UNKNOWN";
  }
}

[[noreturn]] void fail_cuda(cudaError_t status, const char* expr, const char* file,
                            int line) {
  std::ostringstream out;
  out << file << ":" << line << ": CUDA call failed: " << expr << ": "
      << cudaGetErrorString(status);
  throw std::runtime_error(out.str());
}

[[noreturn]] void fail_cublas(cublasStatus_t status, const char* expr,
                              const char* file, int line) {
  std::ostringstream out;
  out << file << ":" << line << ": cuBLASLt call failed: " << expr << ": "
      << cublas_status_name(status);
  throw std::runtime_error(out.str());
}

#define CHECK_CUDA(expr)                                             \
  do {                                                               \
    cudaError_t status_ = (expr);                                    \
    if (status_ != cudaSuccess) fail_cuda(status_, #expr, __FILE__, __LINE__); \
  } while (0)

#define CHECK_CUBLAS(expr)                                           \
  do {                                                               \
    cublasStatus_t status_ = (expr);                                 \
    if (status_ != CUBLAS_STATUS_SUCCESS)                            \
      fail_cublas(status_, #expr, __FILE__, __LINE__);               \
  } while (0)

struct DeviceBuffer {
  void* ptr = nullptr;

  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t bytes) {
    if (bytes > 0) {
      CHECK_CUDA(cudaMalloc(&ptr, bytes));
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) cudaFree(ptr);
  }
};

struct LtHandle {
  cublasLtHandle_t handle = nullptr;
  LtHandle() { CHECK_CUBLAS(cublasLtCreate(&handle)); }
  LtHandle(const LtHandle&) = delete;
  LtHandle& operator=(const LtHandle&) = delete;
  ~LtHandle() {
    if (handle != nullptr) cublasLtDestroy(handle);
  }
};

struct MatmulDesc {
  cublasLtMatmulDesc_t desc = nullptr;
  MatmulDesc(cublasComputeType_t compute_type, cudaDataType_t scale_type) {
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, compute_type, scale_type));
  }
  MatmulDesc(const MatmulDesc&) = delete;
  MatmulDesc& operator=(const MatmulDesc&) = delete;
  ~MatmulDesc() {
    if (desc != nullptr) cublasLtMatmulDescDestroy(desc);
  }
};

struct MatrixLayout {
  cublasLtMatrixLayout_t layout = nullptr;
  MatrixLayout(cudaDataType_t type, uint64_t rows, uint64_t cols, int64_t ld) {
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layout, type, rows, cols, ld));
  }
  MatrixLayout(const MatrixLayout&) = delete;
  MatrixLayout& operator=(const MatrixLayout&) = delete;
  ~MatrixLayout() {
    if (layout != nullptr) cublasLtMatrixLayoutDestroy(layout);
  }
};

struct Preference {
  cublasLtMatmulPreference_t pref = nullptr;
  explicit Preference(size_t max_workspace_bytes) {
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace_bytes,
        sizeof(max_workspace_bytes)));
  }
  Preference(const Preference&) = delete;
  Preference& operator=(const Preference&) = delete;
  ~Preference() {
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
  }
};

struct Stream {
  cudaStream_t stream = nullptr;
  Stream() { CHECK_CUDA(cudaStreamCreate(&stream)); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  ~Stream() {
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
};

uint8_t encode_fp8(float value) {
  __nv_fp8_e4m3 fp(value);
  return fp.__x;
}

float decode_fp8(uint8_t code) {
  __nv_fp8_e4m3 fp;
  fp.__x = code;
  return static_cast<float>(fp);
}

std::vector<uint8_t> make_fp8_matrix(int rows, int cols, float value_range,
                                     std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-value_range, value_range);
  std::vector<uint8_t> matrix(static_cast<size_t>(rows) * cols);
  for (uint8_t& code : matrix) {
    code = encode_fp8(dist(rng));
  }
  return matrix;
}

std::vector<uint8_t> read_u8_file(const std::string& path, size_t expected_bytes,
                                  const char* label) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error(std::string("failed to open ") + label + " file: " + path);
  }

  const std::streampos end = input.tellg();
  if (end < 0) {
    throw std::runtime_error(std::string("failed to stat ") + label + " file: " + path);
  }
  const size_t actual_bytes = static_cast<size_t>(end);
  if (actual_bytes != expected_bytes) {
    std::ostringstream out;
    out << label << " file has " << actual_bytes << " bytes, expected "
        << expected_bytes << ": " << path;
    throw std::runtime_error(out.str());
  }

  std::vector<uint8_t> data(expected_bytes);
  input.seekg(0);
  if (expected_bytes > 0) {
    input.read(reinterpret_cast<char*>(data.data()),
               static_cast<std::streamsize>(expected_bytes));
  }
  if (!input) {
    throw std::runtime_error(std::string("failed to read ") + label + " file: " + path);
  }
  return data;
}

void write_f32_file(const std::string& path, const std::vector<float>& values) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to open D output file: " + path);
  }
  if (!values.empty()) {
    output.write(reinterpret_cast<const char*>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
  }
  if (!output) {
    throw std::runtime_error("failed to write D output file: " + path);
  }
}

std::vector<uint8_t> row_major_to_col_major_u8(const std::vector<uint8_t>& matrix,
                                               int rows, int cols) {
  std::vector<uint8_t> converted(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      converted[static_cast<size_t>(c) * rows + r] =
          matrix[static_cast<size_t>(r) * cols + c];
    }
  }
  return converted;
}

std::vector<float> col_major_to_row_major_f32(const std::vector<float>& matrix,
                                              int rows, int cols) {
  std::vector<float> converted(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      converted[static_cast<size_t>(r) * cols + c] =
          matrix[static_cast<size_t>(c) * rows + r];
    }
  }
  return converted;
}

void parse_shape(const std::string& text, int& m, int& k, int& n) {
  std::string cleaned;
  cleaned.reserve(text.size());
  for (char ch : text) {
    if (ch != ' ') cleaned.push_back(static_cast<char>(std::tolower(ch)));
  }
  std::replace(cleaned.begin(), cleaned.end(), ',', 'x');

  std::vector<int> dims;
  std::stringstream stream(cleaned);
  std::string item;
  while (std::getline(stream, item, 'x')) {
    if (item.empty()) throw std::invalid_argument("shape has an empty dimension");
    dims.push_back(std::stoi(item));
  }
  if (dims.size() != 3 || dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0) {
    throw std::invalid_argument("shape must be MxKxN with positive dimensions");
  }
  m = dims[0];
  k = dims[1];
  n = dims[2];
}

Config parse_args(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + name);
      }
      return argv[++i];
    };

    if (arg == "--shape") {
      parse_shape(require_value("--shape"), cfg.m, cfg.k, cfg.n);
    } else if (arg == "--seed") {
      cfg.seed = std::stoi(require_value("--seed"));
    } else if (arg == "--range") {
      cfg.value_range = std::stof(require_value("--range"));
    } else if (arg == "--workspace-mb") {
      cfg.workspace_mb = std::stoi(require_value("--workspace-mb"));
    } else if (arg == "--verify-samples") {
      cfg.verify_samples = std::stoi(require_value("--verify-samples"));
    } else if (arg == "--verify") {
      cfg.verify = true;
    } else if (arg == "--no-verify") {
      cfg.verify = false;
    } else if (arg == "--fast-accum") {
      cfg.fast_accum = true;
    } else if (arg == "--no-values") {
      cfg.show_values = false;
    } else if (arg == "--a-file") {
      cfg.a_file = require_value("--a-file");
    } else if (arg == "--b-file") {
      cfg.b_file = require_value("--b-file");
    } else if (arg == "--d-file") {
      cfg.d_file = require_value("--d-file");
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }

  if (cfg.value_range <= 0.0f) throw std::invalid_argument("--range must be positive");
  if (cfg.workspace_mb < 0) {
    throw std::invalid_argument("--workspace-mb must be non-negative");
  }
  if (cfg.verify_samples <= 0) {
    throw std::invalid_argument("--verify-samples must be positive");
  }
  return cfg;
}

void print_bytes_matrix(const char* title, const std::vector<uint8_t>& data,
                        int rows, int cols, int limit) {
  const int shown_rows = std::min(rows, limit);
  const int shown_cols = std::min(cols, limit);
  std::cout << title << " FP8 bytes, top-left " << shown_rows << "x"
            << shown_cols << ":\n";
  for (int r = 0; r < shown_rows; ++r) {
    std::cout << "  ";
    for (int c = 0; c < shown_cols; ++c) {
      const uint8_t code = data[static_cast<size_t>(r) * cols + c];
      std::cout << "0x" << std::hex << std::setw(2) << std::setfill('0')
                << static_cast<int>(code) << std::dec << std::setfill(' ');
      if (c + 1 != shown_cols) std::cout << " ";
    }
    std::cout << "\n";
  }
}

void print_float_matrix(const char* title, const std::vector<float>& data,
                        int rows, int cols, int limit) {
  const int shown_rows = std::min(rows, limit);
  const int shown_cols = std::min(cols, limit);
  std::cout << title << " FP32 values, top-left " << shown_rows << "x"
            << shown_cols << ":\n";
  for (int r = 0; r < shown_rows; ++r) {
    std::cout << "  ";
    for (int c = 0; c < shown_cols; ++c) {
      std::cout << std::setw(12)
                << data[static_cast<size_t>(r) * cols + c];
      if (c + 1 != shown_cols) std::cout << " ";
    }
    std::cout << "\n";
  }
}

float reference_element(const std::vector<uint8_t>& a,
                        const std::vector<uint8_t>& b, int row, int col,
                        const Config& cfg) {
  float sum = 0.0f;
  for (int inner = 0; inner < cfg.k; ++inner) {
    const float av =
        decode_fp8(a[static_cast<size_t>(row) * cfg.k + inner]);
    const float bv =
        decode_fp8(b[static_cast<size_t>(inner) * cfg.n + col]);
    sum += av * bv;
  }
  return sum;
}

void verify_result(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                   const std::vector<float>& d, const Config& cfg) {
  const uint64_t ops =
      static_cast<uint64_t>(cfg.m) * static_cast<uint64_t>(cfg.n) *
      static_cast<uint64_t>(cfg.k);
  const uint64_t full_reference_limit = 200000000ULL;
  const int total_outputs = cfg.m * cfg.n;
  const bool full = ops <= full_reference_limit ||
                    cfg.verify_samples >= total_outputs;
  const int checks = full ? total_outputs : std::min(cfg.verify_samples, total_outputs);

  std::vector<int> indices;
  indices.reserve(checks);
  if (full) {
    for (int idx = 0; idx < total_outputs; ++idx) indices.push_back(idx);
  } else {
    std::mt19937 rng(static_cast<uint32_t>(cfg.seed) ^ 0x5eed1234U);
    std::uniform_int_distribution<int> dist(0, total_outputs - 1);
    for (int i = 0; i < checks; ++i) indices.push_back(dist(rng));
  }

  double max_abs = 0.0;
  double max_rel = 0.0;
  double sum_sq = 0.0;
  double max_ref = 0.0;

  for (int idx : indices) {
    const int row = idx / cfg.n;
    const int col = idx % cfg.n;
    const float ref = reference_element(a, b, row, col, cfg);
    const float got = d[idx];
    const double abs_err = std::abs(static_cast<double>(got) - ref);
    const double denom = std::max(1.0, std::abs(static_cast<double>(ref)));
    max_abs = std::max(max_abs, abs_err);
    max_rel = std::max(max_rel, abs_err / denom);
    sum_sq += abs_err * abs_err;
    max_ref = std::max(max_ref, std::abs(static_cast<double>(ref)));
  }

  const double rmse = std::sqrt(sum_sq / std::max(1, checks));
  std::cout << "verification: mode=" << (full ? "full" : "sampled")
            << " checked=" << checks << " max_abs_diff=" << max_abs
            << " max_rel_diff=" << max_rel << " rmse=" << rmse
            << " max_abs_ref=" << max_ref << "\n";

  if (!std::isfinite(max_abs) || !std::isfinite(max_rel)) {
    throw std::runtime_error("verification found a non-finite error");
  }
}

std::string impl_flags_string(uint64_t flags) {
  std::vector<std::string> labels;
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK) != 0) {
    labels.push_back("tensor_op");
  }
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) != 0) {
    labels.push_back("accum_32f");
  }
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3) != 0) {
    labels.push_back("input_8f_e4m3");
  }
  if (labels.empty()) return "none";

  std::ostringstream out;
  for (size_t i = 0; i < labels.size(); ++i) {
    if (i != 0) out << ",";
    out << labels[i];
  }
  return out.str();
}

void run_gemm(const Config& cfg) {
  int device = 0;
  CHECK_CUDA(cudaGetDevice(&device));
  cudaDeviceProp props{};
  CHECK_CUDA(cudaGetDeviceProperties(&props, device));
  if (props.major < 9) {
    throw std::runtime_error("hardware FP8 GEMM requires an NVIDIA GPU with compute capability 9.0 or newer");
  }
  if (cfg.m % 16 != 0 || cfg.k % 16 != 0 || cfg.n % 16 != 0) {
    throw std::runtime_error("cuBLASLt FP8 Tensor Core GEMM requires M, K, and N to be multiples of 16 in this demo");
  }

  std::mt19937 rng(static_cast<uint32_t>(cfg.seed));
  const size_t a_bytes = static_cast<size_t>(cfg.m) * cfg.k;
  const size_t b_bytes = static_cast<size_t>(cfg.k) * cfg.n;
  const std::vector<uint8_t> h_a = cfg.a_file.empty()
      ? make_fp8_matrix(cfg.m, cfg.k, cfg.value_range, rng)
      : read_u8_file(cfg.a_file, a_bytes, "A");
  const std::vector<uint8_t> h_b = cfg.b_file.empty()
      ? make_fp8_matrix(cfg.k, cfg.n, cfg.value_range, rng)
      : read_u8_file(cfg.b_file, b_bytes, "B");
  const std::vector<uint8_t> h_b_col_major =
      row_major_to_col_major_u8(h_b, cfg.k, cfg.n);
  std::vector<float> h_d_col_major(static_cast<size_t>(cfg.m) * cfg.n, 0.0f);

  DeviceBuffer d_a(h_a.size());
  DeviceBuffer d_b(h_b_col_major.size());
  DeviceBuffer d_out(h_d_col_major.size() * sizeof(float));
  CHECK_CUDA(cudaMemcpy(d_a.ptr, h_a.data(), h_a.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_b.ptr, h_b_col_major.data(), h_b_col_major.size(), cudaMemcpyHostToDevice));

  LtHandle lt;
  Stream stream;
  MatmulDesc op_desc(CUBLAS_COMPUTE_32F, CUDA_R_32F);
  // cuBLASLt FP8 kernels on Blackwell GeForce require TN: A is supplied as
  // KxM with TRANSA=T, B is supplied as KxN with TRANSB=N.
  cublasOperation_t op_t = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
  int8_t fast_accum = cfg.fast_accum ? 1 : 0;
  CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum,
      sizeof(fast_accum)));

  MatrixLayout a_desc(CUDA_R_8F_E4M3, cfg.k, cfg.m, cfg.k);
  MatrixLayout b_desc(CUDA_R_8F_E4M3, cfg.k, cfg.n, cfg.k);
  MatrixLayout c_desc(CUDA_R_32F, cfg.m, cfg.n, cfg.m);
  MatrixLayout d_desc(CUDA_R_32F, cfg.m, cfg.n, cfg.m);

  const size_t max_workspace =
      static_cast<size_t>(cfg.workspace_mb) * 1024ULL * 1024ULL;
  Preference preference(max_workspace);
  constexpr int requested_algos = 32;
  cublasLtMatmulHeuristicResult_t heuristic[requested_algos]{};
  int returned_algos = 0;
  CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
      lt.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout,
      d_desc.layout, preference.pref, requested_algos, heuristic,
      &returned_algos));

  int selected = -1;
  for (int i = 0; i < returned_algos; ++i) {
    if (heuristic[i].state == CUBLAS_STATUS_SUCCESS) {
      selected = i;
      break;
    }
  }
  if (selected < 0) {
    throw std::runtime_error("cuBLASLt did not return a supported FP8 GEMM algorithm for this shape/layout");
  }

  cublasLtMatmulAlgo_t algo = heuristic[selected].algo;
  const size_t workspace_size = heuristic[selected].workspaceSize;
  DeviceBuffer workspace(workspace_size);

  int algo_id = -1;
  size_t written = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(
          &algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
          &written) != CUBLAS_STATUS_SUCCESS) {
    algo_id = -1;
  }

  uint64_t impl_flags = 0;
  written = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(
          &algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &impl_flags,
          sizeof(impl_flags), &written) != CUBLAS_STATUS_SUCCESS) {
    impl_flags = 0;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto launch = [&]() {
    CHECK_CUBLAS(cublasLtMatmul(
        lt.handle, op_desc.desc, &alpha, d_a.ptr, a_desc.layout, d_b.ptr,
        b_desc.layout, &beta, d_out.ptr, c_desc.layout, d_out.ptr,
        d_desc.layout, &algo, workspace.ptr, workspace_size, stream.stream));
  };

  launch();
  CHECK_CUDA(cudaStreamSynchronize(stream.stream));

  CHECK_CUDA(cudaMemcpy(h_d_col_major.data(), d_out.ptr, h_d_col_major.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  const std::vector<float> h_d =
      col_major_to_row_major_f32(h_d_col_major, cfg.m, cfg.n);
  if (!cfg.d_file.empty()) {
    write_f32_file(cfg.d_file, h_d);
  }

  std::cout << "gpu: " << props.name << " compute_capability=" << props.major
            << "." << props.minor << "\n";
  std::cout << "gemm: D = A(fp8_e4m3) x B(fp8_e4m3) -> D(fp32), shape=" << cfg.m
            << "x" << cfg.k << "x" << cfg.n << "\n";
  std::cout << "cublasLt: algo_id=" << algo_id
            << " returned_algos=" << returned_algos
            << " workspace_bytes=" << workspace_size
            << " impl_flags=" << impl_flags_string(impl_flags)
            << " fast_accum=" << (cfg.fast_accum ? "on" : "off") << "\n";

  if (cfg.verify) {
    verify_result(h_a, h_b, h_d, cfg);
  }

  if (cfg.show_values) {
    constexpr int limit = 4;
    print_bytes_matrix("A", h_a, cfg.m, cfg.k, limit);
    print_bytes_matrix("B", h_b, cfg.k, cfg.n, limit);
    print_float_matrix("D", h_d, cfg.m, cfg.n, limit);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Config cfg = parse_args(argc, argv);
    run_gemm(cfg);
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "error: " << exc.what() << "\n";
    return 1;
  }
}

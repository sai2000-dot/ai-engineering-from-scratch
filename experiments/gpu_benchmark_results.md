# CPU vs GPU Performance Benchmark

## 1. Objective

Evaluate matrix multiplication performance across Apple M5 CPU, Apple M5 GPU (MPS), NVIDIA Tesla T4 (CUDA), and Google Colab CPU.

## 2. Experimental Environment

### Local Environment

- Hardware: Apple MacBook Air M5
- CPU: 10-core
- GPU: 10-core
- Unified memory: 24 GB
- Python: 3.12
- PyTorch: 2.15.0
- GPU backend: Metal Performance Shaders (MPS)

### Cloud Environment

- Platform: Google Colab
- GPU: NVIDIA Tesla T4
- PyTorch: 2.14.1+cu130
- GPU backend: CUDA

## 3. Methodology

- Operation: Matrix multiplication
- Matrix sizes: 100, 1000, 2000, and 4000
- Data type: FP32
- Warm-up runs: 3
- Measured runs: 5
- Timing function: time.perf_counter()
- GPU synchronization: Enabled
- Primary metric: Median execution time
- Secondary metric: Mean execution time
- Matrix allocation and input data transfer excluded from timing

## 4. Experimental Results

All execution times are measured in milliseconds.

### Median Execution Time

| Matrix Size | Apple CPU | Apple MPS | Colab CPU | NVIDIA CUDA |
|---|---:|---:|---:|---:|
| 100 | 0.0038 | 0.5648 | 0.0275 | 0.0351 |
| 1000 | 1.1106 | 1.6777 | 16.4254 | 0.8199 |
| 2000 | 7.2023 | 4.8273 | 242.7825 | 5.9174 |
| 4000 | 65.3315 | 36.3462 | 1351.9154 | 35.5697 |

### Mean Execution Time

| Matrix Size | Apple CPU | Apple MPS | Colab CPU | NVIDIA CUDA |
|---|---:|---:|---:|---:|
| 100 | 0.0039 | 0.5699 | 0.0279 | 0.0399 |
| 1000 | 1.1183 | 1.7423 | 18.2483 | 0.8179 |
| 2000 | 7.1982 | 4.8137 | 249.0734 | 5.9241 |
| 4000 | 66.0893 | 36.4905 | 1306.4508 | 35.6026 |

## 5. Key Findings

- CPUs outperformed their corresponding GPUs for the smallest tested matrix.
- Apple MPS achieved approximately 1.80x speedup over the Apple CPU at a matrix size of 4000.
- NVIDIA CUDA achieved approximately 38.01x speedup over the Colab CPU at a matrix size of 4000.
- Apple MPS recorded lower execution time than NVIDIA CUDA at a matrix size of 2000.
- Both GPUs demonstrated similar measured performance at a matrix size of 4000.
- GPU execution overhead is a possible contributing factor to slower performance on smaller workloads.

## 6. Limitations

- Only matrix multiplication was evaluated.
- Five measured runs may not capture performance variability adequately.
- Hardware and software environments differed.
- CPU thread counts were not explicitly controlled.
- Colab CPU specifications were not recorded.
- Temperature and power consumption were not monitored.
- Numerical accuracy across devices was not evaluated.
- Random seeds were not explicitly controlled.
- Results should not be generalized to all deep learning workloads.

## 7. Reproduction

Run locally:

`uv run python experiments/gpu_benchmark.py`

For CUDA testing, execute the same benchmark code in a Google Colab notebook with a GPU runtime enabled.

## 8. Conclusion

Computational performance depends on workload size, hardware architecture, software implementation, and execution overhead. GPU acceleration demonstrated advantages for larger matrix multiplication workloads in this experiment. Device selection should be based on empirical measurements rather than assumptions.
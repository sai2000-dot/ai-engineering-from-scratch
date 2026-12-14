# PyTorch MPS Memory Allocation Experiment

## 1. Objective

Investigate theoretical tensor memory requirements,
actual MPS tensor allocation, memory release, and
GPU driver memory caching.

## 2. Experimental Environment

- Hardware: Apple MacBook Air M5
- Unified memory: 24 GB
- Framework: PyTorch
- GPU backend: Apple MPS
- Python: 3.12
- Memory units: Decimal MB (1 MB = 1,000,000 bytes)

## 3. Experiment 1: Individual Tensor Memory

Tensor shape: 1000 x 1000
Data type: FP32
Number of elements: 1,000,000
Bytes per element: 4

Calculated tensor memory: 4 MB

## 4. Experiment 2: FP32 vs FP16

| Data Type | Tensor Shape | Calculated Memory |
|-----------|--------------|-------------------|
| FP32 | 1000 x 1000 | 4 MB |
| FP16 | 1000 x 1000 | 2 MB |

Memory savings: 50%

## 5. Experiment 3: Actual MPS Memory Allocation

Tensor shape: 5000 x 5000
Data type: FP32
Device: mps:0

Theoretical memory: 100 MB

| Measurement | Memory (MB) |
|-------------|-------------|
| Before allocation | 0.0 |
| After allocation | 100.663296 |
| Allocation increase | 100.663296 |
| After tensor deletion | 0.0 |
| Active memory released | 100.663296 |
| Driver memory before cache clearing | 1074.216960 |
| Driver memory after cache clearing | 0.475136 |
| Driver memory reduction | 1073.741824 |

## 6. Methodology

1. Measure initial active MPS tensor memory.
2. Create a 5000 x 5000 FP32 tensor on MPS.
3. Synchronize GPU operations.
4. Measure active tensor memory.
5. Delete the tensor and synchronize.
6. Measure remaining active tensor memory.
7. Measure driver-allocated memory.
8. Clear unused cached memory.
9. Measure driver-allocated memory again.

## 7. Key Findings

- FP16 requires 50% less tensor element storage
  than FP32 for tensors of identical shape.
- Actual MPS tensor allocation exceeded theoretical
  tensor size by approximately 0.663%.
- Deleting the tensor reduced active tensor
  memory to zero.
- Driver-allocated memory remained nonzero
  after tensor deletion.
- Clearing unused cached memory reduced driver
  allocation by approximately 99.956%.
- The observed driver memory reduction was
  exactly 1 GiB.

## 8. Limitations

- Experiments were conducted on one Apple M5 device.
- No repeated trials or statistical analysis
  were performed.
- Only a limited number of tensor shapes and
  data types were investigated.
- The exact cause of allocator rounding and
  memory pool reservation was not established.
- Driver memory does not represent total
  system-wide unified memory consumption.
- Results may differ across PyTorch versions,
  hardware, and operating systems.

## 9. Reproduction

Run the final MPS allocation experiment:

```bash
uv sync
uv run python experiments/memory_experiment.py
```

Experiments 1 and 2 were earlier versions of the
script. Their results are retained in this report.

## 10. Conclusion

Theoretical tensor size, active tensor memory,
and driver-allocated memory are distinct metrics.

Understanding these differences is essential
for efficient AI model execution, GPU memory
management, and diagnosing out-of-memory errors.
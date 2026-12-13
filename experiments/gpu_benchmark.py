import torch
import time
import statistics

torch.set_float32_matmul_precision("highest")

MATRIX_SIZES = [100, 1000, 2000, 4000]
WARMUP_RUNS = 3
MEASURED_RUNS = 5


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def benchmark(size, device):
    a = torch.rand(size, size, device=device, dtype=torch.float32)
    b = torch.rand(size, size, device=device, dtype=torch.float32)

    # Warm-up runs
    for _ in range(WARMUP_RUNS):
        result = a @ b

    synchronize(device)

    times = []

    # Measured runs
    for _ in range(MEASURED_RUNS):
        synchronize(device)

        start = time.perf_counter()

        result = a @ b

        synchronize(device)

        end = time.perf_counter()

        elapsed = (end - start) * 1000
        times.append(elapsed)

    mean_time = statistics.mean(times)
    median_time = statistics.median(times)

    return mean_time, median_time


devices = ["cpu"]

if torch.backends.mps.is_available():
    devices.append("mps")

if torch.cuda.is_available():
    devices.append("cuda")


print("PyTorch version:", torch.__version__)
print("Available devices:", devices)

for device in devices:
    print(f"\nDevice: {device.upper()}")

    for size in MATRIX_SIZES:
        mean, median = benchmark(size, device)

        print(
            f"Size: {size} x {size} | "
            f"Mean: {mean:.4f} ms | "
            f"Median: {median:.4f} ms"
        )
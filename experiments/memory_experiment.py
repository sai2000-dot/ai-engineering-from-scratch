import torch

# Measure memory before creating a tensor
before = torch.mps.current_allocated_memory()

# Create a tensor on the Apple GPU
x = torch.zeros(5000, 5000,
                dtype=torch.float32,
                device="mps")

# Wait for GPU operations to finish
torch.mps.synchronize()

# Measure memory after creating the tensor
after = torch.mps.current_allocated_memory()

# Calculate the difference
observed = after - before

# Display results
print("Device:", x.device)
print("Memory before:", before / 1_000_000, "MB")
print("Memory after:", after / 1_000_000, "MB")
print("Memory increase:", observed / 1_000_000, "MB")

# Delete the tensor
del x

# Wait for GPU operations to finish
torch.mps.synchronize()

# Measure memory after deletion
after_delete = torch.mps.current_allocated_memory()

# Calculate released tensor memory
released = after - after_delete

# Display results
print("\nAfter deleting tensor:")
print("Remaining tensor memory:",
      after_delete / 1_000_000, "MB")

print("Released tensor memory:",
      released / 1_000_000, "MB")


# Measure driver memory after tensor deletion
driver_before_clear = torch.mps.driver_allocated_memory()

print("\nBefore clearing cache:")
print("Driver memory:",
      driver_before_clear / 1_000_000, "MB")

# Release unused cached memory
torch.mps.empty_cache()

# Measure driver memory again
driver_after_clear = torch.mps.driver_allocated_memory()

# Calculate reduction in driver memory
cache_released = driver_before_clear - driver_after_clear

print("\nAfter clearing cache:")
print("Driver memory:",
      driver_after_clear / 1_000_000, "MB")

print("Driver memory reduction:",
      cache_released / 1_000_000, "MB")
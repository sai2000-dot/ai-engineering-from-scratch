import torch

# Create a tensor
x = torch.tensor([1.0, 2.0, 3.0])

# Perform a mathematical operation
result = x * 2

# Display the results
print("Original tensor:", x)
print("Result:", result)
print("Device:", x.device)
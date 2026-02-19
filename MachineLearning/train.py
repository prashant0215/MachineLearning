import sys

# Get arguments
learning_rate = float(sys.argv[1])  # First argument
epochs = int(sys.argv[2])           # Second argument

print(f"Training with:")
print(f"  Learning rate: {learning_rate}")
print(f"  Epochs: {epochs}")

# Simulate training
import time
time.sleep(1)
print("✅ Training complete!")
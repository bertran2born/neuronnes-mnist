# MNIST neural network from scratch

This educational Rust program trains a fully connected `784 -> 20 -> 10`
network without a machine-learning framework. It uses a sigmoid hidden layer,
softmax cross-entropy output, Xavier initialization, and shuffled mini-batch
gradient descent.

Place the four MNIST IDX files under `mnist/` with the existing French names,
then run:

```bash
# Always initialize and train a fresh deterministic model.
cargo run --release -- train

# Explicitly load the versioned model and train ten more epochs.
cargo run --release -- resume

# Load and evaluate all 10,000 test images without changing the model.
cargo run --release -- test

# Verify that the implementation can memorize ten real MNIST examples.
cargo run --release -- overfit
```

The training configuration is explicit in `DEFAULT_CONFIG` in `src/main.rs`.
Generated MNIST data, models, build output, and Nix result links are ignored.
See `EXPERIMENTS.md` for the reproducible baseline and final measurements.

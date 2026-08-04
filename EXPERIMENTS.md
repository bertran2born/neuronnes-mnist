# Neural-network experiments

All reported accuracies use deterministic seed `42`. The last 5,000 training
records form the validation set; the first 55,000 records form the optimization
set. The 10,000-image test set is reserved for final confirmation except for the
one original-behavior baseline needed to diagnose the repository.

## Original learning pipeline baseline

- Code under test: `79700057003c15d99ae67a764d038c718b414327`, plus the
  metrics-only baseline harness added immediately afterward
- Model state: fresh; ignored legacy files were neither loaded nor overwritten
- Architecture: `784 -> 20 -> 10`
- Hidden/output activation: sigmoid/sigmoid
- Loss: squared error, `0.5 * sum((output - target)^2)`
- Initialization: every weight and bias uniform in `+-5/784`
  (`+-0.00637755`)
- Optimizer: 100 updates, batch size 500, sampling with replacement
- Learning rate: 0.01
- Initial test: loss 1.254374, 1,010/10,000 correct (10.10%)
- Final training: loss 0.765948, 6,212/55,000 correct (11.29%)
- Final validation: loss 0.765975, 530/5,000 correct (10.60%)
- Final test: loss 0.765931, 1,135/10,000 correct (11.35%)
- Outputs: all finite; maximum test `abs(sum(outputs) - 1)` was 2.585095
- Release runtime: 4.634 seconds

Command:

```bash
cargo run --release -- baseline
```

This historical command is available at commit `71be5ff`; the final executable
exposes only operational modes plus the overfitting diagnostic.

This confirms that the original training budget mostly moves all independent
sigmoid outputs together and does not learn useful class discrimination.

## In-memory IDX loader verification

- Mathematical configuration: identical to the original baseline above
- Metrics: identical to all six printed decimal places
- Release runtime: 3.733 seconds (down from 4.634 seconds)
- Validation: IDX magic numbers, counts, 28x28 dimensions, exact file lengths,
  labels, and indices are checked before use

## Xavier initialization in isolation

- Model state: fresh; seed 42
- Mathematical configuration: original sigmoid outputs and squared error
- Initialization: layer-wise Xavier uniform with zero biases
  (`+-0.08638684` for 784->20, `+-0.44721360` for 20->10)
- Initial test: loss 1.571843, 1,049/10,000 correct (10.49%)
- Final training: loss 0.922996, 5,465/55,000 correct (9.94%)
- Final validation: loss 0.923966, 493/5,000 correct (9.86%)
- Final test: loss 0.921850, 1,032/10,000 correct (10.32%)
- Outputs: finite; parameters changed, confirming a nonzero accumulated gradient
- Release runtime: 3.960 seconds

Xavier is numerically stable but cannot fix the original loss/output/training
pipeline by itself. The small validation regression is not catastrophic and no
loss explosion or non-finite value occurred.

## Final sigmoid/softmax pipeline

- Core implementation: `04e570c`
- Model state: fresh, never resumed
- Architecture: `784 -> 20 -> 10`
- Hidden/output activation: sigmoid/softmax
- Loss: cross-entropy
- Initialization: layer-wise Xavier uniform, zero biases
- Optimizer: shuffled full epochs, batch size 64, learning rate 0.1
- Epochs: 10; seed: 42
- Initial validation: loss 2.470256, 545/5,000 correct (10.90%)
- Final training: loss 0.222136, 51,436/55,000 correct (93.52%)
- Final validation: loss 0.178881, 4,768/5,000 correct (95.36%)
- Final test: loss 0.222023, 9,336/10,000 correct (93.36%)
- Outputs: all finite and nonnegative; maximum final test
  `abs(sum(probabilities) - 1)` was `6.661e-16`
- Release runtime including IDX loading, ten epochs, final full evaluations, and
  model saving: 30.394 seconds

Epoch curve (training metrics are accumulated while each epoch is optimized;
validation metrics use the model at the end of the epoch):

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
| ----: | ---------: | -------------: | --------------: | ------------------: |
| 1 | 0.9539 | 78.57% | 0.4424 | 90.64% |
| 2 | 0.4286 | 88.82% | 0.3033 | 92.70% |
| 3 | 0.3491 | 90.34% | 0.2629 | 93.08% |
| 4 | 0.3129 | 91.04% | 0.2441 | 93.18% |
| 5 | 0.2903 | 91.67% | 0.2213 | 93.96% |
| 6 | 0.2731 | 92.13% | 0.2117 | 94.42% |
| 7 | 0.2593 | 92.51% | 0.2059 | 94.24% |
| 8 | 0.2481 | 92.78% | 0.1955 | 94.80% |
| 9 | 0.2388 | 93.06% | 0.2014 | 94.22% |
| 10 | 0.2301 | 93.29% | 0.1789 | 95.36% |

The requested learning rate 0.1 was stable and exceeded the acceptance target
on its first controlled run, so 0.03 and 0.2 were not attempted. Gradient checks
and tiny-set overfitting also passed, so no ReLU/He or tanh branch was created.

## Correctness checks

- Central-difference epsilon: `1e-5`
- Selected parameters: two weights in each layer and one bias in each layer
- Worst relative error: `7.2594e-11` (required: below `1e-5`)
- A small update in the negative analytical-gradient direction lowered loss
- Tiny MNIST set: one deterministic example from every class
- Tiny-set result: 10/10 correct with mean loss 0.049576 after 122 full-batch
  epochs at learning rate 0.5; release runtime 0.125 seconds

## Comparison

| Version | Activation | Loss | Initialization | Epochs/updates | Validation accuracy | Test accuracy |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Baseline | Sigmoid/sigmoid | Squared error | `+-0.00638` all layers | 100 updates | 10.60% | 11.35% |
| Loader verification | Sigmoid/sigmoid | Squared error | `+-0.00638` all layers | 100 updates | 10.60% | 11.35% |
| Xavier isolation | Sigmoid/sigmoid | Squared error | Xavier | 100 updates | 9.86% | 10.32% |
| Final | Sigmoid/softmax | Cross-entropy | Xavier | 10 epochs | 95.36% | 93.36% |

## Commands and saved model

```bash
cargo run --release -- train
cargo run --release -- resume
cargo run --release -- test
cargo run --release -- overfit
```

`train` always starts fresh. `resume` is the only mode that loads and updates a
model. `test` loads without writing. The ignored model file is
`784.20.10.softmax-v1.bin`; it has a magic header, version, architecture,
parameter count, finite-value validation, and exact-length validation.

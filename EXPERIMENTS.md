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

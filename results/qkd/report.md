# Benchmark report

70 runs, 5 seeds, 7 models, 1 datasets.

## Test accuracy (noiseless)

| family | model | qkd_attack (d=2) | qkd_attack (d=4) |
|---|---|---|---|
| classical | logreg | 0.743 ± 0.042 | 0.773 ± 0.053 |
| classical | mlp | 0.753 ± 0.027 | 0.833 ± 0.039 |
| classical | svm_rbf | 0.757 ± 0.030 | 0.840 ± 0.030 |
| quantum | iqp_kernel | 0.737 ± 0.027 | 0.850 ± 0.020 |
| quantum | reuploading | 0.737 ± 0.030 | 0.830 ± 0.045 |
| quantum | separable | 0.730 ± 0.022 | 0.833 ± 0.031 |
| quantum | vqc | 0.737 ± 0.032 | 0.817 ± 0.033 |

![accuracy](accuracy.png)

## Best quantum vs best classical

| dataset | n_features | best_quantum | quantum_acc | best_classical | classical_acc | gap |
|---|---|---|---|---|---|---|
| qkd_attack | 2 | iqp_kernel | 0.737 | svm_rbf | 0.757 | -0.020 |
| qkd_attack | 4 | iqp_kernel | 0.850 | svm_rbf | 0.840 | 0.010 |

`gap` = quantum − classical accuracy. Negative means the classical baseline won.

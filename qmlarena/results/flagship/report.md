# Benchmark report

140 runs, 5 seeds, 7 models, 4 datasets.

## Test accuracy (noiseless)

| family | model | breast_cancer (d=4) | hidden_manifold (d=4) | linearly_separable (d=4) | moons (d=2) |
|---|---|---|---|---|---|
| classical | logreg | 0.943 ± 0.025 | 0.980 ± 0.014 | 1.000 ± 0.000 | 0.877 ± 0.015 |
| classical | mlp | 0.950 ± 0.035 | 0.987 ± 0.007 | 1.000 ± 0.000 | 0.983 ± 0.017 |
| classical | svm_rbf | 0.933 ± 0.031 | 0.970 ± 0.018 | 1.000 ± 0.000 | 0.980 ± 0.022 |
| quantum | iqp_kernel | 0.913 ± 0.041 | 0.970 ± 0.022 | 1.000 ± 0.000 | 0.863 ± 0.018 |
| quantum | reuploading | 0.897 ± 0.065 | 0.950 ± 0.076 | 0.987 ± 0.014 | 0.987 ± 0.014 |
| quantum | separable | 0.897 ± 0.022 | 0.967 ± 0.017 | 0.987 ± 0.007 | 0.947 ± 0.036 |
| quantum | vqc | 0.920 ± 0.034 | 0.983 ± 0.020 | 0.977 ± 0.022 | 0.880 ± 0.025 |

![accuracy](accuracy.png)

## Best quantum vs best classical

| dataset | n_features | best_quantum | quantum_acc | best_classical | classical_acc | gap |
|---|---|---|---|---|---|---|
| breast_cancer | 4 | vqc | 0.920 | mlp | 0.950 | -0.030 |
| hidden_manifold | 4 | vqc | 0.983 | mlp | 0.987 | -0.003 |
| linearly_separable | 4 | iqp_kernel | 1.000 | svm_rbf | 1.000 | 0.000 |
| moons | 2 | reuploading | 0.987 | mlp | 0.983 | 0.003 |

`gap` = quantum − classical accuracy. Negative means the classical baseline won.

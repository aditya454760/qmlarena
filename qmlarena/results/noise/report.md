# Benchmark report

81 runs, 3 seeds, 3 models, 1 datasets.

## Test accuracy (noiseless)

| family | model | moons (d=2) |
|---|---|---|
| quantum | iqp_kernel | 0.874 ± 0.026 |
| quantum | reuploading | 0.978 ± 0.038 |
| quantum | separable | 0.970 ± 0.034 |

![accuracy](accuracy.png)

## Effect of noise

| row | none | amplitude_damping(0.02) | amplitude_damping(0.05) | amplitude_damping(0.1) | amplitude_damping(0.2) | depolarizing(0.02) | depolarizing(0.05) | depolarizing(0.1) | depolarizing(0.2) |
|---|---|---|---|---|---|---|---|---|---|
| moons d=2 · iqp_kernel | 0.874 | 0.874 | 0.874 | 0.867 | 0.859 | 0.874 | 0.881 | 0.881 | 0.867 |
| moons d=2 · reuploading | 0.978 | 0.956 | 0.948 | 0.911 | 0.919 | 0.978 | 0.963 | 0.956 | 0.933 |
| moons d=2 · separable | 0.970 | 0.970 | 0.970 | 0.970 | 0.889 | 0.970 | 0.970 | 0.970 | 0.970 |

![noise](noise.png)

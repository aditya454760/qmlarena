# Concepts

## What is being compared

| Family | Name | Idea |
|---|---|---|
| classical | `logreg` | Logistic regression, a straight-line (hyperplane) boundary |
| classical | `svm_rbf` | Support vector machine with a Gaussian kernel |
| classical | `mlp` | Small neural network |
| quantum | `vqc` | Encode data as rotation angles once, then trainable rotations + CNOTs |
| quantum | `reuploading` | Re-encode the data before every trainable layer |
| quantum | `separable` | `reuploading` with every CNOT removed (no entanglement) |
| quantum | `iqp_kernel` | SVM whose similarity measure is the overlap of two quantum states |

`separable` is a *control*: a circuit without entanglement is easy to simulate classically, so
if it does as well as the entangled model, entanglement is not doing the work.

## A gate primer (enough to read the code)

- A **qubit** is a vector on the Bloch sphere. `|0>` is the north pole, `|1>` the south pole.
- `RX(a)`, `RY(a)`, `RZ(a)` rotate it by angle `a` around the X, Y or Z axis. Using data values
  as these angles is **angle encoding**.
- `Hadamard` turns `|0>` into an equal superposition of `|0>` and `|1>`.
- `CNOT` flips a target qubit when the control qubit is `|1>`. Applied to superpositions, it
  creates **entanglement**.
- Measuring **<Z>** on a qubit gives a number in [-1, 1]: +1 means certainly `|0>`, -1 certainly `|1>`.

Print any circuit to see it:

```python
import qmlarena as qa
print(qa.make_model("reuploading", n_layers=2).draw(n_features=3))
```

## How a variational model learns

1. Encode `x` with rotations. 2. Apply trainable rotations and CNOTs. 3. Measure `<Z>` on every
qubit. 4. A weighted sum of those values plus a bias is the score; `sigmoid(score)` is the
probability of class 1. Adam minimises cross-entropy; PennyLane differentiates through the circuit.

## How a quantum kernel works

The circuit maps each point `x` to a state `|psi(x)>`. The kernel `k(x, x') = |<psi(x)|psi(x')>|^2`
measures similarity, and an ordinary SVM uses it. The `bandwidth` parameter scales inputs down
before encoding; small bandwidths are usually needed to generalise.

## What "fair" means here

The runner enforces these rules for every model:

1. **Train/test split first.** Feature scaling is fitted on the training set only.
2. **Same tuning budget.** Every model gets a grid search with k-fold cross-validation on the
   training set. Classical baselines are tuned too.
3. **Untouched test set.** It is used once, for the final score.
4. **Several seeds.** Each seed changes the data sample, the split and the initialisation;
   results are reported as mean ± standard deviation.
5. **Controls.** `separable` and `logreg` show how much entanglement and non-linearity matter.

## Noise

Real devices are imperfect. The `noise` section of a config inserts a noise channel on every
qubit after every layer and simulates the circuit with density matrices:

- `depolarizing(p)`: with probability `p` the qubit is replaced by a random state.
- `amplitude_damping(g)`: energy decay, `|1>` relaxes to `|0>` (like T1 decay).
- `bit_flip(p)`: an X error with probability `p`.
- `ibm_fake_backend`: Qiskit Aer with the calibrated noise of a real IBM chip, using 1024 shots.
  Models are trained noiselessly and only evaluated with this noise.

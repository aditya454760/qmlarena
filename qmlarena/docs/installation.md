# Installation

qmlarena needs Python 3.11 or newer (PennyLane 0.45+ dropped 3.10).

## With Anaconda (recommended if you use Jupyter through Anaconda)

```bash
git clone https://github.com/aditya454760/qmlarena.git
cd qmlarena
conda env create -f environment.yml
conda activate qmlarena
python -m ipykernel install --user --name qmlarena   # makes the env visible in Jupyter
```

Then open Jupyter (`jupyter notebook` or Anaconda Navigator), pick the **qmlarena** kernel, and
open `examples/01_quickstart.ipynb`.

Already have an Anaconda environment with Qiskit? Activate it and run, from the cloned folder:

```bash
pip install -e ".[qiskit]"
```

## With pip

```bash
pip install -e .              # core: PennyLane + scikit-learn
pip install -e ".[qiskit]"    # + Qiskit Aer, for the IBM-device noise model
pip install -e ".[dev]"       # + pytest, ruff, jupyter, for development
```

## Check it works

```bash
qmlarena list
pytest
qmlarena run configs/quick.yaml
```

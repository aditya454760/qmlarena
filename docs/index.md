# qmlarena

**qmlarena** is a small Python library for answering one question honestly:

> *Does this quantum classifier actually beat a well-tuned classical one on this data?*

You plug in a quantum model, a dataset or a noise setting, describe the experiment in a YAML
file, and run one command. qmlarena tunes every model (quantum and classical) with the same
cross-validation budget, scores them on held-out data over several seeds, and writes a
results table, a Markdown report and plots.

```bash
pip install qmlarena            # or: pip install -e . from a clone
qmlarena list                   # what models / datasets / noise models exist
qmlarena run configs/quick.yaml # run a benchmark, get results/quick/report.md
```

The design follows the lessons of Bowles, Ahmed & Schuld,
*Better than classical? The subtle art of benchmarking quantum machine learning models* (2024).

- [Installation](installation.md), including Anaconda
- [Concepts](concepts.md): the models, gates, and what "fair" means here
- [Configuration](configuration.md): every YAML option
- [Extending](extending.md): add your own model, dataset or noise model
- [API reference](api.md)

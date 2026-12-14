import pandas as pd
import pytest

import qmlarena as qa
from qmlarena.config import ExperimentConfig
from qmlarena.runner import RESULT_COLUMNS

TINY = {
    "name": "tiny",
    "seeds": [0],
    "cv_folds": 2,
    "datasets": [{"name": "moons", "n_samples": 40, "n_features": [2]}],
    "models": [
        "logreg",
        {"name": "vqc", "grid": {"n_layers": [1]}, "params": {"max_steps": 3}},
        {"name": "iqp_kernel", "grid": {"C": [1.0]}},
    ],
}


def test_config_expands_lists():
    cfg = ExperimentConfig.from_dict({
        **TINY,
        "datasets": [{"name": "moons", "n_features": [2, 3]}],
        "noise": [{"name": "none"}, {"name": "depolarizing", "strength": [0.01, 0.1]}],
    })
    assert cfg.datasets[0].n_features == [2, 3]
    assert [n.label for n in cfg.noise] == ["none", "depolarizing(0.01)", "depolarizing(0.1)"]


@pytest.mark.parametrize("bad", [
    {"models": ["not_a_model"]},
    {"datasets": [{"name": "nope"}]},
    {"noise": [{"name": "cosmic_rays"}]},
    {"test_size": 1.5},
])
def test_config_rejects_typos(bad):
    with pytest.raises((KeyError, ValueError)):
        ExperimentConfig.from_dict({**TINY, **bad})


def test_run_experiment_end_to_end(tmp_path):
    cfg = ExperimentConfig.from_dict({**TINY, "output_dir": str(tmp_path)})
    df = qa.run_experiment(cfg, progress=None)
    assert list(df.columns) == RESULT_COLUMNS
    assert len(df) == 3
    assert df["test_accuracy"].between(0, 1).all()
    assert (tmp_path / "results.csv").exists()

    report = qa.make_report(df, tmp_path)
    assert report.exists()
    assert (tmp_path / "accuracy.png").exists()
    assert "Best quantum vs best classical" in report.read_text()


def test_noise_skips_classical(tmp_path):
    cfg = ExperimentConfig.from_dict({
        **TINY, "output_dir": str(tmp_path),
        "noise": [{"name": "none"}, {"name": "bit_flip", "strength": 0.05}],
    })
    df = qa.run_experiment(cfg, progress=None)
    noisy = df[df.noise != "none"]
    assert set(noisy.family) == {"quantum"}
    assert len(df) == 3 + 2
    qa.make_report(df, tmp_path)
    assert (tmp_path / "noise.png").exists()


def test_custom_model_plugin(tmp_path, moons_small):
    import pennylane as qml

    @qa.register_model("test_tiny_qnn", family="quantum", default_grid={})
    class TinyQNN(qa.VariationalClassifier):
        def init_weights(self, n_qubits, rng):
            return rng.normal(size=n_qubits)

        def circuit(self, weights, x, wires, noise):
            for i in wires:
                qml.RY(x[:, i] + weights[i], wires=i)
            qa.cnot_ring(wires)

    try:
        cfg = ExperimentConfig.from_dict({**TINY, "output_dir": str(tmp_path),
                                          "models": [{"name": "test_tiny_qnn", "params": {"max_steps": 2}}]})
        df = qa.run_experiment(cfg, save=False, progress=None)
        assert df.model.tolist() == ["test_tiny_qnn"]
    finally:
        qa.MODELS.remove("test_tiny_qnn")


def test_quantum_vs_classical_table():
    df = pd.DataFrame([
        {"dataset": "d", "n_features": 2, "seed": 0, "model": "a", "family": "quantum", "noise": "none", "test_accuracy": 0.8},
        {"dataset": "d", "n_features": 2, "seed": 0, "model": "b", "family": "classical", "noise": "none", "test_accuracy": 0.9},
    ])
    t = qa.quantum_vs_classical(df)
    assert t.loc[0, "gap"] == pytest.approx(-0.1)


def test_cli_list(capsys):
    from qmlarena.cli import main

    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "iqp_kernel" in out and "hidden_manifold" in out

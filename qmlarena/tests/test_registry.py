import pytest

from qmlarena.registry import Registry


def test_register_and_get():
    reg = Registry("thing")

    @reg.register("a", colour="red")
    class A:
        pass

    assert reg.get("a") is A
    assert reg.entry("a").meta["colour"] == "red"
    assert "a" in reg and len(reg) == 1 and reg.names() == ["a"]


def test_duplicate_name_rejected():
    reg = Registry("thing")
    reg.add("a", object)
    with pytest.raises(KeyError):
        reg.add("a", object)


def test_unknown_name_lists_known():
    reg = Registry("thing")
    reg.add("alpha", object)
    with pytest.raises(KeyError, match="alpha"):
        reg.get("beta")


def test_builtins_registered():
    import qmlarena as qa

    for name in ["logreg", "svm_rbf", "mlp", "vqc", "reuploading", "separable", "iqp_kernel"]:
        assert name in qa.MODELS
    for name in ["moons", "linearly_separable", "hidden_manifold", "breast_cancer"]:
        assert name in qa.DATASETS
    for name in ["depolarizing", "amplitude_damping", "bit_flip"]:
        assert name in qa.NOISE

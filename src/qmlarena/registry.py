"""A tiny plugin registry.

The idea: every model, dataset and noise setting lives in a *registry* under a
short string name. Config files and the command line refer to things by that
name, so adding your own quantum model is just:

    from qmlarena import register_model

    @register_model("my_model", family="quantum")
    class MyModel(...):
        ...

and then putting ``my_model`` in your YAML config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator


@dataclass
class Entry:
    """One registered item: the object itself plus some metadata."""

    name: str
    obj: Any
    meta: Dict[str, Any] = field(default_factory=dict)


class Registry:
    """A name -> object lookup table with a decorator for registering."""

    def __init__(self, kind: str):
        self.kind = kind  # e.g. "model", used in error messages
        self._entries: Dict[str, Entry] = {}

    def register(self, name: str, **meta: Any) -> Callable[[Any], Any]:
        """Decorator: ``@REGISTRY.register("name", key=value)``."""

        def decorator(obj: Any) -> Any:
            if name in self._entries:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._entries[name] = Entry(name=name, obj=obj, meta=dict(meta))
            return obj

        return decorator

    def add(self, name: str, obj: Any, **meta: Any) -> None:
        """Register without a decorator (handy in notebooks)."""
        self.register(name, **meta)(obj)

    def remove(self, name: str) -> None:
        self._entries.pop(name, None)

    def get(self, name: str) -> Any:
        return self.entry(name).obj

    def entry(self, name: str) -> Entry:
        if name not in self._entries:
            known = ", ".join(sorted(self._entries)) or "(none)"
            raise KeyError(f"Unknown {self.kind} '{name}'. Known: {known}")
        return self._entries[name]

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[Entry]:
        return iter(self._entries[n] for n in self.names())

    def __len__(self) -> int:
        return len(self._entries)


# The three global registries used throughout the library.
MODELS = Registry("model")
DATASETS = Registry("dataset")
NOISE = Registry("noise model")


def register_model(name: str, family: str = "quantum", **meta: Any):
    """Register a classifier class.

    ``family`` is "quantum" or "classical"; it is used to group results.
    The class must follow the scikit-learn estimator API (fit / predict).
    """
    return MODELS.register(name, family=family, **meta)


def register_dataset(name: str, **meta: Any):
    """Register a function ``f(n_samples, n_features, seed, **kw) -> (X, y)``."""
    return DATASETS.register(name, **meta)


def register_noise(name: str, **meta: Any):
    """Register a noise-model class (see :mod:`qmlarena.noise`)."""
    return NOISE.register(name, **meta)

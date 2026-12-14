"""Turn the raw results table into summary tables and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Fixed colour per model, so a model keeps its colour in every figure.
# Colour-blind-checked categorical palette, assigned in a fixed order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_ORDER = ["logreg", "svm_rbf", "mlp", "vqc", "reuploading", "separable", "iqp_kernel"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def _model_order(models) -> list:
    known = [m for m in MODEL_ORDER if m in set(models)]
    return known + sorted(set(models) - set(known))


def model_colors(models) -> dict:
    """Map every model name to a fixed colour (built-ins keep their slot)."""
    colors, extra = {}, iter(PALETTE[len(MODEL_ORDER):] + PALETTE)
    for m in _model_order(models):
        colors[m] = PALETTE[MODEL_ORDER.index(m)] if m in MODEL_ORDER else next(extra)
    return colors


def summary_table(df: pd.DataFrame, metric: str = "test_accuracy") -> pd.DataFrame:
    """Mean ± standard deviation over seeds, one row per model."""
    g = df.groupby(["dataset", "n_features", "noise", "family", "model"])[metric]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out.sort_values(["dataset", "n_features", "noise", "mean"], ascending=[True, True, True, False])


def quantum_vs_classical(df: pd.DataFrame, metric: str = "test_accuracy") -> pd.DataFrame:
    """Best quantum vs best classical model per dataset (noiseless runs)."""
    clean = df[df["noise"] == "none"]
    means = clean.groupby(["dataset", "n_features", "family", "model"])[metric].mean().reset_index()
    rows = []
    for (ds, d), grp in means.groupby(["dataset", "n_features"]):
        q = grp[grp.family == "quantum"].sort_values(metric).tail(1)
        c = grp[grp.family == "classical"].sort_values(metric).tail(1)
        if q.empty or c.empty:
            continue
        qa, ca = float(q[metric].iloc[0]), float(c[metric].iloc[0])
        rows.append({"dataset": ds, "n_features": d,
                     "best_quantum": q.model.iloc[0], "quantum_acc": qa,
                     "best_classical": c.model.iloc[0], "classical_acc": ca,
                     "gap": qa - ca})
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Small Markdown table writer (avoids needing the 'tabulate' package)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def accuracy_table_markdown(df: pd.DataFrame) -> str:
    """Wide table: rows = models, columns = datasets, cells = mean ± std."""
    clean = df[df["noise"] == "none"]
    s = summary_table(clean)
    s["cell"] = s.apply(lambda r: f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f}", axis=1)
    s["column"] = s["dataset"] + " (d=" + s["n_features"].astype(str) + ")"
    wide = s.pivot_table(index=["family", "model"], columns="column", values="cell", aggfunc="first")
    wide = wide.reset_index().sort_values(["family", "model"])
    return to_markdown(wide.fillna("–"))


def noise_table_markdown(df: pd.DataFrame) -> str:
    """Wide table: rows = (dataset, model), columns = noise setting, cells = mean accuracy."""
    q = df[df["family"] == "quantum"]
    s = summary_table(q)
    s["row"] = s["dataset"] + " d=" + s["n_features"].astype(str) + " · " + s["model"]
    wide = s.pivot_table(index="row", columns="noise", values="mean", aggfunc="first")
    cols = ["none"] + sorted(c for c in wide.columns if c != "none")
    wide = wide[[c for c in cols if c in wide.columns]].reset_index()
    return to_markdown(wide)


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy_bars(df: pd.DataFrame, path: str | Path) -> Path:
    """One panel per dataset: mean test accuracy per model, with std error bars."""
    clean = df[df["noise"] == "none"]
    s = summary_table(clean)
    s["panel"] = s["dataset"] + "  (d=" + s["n_features"].astype(str) + ")"
    panels = list(dict.fromkeys(s.sort_values(["dataset", "n_features"])["panel"]))
    models = _model_order(s["model"].unique())
    colors = model_colors(models)

    low = (s["mean"] - s["std"].fillna(0)).min()
    ymin = max(0.0, int((low - 0.02) * 20) / 20)  # round down to a multiple of 0.05

    ncols = min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False, sharey=True)
    for ax, panel in zip(axes.flat, panels):
        sub = s[s.panel == panel].set_index("model")
        present = [m for m in models if m in sub.index]
        for i, m in enumerate(present):
            r = sub.loc[m]
            quantum = r["family"] == "quantum"
            # A dot with an error bar (not a bar) so the y-axis may start above 0 honestly.
            ax.errorbar(i, r["mean"], yerr=0 if pd.isna(r["std"]) else r["std"],
                        fmt="D" if quantum else "o", ms=8, color=colors[m], ecolor=colors[m],
                        elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=1.5)
        if "classical" in set(sub["family"]):  # dashed line at the best classical score
            best_c = sub[sub["family"] == "classical"]["mean"].max()
            ax.axhline(best_c, color=INK2, lw=1, ls="--", zorder=0)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(present, rotation=40, ha="right")
        ax.set_title(panel, fontsize=10, color=INK, loc="left")
        ax.set_ylim(ymin, 1.01)
        _style(ax)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy", color=INK2)
    fig.suptitle("Test accuracy, mean ± std over seeds.  ● classical   ◆ quantum   - - best classical",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_noise_curves(df: pd.DataFrame, path: str | Path) -> Path | None:
    """Accuracy vs noise strength for each quantum model (one panel per noise type)."""
    q = df[df["family"] == "quantum"].copy()
    noisy = q[q["noise"] != "none"]
    if noisy.empty:
        return None
    q["noise_type"] = q["noise"].str.extract(r"^([^(]+)")[0]
    q["strength"] = q["noise"].str.extract(r"\(([^)]+)\)")[0].astype(float).fillna(0.0)
    types = sorted(t for t in q["noise_type"].unique() if t != "none")
    colors = model_colors(q["model"].unique())

    fig, axes = plt.subplots(1, len(types), figsize=(4.6 * len(types), 3.4), squeeze=False, sharey=True)
    for ax, t in zip(axes.flat, types):
        sub = q[q.noise_type.isin([t, "none"])]
        means = sub.groupby(["model", "strength"])["test_accuracy"].agg(["mean", "std"]).reset_index()
        for m in _model_order(means["model"].unique()):
            mm = means[means.model == m].sort_values("strength")
            ax.plot(mm["strength"], mm["mean"], color=colors[m], lw=2, marker="o", ms=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=m)
        ax.set_xlabel(f"{t} strength", color=INK2)
        ax.set_title(f"{t} noise", fontsize=10, color=INK, loc="left")
        _style(ax)
    axes.flat[0].set_ylabel("test accuracy", color=INK2)
    axes.flat[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_report(results: pd.DataFrame | str | Path, out_dir: str | Path | None = None) -> Path:
    """Write ``report.md`` + figures next to the results and return its path."""
    if not isinstance(results, pd.DataFrame):
        csv = Path(results)
        out_dir = out_dir or csv.parent
        results = pd.read_csv(csv)
    out_dir = Path(out_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = ["# Benchmark report", "",
             f"{len(results)} runs, {results['seed'].nunique()} seeds, "
             f"{results['model'].nunique()} models, {results['dataset'].nunique()} datasets.", ""]
    if (results["noise"] == "none").any():
        bars = plot_accuracy_bars(results, out_dir / "accuracy.png")
        parts += ["## Test accuracy (noiseless)", "", accuracy_table_markdown(results), "",
                  f"![accuracy]({bars.name})", ""]
        qvc = quantum_vs_classical(results)
        if not qvc.empty:
            parts += ["## Best quantum vs best classical", "", to_markdown(qvc), "",
                      "`gap` = quantum − classical accuracy. Negative means the classical baseline won.", ""]
    curves = plot_noise_curves(results, out_dir / "noise.png")
    if curves is not None:
        parts += ["## Effect of noise", "", noise_table_markdown(results), "",
                  f"![noise]({curves.name})", ""]
    report = out_dir / "report.md"
    report.write_text("\n".join(parts), encoding="utf-8")
    return report

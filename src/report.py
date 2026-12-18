"""Writing of aggregate experiment outputs (summary metrics, tables, static figures) into results/."""
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def save_summary(name: str, metrics: Dict, table: Optional[pd.DataFrame] = None, out_dir: Optional[str] = None) -> None:
    """Write ``<name>_metrics.json`` and optionally ``<name>_table.csv`` (rows: checks/settings, never dates)."""
    path = Path(out_dir or config.RESULTS_DIR)
    path.mkdir(exist_ok=True)
    (path / f"{name}_metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2, sort_keys=True))
    if table is not None:
        table.to_csv(path / f"{name}_table.csv", index=False)


def scatter_plot(name: str, x, y, xlabel: str, ylabel: str, title: str, out_dir: Optional[str] = None) -> None:
    """Static scatter of two cross-sectional quantities with the 45-degree line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, s=8, alpha=0.6)
    if len(x):
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, "r--", lw=1, label="45-degree line")
        ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    out = Path(out_dir or config.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=120)
    plt.close(fig)

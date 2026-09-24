"""Shared helpers: logging, memory measurement, metrics store, figure saving."""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                # headless: figures go straight to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

_LOGGER_NAME = "phase1"


def get_logger() -> logging.Logger:
    """Console + file logger (logs/pipeline.log). Idempotent."""
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    file = logging.FileHandler(config.LOG_DIR / "pipeline.log", mode="w")
    file.setFormatter(fmt)
    logger.addHandler(file)
    return logger


def mem_mib(df: pd.DataFrame) -> float:
    """Deep memory footprint of a frame in MiB (includes string payloads)."""
    return df.memory_usage(deep=True).sum() / 2**20


class Metrics:
    """Collects every number the report cites and writes results/metrics.json.

    Keys are dotted section names, e.g. ``metrics.log("C3", portwatch_removed=0)``.
    """

    def __init__(self):
        self.data: dict = {}

    def log(self, section: str, **values):
        self.data.setdefault(section, {}).update({k: _jsonable(v) for k, v in values.items()})

    def save(self, path: Path = config.METRICS_JSON):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, default=str))


def _jsonable(v):
    """Convert numpy / pandas scalars and containers to plain JSON types."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, pd.Series):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def save_fig(fig: plt.Figure, name: str) -> Path:
    """Write a figure to Report/figures/<name>.png at print resolution."""
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> Path:
    """Write a result table to results/tables/<name>.csv."""
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format="%.4f")
    return path


# Validated categorical slots 1-3 (pass colour-blind checks for any pair),
# fixed per entity so a chokepoint keeps its colour in every figure.
CP_COLORS = {"bem": "#2a78d6", "suez": "#eb6834", "cape": "#1baf7a"}
INK = "#0b0b0b"
INK_2 = "#52514e"          # secondary ink: single news series, annotations
MUTED = "#898781"          # training period, reference lines
GRID = "#e1e0d9"
SHADE = "#c3c2b7"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#104281", "#3987e5", "#f0efec", "#e66767", "#a32b2b"]


def shade_events(ax, label=True, alpha=0.35):
    """Shade the known disruption windows on a time axis, labelled in text."""
    windows = [(*config.EVER_GIVEN, "Ever Given"),
               (*config.RED_SEA_CRISIS, "Red Sea crisis"),
               (*config.DECLINE_2026, "2026 decline")]
    for start, end, name in windows:
        # widen very short windows so they stay visible at multi-year scale
        if (end - start).days < 20:
            start, end = start - pd.Timedelta(days=10), end + pd.Timedelta(days=10)
        ax.axvspan(start, end, color=SHADE, alpha=alpha, lw=0, zorder=0)
        if label:
            ax.text(start, 1.0, name, transform=ax.get_xaxis_transform(), fontsize=7,
                    color=INK_2, va="bottom", ha="left")


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", DIVERGING)


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", SEQ_BLUE)


def set_style():
    """One consistent look for every figure: recessive grid and axes, thin lines."""
    plt.rcParams.update({
        "figure.figsize": (10, 4.5),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": SHADE,
        "axes.labelcolor": INK_2,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "lines.linewidth": 1.2,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.fontsize": 8,
        "legend.frameon": False,
    })

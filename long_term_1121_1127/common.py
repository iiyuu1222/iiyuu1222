# -*- coding: utf-8 -*-
"""
Shared settings for the analysis of the long-term measurement in Building 5 (2026-11-21 to 11-27, 36 s, 18 nodes).

Only the RSSI sheet is read. The environment sheets (Temperature, Humidity, Pressure, TVOC) are NOT used.
Link names are "sender-receiver" (3-4 = node 3 -> node 4).

Data file: data/2026-11-21_to_2026-11-27_36s_5sheets.xlsx (in this repository) is used by default.
To use another copy, set LONG_XLSX=/path/to/file.xlsx, or pass it as the first argument.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XLSX = os.path.join(HERE, "data", "2026-11-21_to_2026-11-27_36s_5sheets.xlsx")
CACHE = os.path.join(HERE, "_cache_rssi.pkl")

MIN_AVAIL = 0.90      # links whose RSSI is present in at least 90 % of the 16,800 samples
WIN = "10min"         # non-overlapping, clock-aligned windows (16-17 samples of 36 s)
MIN_VALID = 5         # a window statistic needs at least 5 valid samples, else NaN

WEEKEND = ["2026-11-21", "2026-11-22"]          # Sat, Sun
HOLIDAY = ["2026-11-23"]                         # Mon, national holiday (analysed on its own)
WEEKDAY = ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
DAY_H = (9, 18)       # "daytime" = 9:00-18:00
NIGHT_H = (0, 6)      # "night"   = 0:00-6:00
CATS = ["weekday_day", "holiday1123_day", "weekend_day", "night", "other"]

# Vertical stacks inferred from the RSSI alone (see REPORT.md): (2F?, 3F, 4F?) per stack.
# The grouping into 6 stacks of 3 is clear; 3F is moderately sure; 2F/4F is weak, and for stack 3 (6, 17) undecided.
STACKS = {"S1": (3, 12, 23), "S2": (4, 14, 10), "S3": (6, 18, 17), "S4": (7, 22, 24), "S5": (8, 11, 15), "S6": (9, 13, 16)}

# colours (reference palette of the dataviz skill)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3: blue, orange, aqua
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False})


def data_path():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".xlsx"):
        return sys.argv[1]
    return os.environ.get("LONG_XLSX", DEFAULT_XLSX)


def load_rssi():
    """RSSI sheet only: (time Series, DataFrame of all 212 directed links)."""
    if os.path.exists(CACHE):
        r = pd.read_pickle(CACHE)
    else:
        r = pd.read_excel(data_path(), sheet_name="RSSI")
        r.to_pickle(CACHE)
    assert len(r) == 16800 and r["Label"].diff().dt.total_seconds().iloc[1:].eq(36).all()
    return r["Label"].rename("time"), r.drop(columns="Label")


def select_links(X):
    av = X.notna().mean()
    return X[av.index[av >= MIN_AVAIL]], av


def category(times):
    """Proxy time category (for interpretation only; there is no ground truth of occupancy)."""
    times = pd.DatetimeIndex(times)
    d = times.strftime("%Y-%m-%d"); h = times.hour
    day = (h >= DAY_H[0]) & (h < DAY_H[1]); night = (h >= NIGHT_H[0]) & (h < NIGHT_H[1])
    c = np.full(len(times), "other", dtype=object)
    c[night] = "night"
    c[day & np.isin(d, WEEKDAY)] = "weekday_day"
    c[day & np.isin(d, HOLIDAY)] = "holiday1123_day"
    c[day & np.isin(d, WEEKEND)] = "weekend_day"
    return c


def window_stats(t, X, win=WIN, min_valid=MIN_VALID):
    """Per window (default 10 min) and link: mean, variance (n-1), SD (n-1), valid count. Cells with < min_valid samples -> NaN."""
    w = t.dt.floor(win).values
    g = X.groupby(w)
    cnt = g.count()
    ok = cnt >= min_valid
    mu, va, sd = g.mean().where(ok), g.var().where(ok), g.std().where(ok)
    n_exp = pd.Series(w).value_counts().sort_index()
    return mu, va, sd, cnt, n_exp


def node_pair(link):
    a, b = link.split("-")
    return int(a), int(b)


def stack_of(node):
    for k, v in STACKS.items():
        if node in v:
            return k
    return None


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

# -*- coding: utf-8 -*-
"""
Figures and numbers for the new report document (Claude Doc), with SLIDING windows only.

Rule for this script: every window slides by 1 sample (36 s). A window is 17 samples (about 10 min) and its value is
written at its FIRST sample (the window stamped t covers t ... t + 16 x 36 s; mlfeat.ALIGN = "start"), and needs at least
5 valid values (else NaN). Missing values are never filled in.

Outputs:
  fig_doc_raw3days      Thu 11/26, Fri 11/27 and Sat 11/21, representative links in ONE graph (raw 36-s RSSI)
  fig_doc_activity      day x time-of-day activity index (median SD over the 123 links), sliding, 36-s resolution
  t24_doc_numbers.txt   numbers quoted in the document
Run: python t24_doc_figs.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import load_rssi, select_links, save, HERE, INK, INK2, GRID, AXIS, C1, C2, C3
import mlfeat
from mlfeat import TT_PERIODS, TT_BREAKS, roll, covered

mlfeat.ALIGN = "start"   # every window in this script is stamped at its first sample (also inside mlfeat, t22, t23)

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

L = 17            # window length in samples (17 x 36 s = 10.2 min)
MINP = 5          # valid values needed in a window
DAYS = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
DAY_JA = {"2026-11-21": "11/21 土", "2026-11-22": "11/22 日", "2026-11-23": "11/23 月(祝)", "2026-11-24": "11/24 火",
          "2026-11-25": "11/25 水", "2026-11-26": "11/26 木", "2026-11-27": "11/27 金"}
OUT_TXT = os.path.join(HERE, "t24_doc_numbers.txt")
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    h, m = s.split(":")
    return int(h) + int(m) / 60


def sliding_sd(X):
    return roll(X, L, MINP).std()


# ---------------------------------------------------------------- raw, 3 days, one graph
RAW_LINKS = [  # (link, label, colour)
    ("8-11", "8→11　2階 中央の廊下 → 3階 中央の廊下（強い・ほぼ動かない）", "#7a7a7a"),
    ("13-9", "13→9　3階 教室5351 → 2階 教室5251（教室どうし）", C2),
    ("8-9", "8→9　2階 中央の廊下 → 2階 教室5251の中", C1),
    ("8-6", "8→6　2階 中央の廊下 → 2階 西の階段（弱い・よく途切れる）", C3),
]
RAW_DAYS = ["2026-11-22", "2026-11-23", "2026-11-24"]


def fig_raw3days(t, X):
    d = t.dt.strftime("%Y-%m-%d")
    fig, ax = plt.subplots(figsize=(13, 5.2))
    for k, day in enumerate(RAW_DAYS):
        x0 = 24 * k
        if day not in ("2026-11-21", "2026-11-22"):
            for a, b in TT_PERIODS:
                ax.axvspan(x0 + hm(a), x0 + hm(b), color="#fff1e3", lw=0, zorder=0)
        ax.axvline(x0, color=AXIS, lw=0.8, zorder=1)
        ax.text(x0 + 12, -46.5, DAY_JA[day] + ("　授業あり" if day == "2026-11-23" else ""), ha="center", va="bottom",
                fontsize=11, color=INK)
    for link, lab, col in RAW_LINKS:
        for k, day in enumerate(RAW_DAYS):
            m = (d == day).values
            tt = t[m]
            x = 24 * k + tt.dt.hour + tt.dt.minute / 60 + tt.dt.second / 3600
            ax.plot(x.values, X.loc[m, link].values, color=col, lw=0.55, zorder=3, label=lab if k == 0 else None)
    ax.set_xlim(0, 72)
    ax.set_ylim(-103, -47)
    ticks = [24 * k + h for k in range(3) for h in (0, 6, 12, 18)] + [72]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(v % 24)}時" if v < 72 else "24時" for v in ticks], fontsize=8.5)
    ax.set_ylabel("受信信号強度（dBm）　上ほど強い", fontsize=10)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=9.2, handlelength=2.2,
                    columnspacing=1.5)
    for h in leg.legend_handles:
        h.set_linewidth(2.4)
    ax.add_patch(Rectangle((0, 0), 0, 0, color="#fff1e3", label="_"))
    ax.text(72, -102.5, "薄いオレンジ＝授業の時間（1〜5限）　線＝36 秒ごとの生の値（つないだだけ、平滑化なし）　途切れ＝受信できなかった時刻",
            ha="right", va="bottom", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.25)
    save(fig, "fig_doc_raw3days")

    note("[raw 3 days] links:", ", ".join(l for l, _, _ in RAW_LINKS))
    for link, _, _ in RAW_LINKS:
        for day in RAW_DAYS:
            m = (d == day).values
            s = X.loc[m, link]
            h = t[m].dt.hour
            day_m = ((h >= 9) & (h < 18)).values
            ngt = (h < 6).values
            sd = sliding_sd(X[[link]]).loc[m, link]
            note(f"  {link} {day}: received {s.notna().mean():.1%}, mean {s.mean():.1f} dBm, "
                 f"day mean {s[day_m].mean():.1f}, night mean {s[ngt].mean():.1f}, "
                 f"day min/max {s[day_m].min():.0f}/{s[day_m].max():.0f}, night min/max {s[ngt].min():.0f}/{s[ngt].max():.0f}, "
                 f"SD day med {sd[day_m].median():.2f}, SD night med {sd[ngt].median():.2f}")


# ---------------------------------------------------------------- activity index, sliding
def activity(t, X):
    Xs, _ = select_links(X)
    sd = sliding_sd(Xs)
    act = pd.Series(np.nanmedian(sd.values, axis=1), index=t.index)
    nvalid = sd.notna().sum(axis=1)
    return Xs, sd, act, nvalid


def fig_activity(t, X):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from common import SEQ
    Xs, sd, act, nvalid = activity(t, X)
    d = t.dt.strftime("%Y-%m-%d")
    sec = (t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second).values
    M = np.full((len(DAYS), 2400), np.nan)
    for i, day in enumerate(DAYS):
        m = (d == day).values
        M[i] = act[m].values
    fig, ax = plt.subplots(figsize=(13, 3.9))
    norm = Normalize(0.40, 0.85)
    x = np.arange(2401) * 36 / 3600
    ax.pcolormesh(x, np.arange(len(DAYS) + 1), np.ma.masked_invalid(M), cmap=SEQ, norm=norm, shading="flat", rasterized=True)
    ax.set_ylim(len(DAYS), 0); ax.set_xlim(0, 24)
    ax.set_yticks(np.arange(len(DAYS)) + 0.5); ax.set_yticklabels([DAY_JA[v] for v in DAYS], fontsize=9.5)
    ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{h}時" for h in range(0, 25, 2)], fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    for k, (a, b) in enumerate(TT_PERIODS, 1):
        for v in (a, b):
            ax.axvline(hm(v), color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.text((hm(a) + hm(b)) / 2, -0.12, f"{k}限", ha="center", va="bottom", fontsize=8.5, color=INK2)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=SEQ), ax=ax, fraction=0.022, pad=0.01)
    cb.set_label("揺らぎ（dB）", fontsize=9); cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "fig_doc_activity")

    # numbers
    h = t.dt.hour.values
    day_m = (h >= 9) & (h < 18)
    night = h < 6
    cat = {"weekday_day(11/24-27)": d.isin(["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]).values & day_m,
           "holiday_day(11/23)": (d == "2026-11-23").values & day_m,
           "weekend_day(11/21-22)": d.isin(["2026-11-21", "2026-11-22"]).values & day_m,
           "night(0-6h, all days)": night}
    note("[activity] links used:", Xs.shape[1], "  window", L, "samples, shift 1 sample, stamped at", mlfeat.ALIGN, ", min", MINP)
    note("  samples with activity NaN:", int(act.isna().sum()), " median links with a valid SD per sample:", int(nvalid.median()),
         " min:", int(nvalid.min()))
    for k, m in cat.items():
        v = act[m]
        note(f"  {k}: median {v.median():.3f} dB  (p25 {v.quantile(.25):.3f}, p75 {v.quantile(.75):.3f}), n={v.notna().sum()}")
    for day in DAYS:
        v = act[(d == day).values & day_m]
        note(f"  {day} 9-18h median {v.median():.3f}")
    # AUC weekday day vs weekend day
    a = act[cat["weekday_day(11/24-27)"]].dropna().values
    b = act[cat["weekend_day(11/21-22)"]].dropna().values
    from scipy.stats import mannwhitneyu
    U = mannwhitneyu(a, b).statistic
    note(f"  AUC weekday-day vs weekend-day (activity index alone): {U / (len(a) * len(b)):.3f}")
    # class vs break (fully inside), weekdays + 11/23
    from mlfeat import TT_CORE
    cd = d.isin(["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]).values
    lo, hi = covered(sec, L)
    def inside(a_, b_):
        return (lo >= hm(a_) * 3600) & (hi < hm(b_) * 3600)
    core = np.zeros(len(t), bool); brk = np.zeros(len(t), bool)
    for a_, b_ in TT_CORE:
        core |= inside(a_, b_)
    for a_, b_ in TT_BREAKS:
        brk |= (sec >= hm(a_) * 3600) & (sec < hm(b_) * 3600)       # window time stamp inside the break
    note(f"  class days, class core median {act[cd & core].median():.3f}, break (time stamp in break) median {act[cd & brk].median():.3f}")
    # links per node
    nodes = {}
    for c in Xs.columns:
        a_, b_ = c.split("-")
        for n in (a_, b_):
            nodes[int(n)] = nodes.get(int(n), 0) + 1
    note("  links per node (123 links):", dict(sorted(nodes.items())), " nodes covered:", len(nodes))
    # peak times on class days: top samples
    for day in ["2026-11-24", "2026-11-26"]:
        v = act[(d == day).values]
        top = v.nlargest(8)
        note(f"  {day} top times:", ", ".join(t[i].strftime("%H:%M") for i in top.index))
    return act


# ---------------------------------------------------------------- logistic regression: presence (t10) and breaks (t11)
def presence_and_breaks(t):
    import warnings
    from matplotlib.colors import ListedColormap, Normalize, LinearSegmentedColormap
    from matplotlib.cm import ScalarMappable
    import matplotlib.patches as mpatches
    from scipy.signal import find_peaks
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    from mlfeat import base, rolling_features, stack, phase, TT_CORE
    from common import category, WEEKEND, WEEKDAY, HOLIDAY
    warnings.filterwarnings("ignore")
    tt, day, minute, X, Xall = base()
    # ---- presence: proxy labels, window 17 sliding
    cat = category(tt)
    F = rolling_features(X, Xall, 17)
    Z = stack(F, ["sd", "mad"]).values
    y = np.full(len(day), -1)
    y[cat == "weekday_day"] = 1
    y[np.isin(cat, ["weekend_day", "night"])] = 0
    LR = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    P = np.full(len(day), np.nan)
    for dd in WEEKEND + WEEKDAY:
        tr = (y >= 0) & (day != dd); te = day == dd
        P[te] = LR().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    h = day == HOLIDAY[0]
    P[h] = LR().fit(Z[y >= 0], y[y >= 0]).predict_proba(Z[h])[:, 1]
    note("[presence LR] features", Z.shape[1], " labelled samples", int((y >= 0).sum()), " (1:", int((y == 1).sum()), " 0:", int((y == 0).sum()), ")")
    nan_share = np.isnan(Z[y >= 0]).mean()
    note(f"  share of NaN feature cells in labelled samples (filled with the training median): {nan_share:.2%}")
    for dd in WEEKDAY:
        k = (day == dd) & (y >= 0)
        note(f"  held out {dd}: AUC {roc_auc_score(y[k], P[k]):.3f}, correct {np.mean((P[k] > 0.5) == y[k]):.3%}")
    for dd in WEEKEND:
        k = (day == dd) & (y >= 0)
        note(f"  held out {dd}: judged present {np.mean(P[k] > 0.5):.2%}")
    hh = minute[h] / 60
    note(f"  11/23 (never labelled): present 9-18h {np.mean(P[h][(hh >= 9) & (hh < 18)] > 0.5):.1%}, night {np.mean(P[h][hh < 6] > 0.5):.1%}")
    sm = roll(pd.Series(P), 17, 5).mean().values
    arr = {}
    for dd in DAYS:
        m = day == dd; hd = minute[m] / 60; p = sm[m]; above = p > 0.5
        run = pd.Series(above.astype(float)).rolling(50).min().shift(-49).fillna(0).values.astype(bool)
        i = np.flatnonzero(run & (hd >= 4)); j = np.flatnonzero(above & (hd >= 4))
        arr[dd] = (hd[i[0]] if len(i) else np.nan, hd[j[-1]] if len(j) else np.nan)
        f = lambda v: "" if np.isnan(v) else f"{int(v):02d}:{int(round((v % 1) * 60)) % 60:02d}"
        note(f"  {dd}: arrival {f(arr[dd][0])}, departure {f(arr[dd][1])}")

    fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), gridspec_kw={"hspace": 0.42})
    x = np.arange(2401) * 36 / 3600
    Ylab = np.full((len(DAYS), 2400), np.nan); Mp = np.full((len(DAYS), 2400), np.nan)
    for i, dd in enumerate(DAYS):
        m = day == dd
        Ylab[i] = y[m]; Mp[i] = P[m]
    cmap_l = ListedColormap(["#e8e8e8", "#84b9f3", C2])
    axes[0].pcolormesh(x, np.arange(len(DAYS) + 1), Ylab, cmap=cmap_l, norm=Normalize(-1.5, 1.5), shading="flat", rasterized=True)
    cmap_p = LinearSegmentedColormap.from_list("p", ["#ffffff", "#fde0cf", "#f9b48d", "#f47230", "#c5510f"])
    axes[1].pcolormesh(x, np.arange(len(DAYS) + 1), Mp, cmap=cmap_p, norm=Normalize(0, 1), shading="flat", rasterized=True)
    for ax in axes:
        ax.set_ylim(len(DAYS), 0); ax.set_xlim(0, 24)
        ax.set_yticks(np.arange(len(DAYS)) + 0.5); ax.set_yticklabels([DAY_JA[v] for v in DAYS], fontsize=9.5)
        ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{k}時" for k in range(0, 25, 2)], fontsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_title("(a) 学習に使った「正解」（仮のラベル）", loc="left", fontsize=11)
    axes[0].legend(handles=[mpatches.Patch(color=C2, label="1＝人がいる（11/24〜27 の 9〜18 時）"),
                            mpatches.Patch(color="#84b9f3", label="0＝人がいない（土日の 9〜18 時と、毎日 0〜6 時）"),
                            mpatches.Patch(color="#e8e8e8", label="学習に使わない（推定だけする）")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9)
    axes[1].set_title("(b) 推定した「人がいる確率」（36 秒ごと。その日を学習に使わないモデルで推定）", loc="left", fontsize=11)
    for i, dd in enumerate(DAYS):
        a, b = arr[dd]
        for v, mk, ha, dx in ((a, "来", "right", -0.12), (b, "帰", "left", 0.12)):
            if not np.isnan(v):
                axes[1].plot([v, v], [i + 0.08, i + 0.92], color=INK, lw=1.4)
                axes[1].text(v + dx, i + 0.5, f"{mk} {int(v):02d}:{int(round((v % 1) * 60)) % 60:02d}", ha=ha, va="center", fontsize=8.5)
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap_p), ax=axes[1], fraction=0.022, pad=0.01)
    cb.set_label("人がいる確率", fontsize=9); cb.outline.set_visible(False)
    pos0, pos1 = axes[0].get_position(), axes[1].get_position()
    axes[0].set_position([pos0.x0, pos0.y0, pos1.width, pos0.height])
    save(fig, "fig_doc_presence")

    # ---- breaks: timetable labels of the OTHER weekdays, window 9 sliding
    ph = phase(day, minute)
    F9 = rolling_features(X, Xall, 9)
    Z9 = stack(F9, ["sd", "mad"]).values
    yb = np.full(len(day), -1)
    yb[np.isin(ph, ["weekday_break", "holiday_break"])] = 1
    yb[np.isin(ph, ["weekday_class", "holiday_class"])] = 0
    LRb = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
    dt = (minute >= 480) & (minute < 1170)
    Pb = np.full(len(day), np.nan)
    for dd in WEEKDAY + HOLIDAY:
        tr = (yb >= 0) & np.isin(day, WEEKDAY) & (day != dd)
        te = (day == dd) & dt
        Pb[te] = LRb().fit(Z9[tr], yb[tr]).predict_proba(Z9[te])[:, 1]
    k = (yb >= 0) & np.isin(day, WEEKDAY)
    note(f"[breaks LR] labelled samples: break {int((k & (yb == 1)).sum())}, class {int((k & (yb == 0)).sum())}; "
         f"pooled out-of-fold AUC {roc_auc_score(yb[k], Pb[k]):.3f}")
    smb = roll(pd.Series(Pb), 5, 3).mean().values
    order = HOLIDAY + WEEKDAY
    fig, axes = plt.subplots(len(order), 1, figsize=(13, 7.2), sharex=True)
    found, false, lags = 0, [], []
    for ax, dd in zip(axes, order):
        for a, b in TT_BREAKS:
            ax.axvspan(hm(a), hm(b), color="#dbe9fb", lw=0, zorder=0)
        m = (day == dd) & dt
        mm, ps = minute[m] / 60, smb[m]
        ax.plot(mm, ps, color=C1, lw=1.0)
        idx, _ = find_peaks(np.nan_to_num(ps), height=0.5, distance=33)
        tp = mm[idx] * 60
        hit = np.zeros(len(tp), bool)
        for a, b in TT_BREAKS:
            near = (tp >= hm(a) * 60 - 5) & (tp < hm(b) * 60 + 5)
            hit |= near
            if near.any():
                found += 1
                lags.append(tp[near][np.argmax(ps[idx][near])] - hm(a) * 60)
        false += [f"{dd[5:]} {int(v // 60):02d}:{int(v % 60):02d}" for v in tp[~hit]]
        ax.plot(mm[idx][hit], ps[idx][hit] + 0.09, "v", color=C1, ms=5, lw=0)
        ax.plot(mm[idx][~hit], ps[idx][~hit] + 0.09, "v", color=C2, ms=5, lw=0)
        ax.axhline(0.5, color=AXIS, lw=0.6, ls=":")
        ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=8.5)
        ax.text(1.005, 0.5, DAY_JA[dd], transform=ax.transAxes, va="center", ha="left", fontsize=9.5)
    axes[0].set_xlim(8, 19.5)
    axes[-1].set_xticks(range(8, 20)); axes[-1].set_xticklabels([f"{k}時" for k in range(8, 20)], fontsize=9)
    axes[2].set_ylabel("休み時間らしさ（確率）", fontsize=10)
    for a, b in TT_BREAKS:
        axes[0].text((hm(a) + hm(b)) / 2, 1.22, "休", ha="center", va="bottom", fontsize=8.5, color=INK2)
    fig.legend(handles=[mpatches.Patch(color="#dbe9fb", label="時間割の休み時間（この日は答え合わせにだけ使う）"),
                        plt.Line2D([], [], marker="v", color=C1, lw=0, label="見つけた山（休み時間 ±5 分の中）"),
                        plt.Line2D([], [], marker="v", color=C2, lw=0, label="見つけた山（それ以外）")],
               loc="lower center", ncol=3, fontsize=9.2, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.05, 0.94, 1))
    save(fig, "fig_doc_breaks")
    note(f"  breaks found {found}/25, lag median {np.median(lags):.1f} min (range {min(lags):.1f} to {max(lags):.1f}), "
         f"false peaks {len(false)}: {', '.join(false)}")


# ---------------------------------------------------------------- HMM, no labels (t12), Japanese figure
def hmm_fig(t):
    import warnings
    from matplotlib.colors import ListedColormap, Normalize
    import matplotlib.patches as mpatches
    from sklearn.metrics import adjusted_rand_score as ARI
    from mlfeat import base, rolling_features, phase
    from common import WEEKEND, WEEKDAY, HOLIDAY
    from t12_hmm import summary, fit
    warnings.filterwarnings("ignore")
    tt, day, minute, X, Xall = base()
    ph = phase(day, minute)
    lengths = [int((day == dd).sum()) for dd in DAYS]
    F17 = rolling_features(X, Xall, 17)
    raw = np.c_[np.nanmedian(F17["sd"].values, 1)]
    note(f"[HMM] summary NaN rows before fill: {int(np.isnan(raw).any(1).sum())}")
    S17 = summary(F17)
    sA, _ = fit(S17, lengths, 2)
    grp = np.select([np.isin(ph, ["night", "weekend_day"]), np.isin(ph, ["weekday_class", "holiday_class", "weekday_break",
                     "holiday_break", "weekday_lunch", "holiday_lunch"])], ["quiet", "busy"], "other")
    sc = grp != "other"
    note(f"  k=2: ARI vs (night+weekend day | class-day 9-18 timetable phases) {ARI(grp[sc], sA[sc]):.3f}")
    starts = {}
    for dd in DAYS:
        m = day == dd; hd = minute[m] / 60; occ = sA[m] == 1
        run = pd.Series(occ.astype(float)).rolling(50).min().shift(-49).fillna(0).values.astype(bool)
        i = np.flatnonzero(run & (hd >= 4)); j = np.flatnonzero(occ & (hd >= 4))
        starts[dd] = (hd[i[0]] if len(i) else np.nan, hd[j[-1]] if len(j) else np.nan)
        d9 = (hd >= 9) & (hd < 18)
        f = lambda v: "" if np.isnan(v) else f"{int(v):02d}:{int(round((v % 1) * 60)) % 60:02d}"
        note(f"  {dd}: busy state 9-18h {occ[d9].mean():.1%}, 0-6h {occ[hd < 6].mean():.1%}, start {f(starts[dd][0])}, end {f(starts[dd][1])}")
    # B: breaks, 9-sample windows, class days 8:00-19:30, k=3
    S9 = summary(rolling_features(X, Xall, 9))
    sel = np.isin(day, HOLIDAY + WEEKDAY) & (minute >= 480) & (minute < 1170)
    lB = [int((sel & (day == dd)).sum()) for dd in HOLIDAY + WEEKDAY]
    sB, _ = fit(S9[sel], lB, 3)
    g = ph[sel]
    for lab, keys in (("break", ["weekday_break", "holiday_break"]), ("class core", ["weekday_class", "holiday_class"]),
                      ("lunch", ["weekday_lunch", "holiday_lunch"])):
        k = np.isin(g, keys)
        note(f"  k=3 (9-sample): {lab}: state shares " + ", ".join(f"{j}:{np.mean(sB[k] == j):.1%}" for j in range(3)))
    top = sB == 2
    note(f"  busiest state: {top.mean():.1%} of 8:00-19:30; of it break {np.mean(np.isin(g[top], ['weekday_break', 'holiday_break'])):.1%}")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.6), gridspec_kw={"height_ratios": [7, 5.6], "hspace": 0.45})
    M = np.full((len(DAYS), 2400), np.nan)
    for i, dd in enumerate(DAYS):
        M[i] = sA[day == dd]
    a1.pcolormesh(np.arange(2401) * 36 / 3600, np.arange(len(DAYS) + 1), M, cmap=ListedColormap(["#eef3f9", C1]),
                  norm=Normalize(-0.5, 1.5), shading="flat", rasterized=True)
    a1.set_ylim(len(DAYS), 0); a1.set_xlim(0, 24)
    a1.set_yticks(np.arange(len(DAYS)) + 0.5); a1.set_yticklabels([DAY_JA[v] for v in DAYS], fontsize=9.5)
    a1.set_xticks(range(0, 25, 2)); a1.set_xticklabels([f"{k}時" for k in range(0, 25, 2)], fontsize=9)
    a1.set_title("(a) 1 週間を 2 つの状態に分けた結果（窓 17 個、36 秒ごと）", loc="left", fontsize=11)
    d2 = HOLIDAY + WEEKDAY
    N = np.full((len(d2), int((1170 - 480) / 0.6)), np.nan)
    for i, dd in enumerate(d2):
        N[i] = sB[day[sel] == dd]
    a2.pcolormesh(8 + np.arange(N.shape[1] + 1) * 36 / 3600, np.arange(len(d2) + 1), N,
                  cmap=ListedColormap(["#eef3f9", "#84b9f3", "#0e3d7e"]), norm=Normalize(-0.5, 2.5), shading="flat", rasterized=True)
    for a, b in TT_BREAKS:
        a2.plot([hm(a), hm(b)], [-0.25, -0.25], color=C2, lw=4, solid_capstyle="butt", clip_on=False)
    a2.set_ylim(len(d2), -0.5); a2.set_xlim(8, 19.5)
    a2.set_yticks(np.arange(len(d2)) + 0.5); a2.set_yticklabels([DAY_JA[v] for v in d2], fontsize=9.5)
    a2.set_xticks(range(8, 20)); a2.set_xticklabels([f"{k}時" for k in range(8, 20)], fontsize=9)
    a2.set_title("(b) 授業のある日の 8:00〜19:30 を 3 つの状態に分けた結果（窓 9 個）。オレンジの線＝時間割の休み時間", loc="left", fontsize=11)
    for ax in (a1, a2):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    a1.legend(handles=[mpatches.Patch(color="#eef3f9", label="状態 0（静か）"), mpatches.Patch(color=C1, label="状態 1（揺らぐ）")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    a2.legend(handles=[mpatches.Patch(color="#eef3f9", label="状態 0（静か）"), mpatches.Patch(color="#84b9f3", label="状態 1（中くらい）"),
                       mpatches.Patch(color="#0e3d7e", label="状態 2（最も揺らぐ）")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9)
    save(fig, "fig_doc_hmm")


# ---------------------------------------------------------------- DBSCAN (paper method) with the same 17-sample sliding window
def dbscan_fig(t):
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    from t5_paper_dbscan import prepare, features, window_labels, score
    t_, X, versions, _ = prepare()
    w = L
    P = versions["noIF"]
    truth, date = window_labels(t_, w)
    Z = StandardScaler().fit_transform(features(P, w)["z1"])
    lab = DBSCAN(eps=4.0, min_samples=3, n_jobs=4).fit_predict(Z)
    r = score(lab, truth, date, w)
    note(f"[DBSCAN sliding w={w}, eps 4.0, 246-D] clusters {r['clusters']}, noise {r['noise_ratio']:.1%}, "
         f"ARI/NMI {r['ARI']:.3f}/{r['NMI']:.3f}, share in one-run clusters {r['share_in_one_run_clusters']:.1%}, "
         f"median cluster span {r['median_cluster_span_h'] * 60:.1f} min, noise active {r['noise_rate_active']:.1%} quiet {r['noise_rate_quiet']:.1%}")
    eps2 = 4.0 * np.sqrt(Z.shape[1] / 40)
    lab2 = DBSCAN(eps=eps2, min_samples=3, n_jobs=4).fit_predict(Z)
    r2 = score(lab2, truth, date, w)
    note(f"  eps {eps2:.2f}: clusters {r2['clusters']}, noise {r2['noise_ratio']:.1%}, ARI/NMI {r2['ARI']:.3f}/{r2['NMI']:.3f}, "
         f"one-run {r2['share_in_one_run_clusters']:.1%}")
    # non-overlapping windows (start every w samples)
    idx = np.arange(0, len(Z), w)
    Zn = StandardScaler().fit_transform(features(P, w)["z1"][idx])
    labn = DBSCAN(eps=eps2, min_samples=3, n_jobs=4).fit_predict(Zn)
    tn = truth[idx]
    note(f"  non-overlapping (start every {w}), eps {eps2:.2f}: clusters {len(set(labn) - {-1})}, "
         f"noise weekday-day {np.mean(labn[tn == 1] == -1):.1%}, noise quiet {np.mean(labn[tn == 0] == -1):.1%}")

    start = t_.iloc[:len(lab)].reset_index(drop=True)
    xh = ((start - pd.Timestamp("2026-11-21")).dt.total_seconds() / 86400).values
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.2), gridspec_kw={"hspace": 0.5})
    panels = ((axes[0], lab, f"(a) ε＝4.0（論文の値）：クラスタ {r['clusters']} 個。時刻が進むと番号が増えるだけ"),
              (axes[1], lab2, f"(b) ε＝{eps2:.2f}（次元数に合わせて広げた値）：クラスタ {r2['clusters']} 個。時間の区間に切れるだけ（平日の夜も昼と同じクラスタ）"))
    for ax, lb, title in panels:
        for k, dd in enumerate(DAYS):
            for a, b in ((0, 6), (9, 18)):
                busy = dd not in ("2026-11-21", "2026-11-22") and a == 9
                ax.axvspan(k + a / 24, k + b / 24, color="#fdebdc" if busy else "#e6eef8", lw=0, zorder=0)
        ax.set_xlim(0, 7)
        ax.set_xticks(np.arange(7) + 0.5); ax.set_xticklabels([DAY_JA[v] for v in DAYS], fontsize=9.5)
        ax.tick_params(axis="x", length=0)
        for v in range(1, 7):
            ax.axvline(v, color=AXIS, lw=0.6)
        ax.set_title(title, loc="left", fontsize=11)
        ok = lb != -1
        top = max(lb.max(), 1)
        ax.scatter(xh[ok], lb[ok], s=1.6, color=C1, lw=0, rasterized=True)
        ax.scatter(xh[~ok], np.full((~ok).sum(), -0.07 * top), s=1.8, color=C2, lw=0, rasterized=True)
        ax.set_ylabel("クラスタ番号", fontsize=10); ax.set_ylim(-0.12 * top, top * 1.05)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    import matplotlib.patches as mpatches
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=C1, lw=0, label="クラスタに入った窓"),
                        plt.Line2D([], [], marker="o", color=C2, lw=0, label="ノイズ（どのクラスタにも入らない窓、下に表示）"),
                        mpatches.Patch(color="#fdebdc", label="授業のある日の 9〜18 時"),
                        mpatches.Patch(color="#e6eef8", label="土日の 9〜18 時と夜 0〜6 時")],
               loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.13, top=0.93, left=0.07, right=0.99)
    save(fig, "fig_doc_dbscan")


# ---------------------------------------------------------------- threshold explanation (per link, variant 3)
TH_LINKS = [("8-9", "8→9（2 階 中央の廊下 → 教室 5251）"), ("8-11", "8→11（2 階 中央の廊下 → 3 階 中央の廊下）")]
CLASS_DAYS_ = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]


def link_ratio(t, X, links):
    from common import category
    tt = pd.DatetimeIndex(t)
    S = roll(X[links], L, MINP).std().clip(lower=0.3)
    ref = category(tt) == "weekend_day"
    Y = np.log2(S / S[ref].median())
    d = np.asarray(tt.strftime("%Y-%m-%d")); sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second)
    return Y.values, d, sec


def spans(Yv, d, sec, day, a, b):
    lo, hi = covered(sec, L)
    m = (d == day) & (lo >= a) & (hi < b)
    blk = Yv[m]
    ok = np.isfinite(blk).mean(axis=0) >= 0.5
    return np.where(ok, np.nanmean(blk, axis=0), np.nan), int(m.sum())


def ref_spans(Yv, d, sec):
    ev = [spans(Yv, d, sec, day, s0, s0 + 4800)[0] for day in CLASS_DAYS_ for s0 in range(19 * 3600, 19 * 3600 + 600, 36)]
    we = [spans(Yv, d, sec, day, s0, s0 + 4800)[0] for day in ("2026-11-21", "2026-11-22")
          for s0 in range(9 * 3600, 18 * 3600 + 40 * 60 - 4800 + 1, 36)]
    return np.array(ev), np.array(we)


def fig_threshold(t, X):
    from mlfeat import TT_CORE
    links = [l for l, _ in TH_LINKS]
    Yv, d, sec = link_ratio(t, X, links)
    ev, we = ref_spans(Yv, d, sec)
    note(f"[threshold] evening spans {len(ev)}, weekend daytime spans {len(we)}")
    per = np.array([[spans(Yv, d, sec, day, hm(a) * 3600, hm(b) * 3600)[0] for (a, b) in TT_CORE] for day in CLASS_DAYS_])  # 5 x 5 x links
    nwin = spans(Yv, d, sec, "2026-11-24", hm(TT_CORE[0][0]) * 3600, hm(TT_CORE[0][1]) * 3600)[1]
    note(f"  windows inside one period core: {nwin}")
    fig, axes = plt.subplots(len(links), 1, figsize=(13, 3.0 * len(links) + 0.6))
    for j, (ax, (lk, name)) in enumerate(zip(axes, TH_LINKS)):
        e, w_, pv = 2 ** ev[:, j], 2 ** we[:, j], 2 ** per[:, :, j].ravel()
        Tev, Tall = e.max(), max(e.max(), w_.max())
        lab = np.where(pv <= Tall, "none", np.where(pv <= 1.1 * Tall, "unsure", "reaction"))
        note(f"  {lk}: evening max {Tev:.3f}, weekend max {w_.max():.3f}, T {Tall:.3f}, evening mean {e.mean():.3f}; periods: "
             f"reaction {(lab == 'reaction').sum()}, unsure {(lab == 'unsure').sum()}, none {(lab == 'none').sum()}; "
             f"period range {pv.min():.2f}-{pv.max():.2f}")
        xmax = max(pv.max(), Tall * 1.1) * 1.15
        ax.axvspan(0.3, Tall, color="#f2f2f2", lw=0, zorder=0)
        ax.axvspan(Tall, 1.1 * Tall, color="#fde0cf", lw=0, zorder=0)
        ax.axvspan(1.1 * Tall, xmax, color="#fff1e6", lw=0, zorder=0)
        rng = np.random.default_rng(0)
        ax.scatter(w_, 2 + rng.uniform(-0.18, 0.18, len(w_)), s=5, color="#84b9f3", lw=0, alpha=0.6)
        ax.scatter(e, 1 + rng.uniform(-0.18, 0.18, len(e)), s=12, color="#8a8a8a", lw=0)
        colmap = {"none": "#9e9e9e", "unsure": "#f9b48d", "reaction": C2}
        ax.scatter(pv, np.zeros(len(pv)) + rng.uniform(-0.18, 0.18, len(pv)), s=34, c=[colmap[x] for x in lab], lw=0.5, edgecolor="white")
        ax.axvline(Tall, color=INK, lw=1.4)
        ax.axvline(1.1 * Tall, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(Tall, 2.62, f"T＝{Tall:.2f} 倍 ", ha="right", va="bottom", fontsize=9.5)
        ax.text(1.1 * Tall, 2.62, f" 1.1T", ha="left", va="bottom", fontsize=9, color=INK2)
        if Tev < Tall * 0.98:
            ax.plot([Tev, Tev], [0.6, 1.4], color="#8a8a8a", lw=1.0, ls=(0, (2, 2)))
            ax.text(Tev, 1.45, f"夜だけの最大 {Tev:.2f}", ha="center", va="bottom", fontsize=8.5, color="#6a6a6a")
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([f"授業の時限（25 個）", f"平日の夜 19:00〜20:30（{len(e)} 個）", f"土日の昼 9:00〜18:40（{len(w_)} 個）"], fontsize=9.5)
        ax.set_ylim(-0.5, 3.0)
        ax.set_xscale("log")
        ticks = [v for v in (0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8) if v <= xmax]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(min(0.5, w_.min() * 0.9, pv.min() * 0.9), xmax)
        ax.set_title(f"{'(a)' if j == 0 else '(b)'} {name}：反応あり {(lab == 'reaction').sum()}、判定できない {(lab == 'unsure').sum()}、"
                     f"反応なし {(lab == 'none').sum()}（25 時限中）", loc="left", fontsize=11)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("揺らぎ（そのリンクの土日の昼の何倍か。80 分の平均）", fontsize=10)
    import matplotlib.patches as mpatches
    fig.legend(handles=[mpatches.Patch(color="#f2f2f2", label="反応なし（T 以下）"), mpatches.Patch(color="#fde0cf", label="判定できない（T〜1.1T）"),
                        mpatches.Patch(color="#fff1e6", label="反応あり（1.1T より上）")],
               loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_doc_threshold")


# ---------------------------------------------------------------- three classrooms with variant 3 (evening + weekend daytime, max)
def rooms_v3():
    import warnings
    warnings.filterwarnings("ignore")
    from scipy.stats import mannwhitneyu
    import matplotlib.patches as mpatches
    from t15_rooms import window_ratios, ROOMS, BREAKS, MARGIN, TT_CORE as CORE15
    from t22_sliding_rooms import sliding_terms, inside, period_scores, evening_spans, labels
    Y, _, _, _ = window_ratios("cover")
    links = list(Y.columns)
    U, d, sec = sliding_terms(links)
    note(f"[rooms v3] links {len(links)}")
    WE = ["2026-11-21", "2026-11-22"]
    rows = []
    T = {}
    for room, n in ROOMS.items():
        ev = evening_spans(U, d, sec, n)
        we = {day: np.array([U[n][inside(d, sec, day, s0, s0 + 4800)].mean()
                             for s0 in range(9 * 3600, 18 * 3600 + 40 * 60 - 4800 + 1, 36)]) for day in WE}
        T3 = max(ev.max(), we[WE[0]].max(), we[WE[1]].max())
        T1 = ev.max()
        T[room] = (2 ** T1, 2 ** T3, 2 ** max(we[WE[0]].max(), we[WE[1]].max()))
        loo = {WE[0]: max(ev.max(), we[WE[1]].max()), WE[1]: max(ev.max(), we[WE[0]].max())}
        for day in WE + CLASS_DAYS_:
            for k, (a, b) in enumerate(CORE15, 1):
                v = U[n][inside(d, sec, day, hm(a) * 3600, hm(b) * 3600)].mean()
                thr = loo[day] if day in WE else T3
                rows.append({"room": room, "day": day, "period": k, "value_x": 2 ** v,
                             "label_v3": labels(np.array([v]), thr)[0], "label_v1": labels(np.array([v]), T1)[0]})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "t24_rooms_v3.csv"), index=False)
    for room in ROOMS:
        note(f"  {room}: T evening-only {T[room][0]:.3f}, weekend max {T[room][2]:.3f}, T v3 {T[room][1]:.3f}")
        for lab in ("label_v3", "label_v1"):
            q = R[(R.room == room) & R.day.isin(CLASS_DAYS_)][lab]
            w = R[(R.room == room) & R.day.isin(WE)][lab]
            note(f"    {lab}: class days class/unsure/none {(q == 'class').sum()}/{(q == 'unsure').sum()}/{(q == 'none').sum()}; "
                 f"weekend class/unsure {(w == 'class').sum()}/{(w == 'unsure').sum()} of {len(w)}")
        q = R[(R.room == room) & R.day.isin(CLASS_DAYS_)]
        none_p = q[q.label_v3 == "none"][["day", "period", "value_x"]]
        note("    none periods: " + ", ".join(f"{a[5:]} {b}限 {c:.2f}" for a, b, c in none_p.values))
    # break check with v3 labels
    lab = R.set_index(["room", "day", "period"])["label_v3"]
    for room, n in ROOMS.items():
        a1, a0 = [], []
        for day in CLASS_DAYS_:
            for t0, kp, kn in BREAKS:
                msk = (d == day) & (sec >= hm(t0) * 3600) & (sec < hm(t0) * 3600 + 600)
                before = lab[(room, day, kp)] if kp else "none"
                after = lab[(room, day, kn)] if kn else "none"
                val = U[n][msk].mean()
                if "class" in (before, after):
                    a1.append(val)
                elif before == "none" and after == "none":
                    a0.append(val)
        pv = mannwhitneyu(a1, a0, alternative="greater").pvalue if a0 and a1 else float("nan")
        note(f"  break check {room}: next to class {2 ** np.median(a1):.2f} (n={len(a1)}), no class either side "
             f"{(2 ** np.median(a0)) if a0 else float('nan'):.2f} (n={len(a0)}), p={pv:.4f}")

    # figure: 3 rooms x 7 days x 5 periods
    COLR = {"class": C2, "unsure": "#fde0cf", "none": "#e4e4e4"}
    days = WE + CLASS_DAYS_
    fig, ax = plt.subplots(figsize=(13, 3.9))
    gap = 5.7
    for r_i, room in enumerate(ROOMS):
        for i, day in enumerate(days):
            for k in range(1, 6):
                row = R[(R.room == room) & (R.day == day) & (R.period == k)].iloc[0]
                x = i * gap + (k - 1) + (0.6 if i >= 2 else 0)
                ax.add_patch(mpatches.Rectangle((x, r_i), 0.94, 0.9, color=COLR[row.label_v3]))
                ax.text(x + 0.47, r_i + 0.45, f"{row.value_x:.2f}", ha="center", va="center", fontsize=7.4,
                        color="white" if row.label_v3 == "class" else INK)
    for i, day in enumerate(days):
        x0 = i * gap + (0.6 if i >= 2 else 0)
        ax.text(x0 + 2.45, -0.18, DAY_JA[day], ha="center", va="bottom", fontsize=9.5)
        for k in range(1, 6):
            ax.text(x0 + k - 0.53, 3.0, f"{k}", ha="center", va="top", fontsize=7.5, color=INK2)
    ax.plot([2 * gap - 0.1, 2 * gap - 0.1], [-0.1, 2.95], color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(-0.2, len(days) * gap + 0.6); ax.set_ylim(3.25, -0.65)
    ax.set_yticks([0.45, 1.45, 2.45])
    ax.set_yticklabels([f"{r}（{f} 階、ノード {n}）" for (r, n), f in zip(ROOMS.items(), (2, 3, 4))], fontsize=9.5)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.legend(handles=[mpatches.Patch(color=COLR[k], label=v) for k, v in (("class", "授業あり（人がいる）"), ("unsure", "判定できない"), ("none", "授業なし"))],
               loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_doc_rooms")
    return R


# ---------------------------------------------------------------- every link with variant 3 (method of t23_links_periods.py)
def links_v3():
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
    import t17_explain3d as E
    from t14_locations import NODE_INFO
    from t18_raw_table import ORDER, node_label
    import warnings
    warnings.filterwarnings("ignore")
    import t23_links_periods as T23
    from t23_links_periods import matrix, axes_labels
    from mlfeat import TT_CORE
    R, Tt, links = T23.compute()          # windows stamped at their first sample (mlfeat.ALIGN)
    S = T23.summary(R, Tt, links)
    R.to_csv(os.path.join(HERE, "t24_links_periods.csv"), index=False)
    S.to_csv(os.path.join(HERE, "t24_links_summary.csv"), index=False)
    U = S[S.usable]
    c = U["class_days_reaction_max_ev_we"]; cls = R[R.day.isin(CLASS_DAYS_) & R.link.isin(U.link)]
    we = R[~R.day.isin(CLASS_DAYS_) & R.link.isin(U.link)]
    note(f"[links v3] usable {len(U)} of {len(S)}; reactions {int(c.sum())} of {len(U) * 25}; weekend (leave one day out) "
         f"{int((we.label_max_ev_we_loo == 'reaction').sum())} of {len(we)}; links >=1 {int((c > 0).sum())}, >=13 {int((c >= 13).sum())}, "
         f"none {int((c == 0).sum())}; nodata periods {(cls.label_max_ev_we == 'nodata').mean():.1%}")
    # (1) count matrix
    fig, ax = plt.subplots(figsize=(9.6, 8.6))
    cmap = LinearSegmentedColormap.from_list("c", ["#fff4ec", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"])
    M = matrix(S, "class_days_reaction_max_ev_we")
    A = M.values.astype(float)
    ax.imshow(np.where(A >= 0, A, np.nan), cmap=cmap, vmin=0, vmax=25, aspect="equal")
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            v = A[i, j]
            if i == j:
                ax.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#d8d8d8"))
            elif np.isnan(v):
                continue
            elif v < 0:
                ax.text(j, i, "×", ha="center", va="center", fontsize=7, color="#b0b0b0")
            else:
                ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7.5, color="white" if v >= 14 else INK)
    axes_labels(ax, fs=8)
    ax.set_xlabel("受け取るノード", fontsize=10); ax.set_ylabel("送るノード", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_doc_links_count")
    # (2) 3-D, 11/24, same-floor links
    day = "2026-11-24"
    fig = plt.figure(figsize=(16, 3.9))
    W = 1 / 5
    for i, (a, b) in enumerate(TT_CORE):
        p = i + 1
        ax = fig.add_axes([i * W, 0.0, W, 0.86])
        E.building(ax, label_rooms=False, floor_labels="left" if i == 0 else None)
        q = R[(R.day == day) & (R.period == p) & R.link.isin(U.link)].set_index("link")["label_max_ev_we"]
        pairs = {}
        for Lk, lab in q.items():
            u, v = map(int, Lk.split("-"))
            if NODE_INFO[u][0] != NODE_INFO[v][0]:
                continue
            pairs.setdefault(tuple(sorted((u, v))), []).append(lab)
        n_line = 0
        for (u, v), labs in pairs.items():
            nr = labs.count("reaction")
            if nr == 0:
                if all(x == "nodata" for x in labs):
                    continue
                E.link(ax, u, v, color="#c8c8c8", lw=0.7, zorder=5)
            else:
                n_line += 1
                strong = nr == 2 or len(labs) == 1
                E.link(ax, u, v, color=C2 if strong else "#f7a774", lw=3.0 if strong else 1.8, zorder=6, solid_capstyle="round")
        for f in (2, 3, 4):
            E.draw_nodes(ax, f, s=55, fs=5.5)
        E.limits(ax, left=60 if i == 0 else 10, right=10)
        ax.set_anchor("N")
        nall = int((q == "reaction").sum())
        ax.set_title(f"{p} 限（{a}〜{b}）反応あり {nall} 本", fontsize=10.5, loc="left")
    save(fig, "fig_doc_links_3d")
    note("[links v3] figures written")


# ---------------------------------------------------------------- missing values (section 10)
def missing_numbers(t, X):
    from common import category
    cat = category(pd.DatetimeIndex(t))
    S = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv"))
    usable = list(S[S.usable].link)
    Xs, _ = select_links(X)
    note(f"[missing] blank cells {X.isna().values.mean():.1%}; values per row {int(X.notna().sum(1).min())}-{int(X.notna().sum(1).max())}")
    for name, cols in (("123 links", list(Xs.columns)), (f"{len(usable)} usable links", usable)):
        nan = sliding_sd(X[cols]).isna().values
        note(f"  NaN windows, {name}: all {nan.mean():.1%}, weekday day {nan[cat == 'weekday_day'].mean():.1%}, "
             f"weekend day {nan[cat == 'weekend_day'].mean():.1%}, night {nan[cat == 'night'].mean():.1%}")
    rec = X.notna().values
    note(f"  received (212 links): weekday day {rec[cat == 'weekday_day'].mean():.0%}, weekend day {rec[cat == 'weekend_day'].mean():.0%}, "
         f"night {rec[cat == 'night'].mean():.0%}")


def main():
    t, X = load_rssi()
    fig_raw3days(t, X)
    fig_activity(t, X)
    presence_and_breaks(t)
    hmm_fig(t)
    dbscan_fig(t)
    fig_threshold(t, X)
    rooms_v3()
    links_v3()
    missing_numbers(t, X)
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()

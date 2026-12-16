"""
t55: is the standard deviation (SD) of a window a suitable indicator? RSSI sheet only, three weeks (11/21-12/11), the 148
links usable in all three weeks (three_weeks.py). The two-week version is in old_versions/two_weeks_analysis/.

Every indicator is computed on the same windows as the judgement: 17 samples (about 10 min), moved by one sample, stamped
at the first sample, at least 5 valid values.
  SD      standard deviation (ddof 1), floored at 0.3 dB  (the indicator in use)
  MSD     mean |change between consecutive samples| inside the window (at least 4 pairs)
  RANGE   max - min
  IQR     75th - 25th percentile
  LEVEL   |window mean - median of the previous hour (100 samples, at least 30)|  (a change of level, not of spread)
  LOSS    share of the 17 samples that were not received
Window groups (class days = the 15 weekdays):
  quiet   11/22 and 12/06 (Sundays) 9:00-18:40, windows wholly inside (no booking at all in the 13 rooms those days)
  night   1:00-5:00 of all 21 days, windows wholly inside
  class   class days, windows wholly inside periods 1-5
  break   class days, windows that overlap a 10-min break (10:40-10:50, 15:00-15:10, 16:50-17:00)
Checks per link and indicator:
  AUC     probability that a window of group A has a larger value than one of group B (ties count half); 0.5 = no
          difference. class vs quiet and break vs quiet should be high; night vs quiet (two times without people)
          should stay near 0.5.
  ties    share of the quiet windows that have the most common value of the link (a coarse indicator has many ties)
  count   Spearman correlation between the indicator and the number of valid samples in the quiet windows
For SD also: among the windows judged "reaction" (t53, SD > 1.1 T) in class time, the share that fall to T or below when
the one sample farthest from the window median is left out (a reaction made by a single sample).

Output fig_sd_check (.png/.pdf), t55_sd_numbers.txt, t55_sd_auc.csv
"""
import os

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

import three_weeks as W
import mlfeat
from common import save

N = W.Notes(os.path.join(W.HERE, "t55_sd_numbers.txt"))
IND = ["SD", "MSD", "RANGE", "IQR", "LEVEL", "LOSS"]
IND_JA = {"SD": "標準\n偏差", "MSD": "連続差\nの平均", "RANGE": "最大\n−最小", "IQR": "四分位\n範囲", "LEVEL": "直前1時間\nからのずれ",
          "LOSS": "受信でき\nない割合"}
L = W.L


def pct(x):
    return f"{100 * x:.2f} %"


def indicators(Y):
    r = mlfeat.roll(Y, L, 5)
    cnt = r.count()
    ok = cnt >= 5
    out = {"SD": r.std().clip(lower=0.3)}
    Dabs = Y.diff().abs().shift(-1)                      # pair (t, t+1) stamped at t; window pairs t .. t+15
    out["MSD"] = mlfeat.roll(Dabs, L - 1, 4).mean()
    out["RANGE"] = r.max() - r.min()
    out["IQR"] = r.quantile(0.75) - r.quantile(0.25)
    prev = Y.rolling(100, min_periods=30).median().shift(1)
    out["LEVEL"] = (r.mean() - prev).abs()
    out["LOSS"] = 1 - cnt / L
    for k in out:
        out[k] = out[k].where(ok).values if k != "LOSS" else out[k].values.copy()
    out["LOSS"][len(Y) - L + 1:] = np.nan                # incomplete windows at the end
    return out, cnt.values


def check_quantile(Y, out):
    """spot check of the forward rolling quantile against a direct computation"""
    rng = np.random.default_rng(0)
    y = Y.values
    for _ in range(200):
        i, j = rng.integers(0, len(y) - L), rng.integers(0, y.shape[1])
        w = y[i:i + L, j]
        w = w[np.isfinite(w)]
        if len(w) < 5:
            continue
        iqr = np.percentile(w, 75) - np.percentile(w, 25)
        assert abs(iqr - out["IQR"][i, j]) < 1e-9, (i, j, iqr, out["IQR"][i, j])
        assert abs(max(np.std(w, ddof=1), 0.3) - out["SD"][i, j]) < 1e-9
    N("[check] rolling IQR and SD equal a direct computation on 200 random windows: True")


def groups(J):
    d, s = J["d"], J["sec"]
    inside = lambda a, b: (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
    cls = np.isin(d, W.CLASS_DAYS)
    brk = np.zeros(len(d), bool)
    for a, b in (("10:40", "10:50"), ("15:00", "15:10"), ("16:50", "17:00")):
        brk |= (s < W.hm(b)) & (s + W.WIN > W.hm(a))
    return {"quiet": np.isin(d, W.QUIET_DAYS) & inside("09:00", "18:40"),
            "night": inside("01:00", "05:00"),
            "class": cls & np.any([inside(a, b) for p, (a, b) in W.PERIODS.items() if p <= 5], axis=0),
            "break": cls & brk}


def auc(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return np.nan
    return stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))


def single_sample(Y, J, links, G):
    """reaction windows in class time decided by one sample"""
    idx = [list(J["links"]).index(k) for k in links]
    lab = J["lab"][:, idx]
    T = J["T"][idx].astype(float)
    y = Y.values
    res = {}
    for g in ("class", "break", "night", "quiet"):
        res[g] = _single(y, lab, T, G[g])
        N(f"[SD] reaction windows in {g}: {res[g][0]}; fall to T or below without their single farthest sample: {res[g][1]} "
          f"({pct(res[g][1] / max(res[g][0], 1))})")
    return res


def _single(y, lab, T, G):
    tot = one = 0
    for j in range(y.shape[1]):
        rows = np.where(G[:len(y) - L + 1] & (lab[:len(y) - L + 1, j] == 2))[0]
        if not len(rows):
            continue
        Wn = sliding_window_view(y[:, j], L)[rows]            # (n, 17)
        med = np.nanmedian(Wn, 1, keepdims=True)
        far = np.nanargmax(np.where(np.isfinite(Wn), np.abs(Wn - med), -1), 1)
        Wo = Wn.copy()
        Wo[np.arange(len(rows)), far] = np.nan
        sd = np.clip(np.nanstd(Wo, 1, ddof=1), 0.3, None)
        tot += len(rows)
        one += int((sd <= T[j]).sum())
    return tot, one


def main():
    t, X = W.data()
    J = W.judgement()
    links = list(J["links"][J["all"]])
    Y = X[links]
    out, cnt = indicators(Y)
    check_quantile(Y, out)
    G = groups(J)
    N("[groups] windows per link: " + ", ".join(f"{k} {m.sum()}" for k, m in G.items()))
    rows = []
    for k in IND:
        V = out[k]
        for j, lk in enumerate(links):
            q = V[G["quiet"], j]
            fin = q[np.isfinite(q)]
            vals, c = np.unique(fin, return_counts=True) if len(fin) else (np.array([]), np.array([0]))
            rho = stats.spearmanr(fin, cnt[G["quiet"], j][np.isfinite(q)]).statistic if len(fin) > 20 and fin.std() > 0 else np.nan
            rows.append(dict(indicator=k, link=lk,
                             auc_class_quiet=auc(V[G["class"], j], q), auc_break_quiet=auc(V[G["break"], j], q),
                             auc_break_class=auc(V[G["break"], j], V[G["class"], j]), auc_night_quiet=auc(V[G["night"], j], q),
                             ties=c.max() / max(c.sum(), 1), rho_count=rho))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(W.HERE, "t55_sd_auc.csv"), index=False, float_format="%.4f")
    for k in IND:
        a = A[A.indicator == k]
        N(f"[{k}] AUC class vs quiet: median {a.auc_class_quiet.median():.3f}, links >= 0.7 {pct((a.auc_class_quiet >= 0.7).mean())}; "
          f"break vs quiet {a.auc_break_quiet.median():.3f}; break vs class {a.auc_break_class.median():.3f}; "
          f"night vs quiet {a.auc_night_quiet.median():.3f} (|AUC-0.5| > 0.1 in {pct((a.auc_night_quiet.sub(0.5).abs() > 0.1).mean())}); "
          f"ties in quiet median {pct(a.ties.median())}; Spearman with the valid count median {a.rho_count.median():.3f}")
    # how alike SD and the others are on the same windows
    m = G["class"] | G["quiet"]
    for k in IND[1:]:
        r = [stats.spearmanr(out["SD"][m, j], out[k][m, j], nan_policy="omit").statistic for j in range(len(links))]
        N(f"[alike] Spearman SD vs {k} on the class and quiet windows, median over links {np.nanmedian(r):.3f}")
    # SD floor and the level of the link
    q = out["SD"][G["quiet"]]
    N(f"[SD] quiet windows at the floor 0.3 dB: {pct(np.nanmean(q <= 0.3 + 1e-9))}")
    lev = np.nanmean(Y.values, 0)
    sdq = np.nanmedian(q, 0)
    N(f"[SD] median SD of the quiet windows against the level of the link: Pearson r {np.corrcoef(lev, sdq)[0, 1]:.3f}; "
      f"median SD of the quiet windows over links: median {np.median(sdq):.3f} dB, range {sdq.min():.3f}-{sdq.max():.3f} "
      "(a threshold per link is needed)")
    single_sample(Y, J, links, G)
    figure(A)
    N.save()


def figure(A):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
    cols = [("auc_class_quiet", "授業中と予約のない日曜の昼", "#d0632b"), ("auc_break_quiet", "休み時間と予約のない日曜の昼", "#7a3b9c"),
            ("auc_night_quiet", "夜（1〜5 時）と予約のない日曜の昼", "#7f8c99")]
    x = np.arange(len(IND))
    for i, (c, lab, col) in enumerate(cols):
        data = [A[A.indicator == k][c].dropna().values for k in IND]
        bp = ax[0 if i < 2 else 1].boxplot(data, positions=x + (i % 2 - 0.5) * 0.36 if i < 2 else x, widths=0.3, patch_artist=True,
                                           showfliers=False, medianprops=dict(color="black"))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.75, edgecolor=col)
        ax[0 if i < 2 else 1].plot([], [], "s", color=col, label=lab, ms=9)
    for a in ax[:2]:
        a.axhline(0.5, color="#555555", lw=0.8, ls="--")
        a.set_xticks(x)
        a.set_xticklabels([IND_JA[k] for k in IND], fontsize=9)
        a.set_ylabel("AUC（リンクごと）")
        a.set_ylim(0.2, 1.0)
        a.legend(fontsize=9.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    t = [A[A.indicator == k].ties.median() * 100 for k in IND]
    ax[2].bar(x, t, color="#9aa4b1")
    for xi, v in zip(x, t):
        ax[2].text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=9)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([IND_JA[k] for k in IND], fontsize=9)
    ax[2].set_ylabel("いちばん多い値と同じ窓の割合（%）")
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    for a, s in zip(ax, "abc"):
        a.text(-0.12, 1.1, f"({s})", transform=a.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_sd_check")


if __name__ == "__main__":
    main()

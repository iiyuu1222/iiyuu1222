"""
t54: the raw measurements of the three weeks (11/21-12/11) and their statistical properties. RSSI sheet only.
(The two-week version wrote fig_raw2w_*; kept, also in old_versions/two_weeks_analysis/.)

What is described
  - what was measured: nodes, directed links, sampling, values, missing samples (reception);
  - the raw 36-s values of four links chosen in t56 (8->9, 13->11, 15->16, 3->4) on a quiet Sunday and three Tuesdays;
  - statistics of the links usable in all three weeks (t23 rule in each week, 148 links), compared between
      quiet daytime : Sundays 11/22 and 12/06, 9:00-18:40 (no booking at all in the 13 rooms; the other weekend days had
                      bookings)
      class daytime : the 15 class days, 9:00-18:40
      nights        : 1:00-5:00 of all 21 days
    level, spread, successive differences, skewness, lag-1 autocorrelation, day-to-day drift, missing runs.
Percentages are written with two decimals.

Output fig_raw3w_series, fig_raw3w_stats (.png/.pdf), t54_raw_numbers.txt
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t54_raw_numbers.txt"))
SHOW = ["8-9", "13-11", "15-16", "3-4"]
SHOW_NAME = {"8-9": "8→9（2 階：中央の廊下→教室 5251）", "13-11": "13→11（3 階：教室 5351→中央の廊下）",
             "15-16": "15→16（4 階：中央の廊下→教室 5451）", "3-4": "3→4（2 階：東端→北東の廊下、研究室側）"}
SHOW_DAYS = ["2026-11-22", "2026-11-24", "2026-12-01", "2026-12-08"]
C_QUIET, C_CLASS = "#2a6fb0", "#d0632b"


def pct(x):
    return f"{100 * x:.2f} %"


def masks(t):
    d = np.asarray(t.strftime("%Y-%m-%d"))
    s = np.asarray(t.hour * 3600 + t.minute * 60 + t.second)
    day = (s >= W.hm("09:00")) & (s < W.hm("18:40"))
    return d, s, {"quiet": np.isin(d, W.QUIET_DAYS) & day, "class": np.isin(d, W.CLASS_DAYS) & day,
                  "night": (s >= W.hm("01:00")) & (s < W.hm("05:00"))}


def describe(t, X, J):
    d, s, M = masks(t)
    N("[measured] nodes 18 (6 per floor on floors 2-4); one sample per link every 36 s; "
      f"{len(t)} samples from {t[0]} to {t[-1]} (21 days, 2,400 a day)")
    v = X.values
    fin = np.isfinite(v)
    N(f"[measured] directed links that appear in the sheet: {X.shape[1]} (week 1 {int(np.isfinite(v[np.isin(d, W.W1)]).any(0).sum())}, "
      f"week 2 {int(np.isfinite(v[np.isin(d, W.W2)]).any(0).sum())}, week 3 {int(np.isfinite(v[np.isin(d, W.W3)]).any(0).sum())}); a value is the received signal strength in dBm, "
      f"integers only: {bool(np.all(np.mod(v[fin], 1) == 0))}; range {np.nanmin(v):.0f} to {np.nanmax(v):.0f} dBm; "
      "no value = the packet was not received")
    for wk, days in (("week 1", W.W1), ("week 2", W.W2), ("week 3", W.W3)):
        r = fin[np.isin(d, days)].mean(0)
        r = r[r > 0]
        N(f"[reception] {wk}: links received at least once {len(r)}; reception >= 99 % {int((r >= .99).sum())}, >= 90 % {int((r >= .9).sum())}, "
          f">= 50 % {int((r >= .5).sum())}, < 10 % {int((r < .1).sum())}; mean over links {pct(r.mean())}")
    use = J["links"][J["all"]]
    N(f"[links] usable in all three weeks (t23 rule in each week): {len(use)}; the statistics below are over these links")
    Y = X[use]
    y = Y.values
    lev = np.nanmean(y, 0)
    rec = np.isfinite(y).mean(0)
    N(f"[level] mean level per link: median {np.median(lev):.2f} dBm, range {lev.min():.2f} to {lev.max():.2f}; "
      f"reception per link: median {pct(np.median(rec))}, min {pct(rec.min())}")
    pairs = {}
    for i, lk in enumerate(use):
        a, b = lk.split("-")
        if f"{b}-{a}" in set(use):
            pairs[W.pair_key(lk)] = abs(lev[i] - lev[list(use).index(f"{b}-{a}")])
    N(f"[level] both directions usable: {len(pairs)} pairs; |level a->b - level b->a| median {np.median(list(pairs.values())):.2f} dB, "
      f"90th percentile {np.percentile(list(pairs.values()), 90):.2f} dB")
    # spread around the median of the same hour (slow changes from hour to hour and day to day are taken out)
    hour = np.asarray(t.strftime("%Y-%m-%d %H"))
    Z = pd.DataFrame(y).groupby(hour).transform("median").values
    z = y - Z
    out = {}
    for k, m in M.items():
        sd = np.nanstd(z[m], 0, ddof=1)
        out[k] = sd
        N(f"[spread] {k}: SD of the values minus the median of the same hour, per link: median {np.median(sd):.3f} dB, quartiles "
          f"{np.percentile(sd, 25):.3f}-{np.percentile(sd, 75):.3f}")
    r = np.corrcoef(lev, out['quiet'])[0, 1]
    N(f"[spread] quiet SD against the level of the link: Pearson r {r:.3f}")
    N(f"[spread] links whose spread is larger in class daytime than in quiet daytime: {pct(np.mean(out['class'] > out['quiet']))}; "
      f"ratio class / quiet median {np.median(out['class'] / out['quiet']):.3f}")
    # successive differences
    dy = np.diff(y, axis=0)
    D = {}
    for k, m in M.items():
        q = np.abs(dy[m[1:] & m[:-1]])
        q = q[np.isfinite(q)]
        vals = np.arange(0, 8)
        D[k] = np.array([np.mean(q == x) for x in vals[:-1]] + [np.mean(q >= 7)])
        N(f"[diff] {k}: |change from the previous sample| 0 dB {pct(D[k][0])}, 1 dB {pct(D[k][1])}, 2 dB {pct(D[k][2])}, "
          f"3 dB {pct(D[k][3])}, 4 dB {pct(D[k][4])}, 5 dB {pct(D[k][5])}, 6 dB {pct(D[k][6])}, >= 7 dB {pct(D[k][7])}; "
          f">= 3 dB {pct(D[k][3:].sum())}")
    # skewness and autocorrelation
    SK, AC = {}, {}
    for k, m in M.items():
        sk, ac = [], []
        hm_ = hour[m]
        for j in range(y.shape[1]):
            q = z[m, j]
            sk.append(stats.skew(q[np.isfinite(q)]) if np.isfinite(q).sum() > 50 else np.nan)
            # lag-1 autocorrelation of the values minus their hourly median, inside the same hour
            a, b = q[:-1], q[1:]
            ok = np.isfinite(a) & np.isfinite(b) & (hm_[:-1] == hm_[1:])
            ac.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 50 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan)
        SK[k], AC[k] = np.array(sk), np.array(ac)
        N(f"[shape] {k}: skewness (values minus the hourly median) per link median {np.nanmedian(SK[k]):.3f} (negative = a tail of low values, i.e. drops); "
          f"lag-1 autocorrelation (values minus their hourly median) median {np.nanmedian(AC[k]):.3f}")
    N(f"[shape] links whose skewness is lower (more drops) in class daytime than in quiet daytime: "
      f"{pct(np.nanmean(SK['class'] < SK['quiet']))}; autocorrelation higher in class daytime: {pct(np.nanmean(AC['class'] > AC['quiet']))}")
    # drift
    med = pd.DataFrame(y).groupby(d).median()
    rng = (med.max() - med.min()).values
    N(f"[drift] daily median per link: range over the 21 days median {np.median(rng):.2f} dB, 90th percentile {np.percentile(rng, 90):.2f} dB")
    mw = {w: np.nanmedian(y[np.isin(d, days)], 0) for w, days in W.WEEKS.items()}
    for a, b in (("w1", "w2"), ("w2", "w3"), ("w1", "w3")):
        N(f"[drift] |median {a} - median {b}| per link: median {np.median(np.abs(mw[a] - mw[b])):.2f} dB, "
          f"links that moved by >= 3 dB {int((np.abs(mw[a] - mw[b]) >= 3).sum())}")
    # missing runs
    miss = ~np.isfinite(y)
    runs = []
    for j in range(y.shape[1]):
        x = np.r_[0, miss[:, j].astype(int), 0]
        st, en = np.where(np.diff(x) == 1)[0], np.where(np.diff(x) == -1)[0]
        runs.append(en - st)
    runs = np.concatenate(runs)
    N(f"[missing] runs of missing samples on these links: {len(runs)}; 1 sample {pct(np.mean(runs == 1))}, 2-5 {pct(np.mean((runs >= 2) & (runs <= 5)))}, "
      f"6-16 {pct(np.mean((runs >= 6) & (runs <= 16)))}, 17 or more {pct(np.mean(runs >= 17))} (a window of 17 samples needs 5 valid)")
    for k, m in M.items():
        N(f"[missing] {k}: share of missing samples {pct(miss[m].mean())}")
    return dict(lev=lev, rec=rec, out=out, D=D, SK=SK, AC=AC, use=use)


def fig_series(t, X):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    d = np.asarray(t.strftime("%Y-%m-%d"))
    hrs = t.hour + t.minute / 60 + t.second / 3600
    fig, axes = plt.subplots(len(SHOW), len(SHOW_DAYS), figsize=(19.5, 10.5), sharex=True)
    for i, lk in enumerate(SHOW):
        x = X[lk].values
        lo, hi = np.nanpercentile(x, 0.2), np.nanpercentile(x, 99.8)
        for j, day in enumerate(SHOW_DAYS):
            ax = axes[i, j]
            m = (d == day) & (hrs >= 7) & (hrs < 21)
            if day in W.CLASS_DAYS:
                for a, b in W.PERIODS.values():
                    ax.axvspan(W.hm(a) / 3600, W.hm(b) / 3600, color="#eeeae2", lw=0, zorder=0)
            ax.plot(hrs[m], x[m], color="#2b2b2b", lw=0.6, zorder=2)
            miss = m & ~np.isfinite(x)
            ax.plot(hrs[miss], np.full(miss.sum(), lo - 1.2), "|", color="#c0262d", ms=4, zorder=3)
            ax.set_ylim(lo - 2, hi + 1.5)
            ax.set_xlim(7, 21)
            ax.set_xticks(range(7, 22, 2))
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(W.label_day(day) + ("　授業日" if day in W.CLASS_DAYS else "　予約なし"), fontsize=12, loc="left")
            if j == 0:
                ax.set_ylabel("受信信号強度（dBm）", fontsize=10)
            ax.text(0.01, 0.04, SHOW_NAME[lk].split("（")[0], transform=ax.transAxes, fontsize=10, va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
            if i == len(SHOW) - 1:
                ax.set_xlabel("時刻（時）", fontsize=10)
    fig.tight_layout(h_pad=2.2)
    save(fig, "fig_raw3w_series")


def fig_stats(R):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) successive differences
    x = np.arange(8)
    w = 0.38
    ax[0].bar(x - w / 2, R["D"]["quiet"] * 100, w, color=C_QUIET, label="予約のない日曜の昼（11/22・12/6）")
    ax[0].bar(x + w / 2, R["D"]["class"] * 100, w, color=C_CLASS, label="授業日の昼（15 日）")
    ax[0].set_yscale("log")
    ax[0].set_yticks([0.01, 0.1, 1, 10, 100])
    ax[0].set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax[0].set_ylim(0.01, 100)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([str(i) for i in range(7)] + ["7 以上"])
    ax[0].set_xlabel("直前の値からの変化の大きさ（dB）")
    ax[0].set_ylabel("割合（%）")
    ax[0].legend(fontsize=9, frameon=False)
    # (b) skewness
    for k, c, lab in (("quiet", C_QUIET, "予約のない日曜の昼"), ("class", C_CLASS, "授業日の昼")):
        ax[1].hist(R["SK"][k][np.isfinite(R["SK"][k])], bins=np.linspace(-3, 1.5, 37), color=c, alpha=0.6, label=lab)
    ax[1].axvline(0, color="#555555", lw=0.8)
    ax[1].set_xlabel("ゆがみ（歪度、負＝下がる方向に裾）")
    ax[1].set_ylabel("リンクの数")
    ax[1].legend(fontsize=9, frameon=False)
    # (c) spread against level
    ax[2].scatter(R["lev"], R["out"]["quiet"], s=14, color=C_QUIET, label="予約のない日曜の昼")
    ax[2].scatter(R["lev"], R["out"]["class"], s=14, color=C_CLASS, label="授業日の昼", marker="^")
    ax[2].set_xlabel("リンクの受信信号強度の平均（dBm）")
    ax[2].set_ylabel("同じ 1 時間の中央値からのばらつき（標準偏差、dB）")
    ax[2].legend(fontsize=9, frameon=False)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    for a, s in zip(ax, "abc"):
        a.text(-0.12, 1.04, f"({s})", transform=a.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_raw3w_stats")


def main():
    t, X = W.data()
    J = W.judgement()
    R = describe(t, X, J)
    fig_series(t, X)
    fig_stats(R)
    N.save()


if __name__ == "__main__":
    main()

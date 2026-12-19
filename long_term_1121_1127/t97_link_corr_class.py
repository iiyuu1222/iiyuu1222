"""
t97: the correlation of every pair of links (as t85) using only the class time: class days, inside periods 1-6.
For comparison the same pairs in the breaks of class days, in the same period times on Sat/Sun (few people), and at
night 1:00-5:00. RSSI sheet only, three weeks, the 199 links with >= 5 % of samples received (as t85).
Signals (per link, 36-s samples), as t85:
  level    the RSSI itself (dBm)
  change   RSSI minus the sample 36 s before
  sd       log of the 10-min SD of the window starting at the sample (17 samples, >= 5 received, floored at 0.3 dB);
           only windows wholly inside the time (period, break, night) are used, so a class-time window has no break in it
Times:
  class          class days, periods 1-6 (9:00-10:40, 10:50-12:30, 13:20-15:00, 15:10-16:50, 17:00-18:40, 18:50-20:30)
  break          class days, the breaks 8:30-9:00, 10:40-10:50, 12:30-13:20, 15:00-15:10, 16:50-17:00, 18:40-18:50
  weekend class  Sat/Sun, the same times as periods 1-6
  night          every day 1:00-5:00
Pearson correlation for every pair with >= 500 samples where both have a value. Pair kinds as t85.
Also the class time with the mean of each link in each day x period taken away (sd only), so that the differences
between periods and days (1st period busier than the 6th, one day busier than another) do not count.
Note: 18-7 holds the same values as 8-7 wherever both have one (a copy in the sheet; 18-7 is not one of the 148 links).

Output fig_link_corr_class (.png/.pdf), t97_link_corr_class_numbers.txt, t97_link_pairs_class.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t85_link_corr_all as T85
from common import save

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t97_link_corr_class_numbers.txt"))
KINDS, KIND_JA, SIGNALS, SIG_JA = T85.KINDS, T85.KIND_JA, T85.SIGNALS, T85.SIG_JA
TIMES = ["class", "break", "weekend class", "night"]
TIME_JA = {"class": "授業時間", "break": "休み時間", "weekend class": "土日の同じ時間", "night": "夜（1〜5時）"}
GAPS = [("08:30", "09:00"), ("10:40", "10:50"), ("12:30", "13:20"), ("15:00", "15:10"), ("16:50", "17:00"), ("18:40", "18:50")]


def pct(x):
    return f"{100 * x:.2f} %"


def inside(sec, spans, whole_window):
    """samples in any span; with whole_window the 10-min window starting at the sample must end inside the span too"""
    m = np.zeros(len(sec), bool)
    for a, b in spans:
        a_, b_ = W.hm(a), W.hm(b)
        m |= (sec >= a_) & ((sec + W.WIN <= b_) if whole_window else (sec < b_))
    return m


def main():
    t, X = W.data()
    X = X.astype(float)
    ncol0 = X.shape[1]
    keep = [c for c in X.columns if X[c].notna().mean() >= 0.05]
    X = X[keep]
    N(f"links (columns with >= 5 % of samples received): {len(keep)} of {ncol0}")
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second)
    wkd = np.isin(d, W.CLASS_DAYS)
    wke = np.isin(d, W.WEEKEND)
    per = list(W.PERIODS.values())
    masks = {}
    for whole in (False, True):
        masks[whole] = {"class": wkd & inside(sec, per, whole), "break": wkd & inside(sec, GAPS, whole),
                        "weekend class": wke & inside(sec, per, whole), "night": inside(sec, [("01:00", "05:00")], whole)}
    for tm in TIMES:
        N(f"{TIME_JA[tm]}: {int(masks[False][tm].sum())} samples, {int(masks[True][tm].sum())} windows wholly inside")
    sig = {"level": X.values, "change": X.diff().values,
           "sd": np.log(mlfeat.roll(X, W.L, W.MIN_VALID).std().clip(lower=W.FLOOR_DB).values)}
    iu = np.triu_indices(len(keep), 1)
    old = pd.read_csv(os.path.join(W.HERE, "t85_link_pairs_all.csv"))
    out = old[["a", "b", "kind", "dist_mid", "floor_gap_mid"]].copy()
    assert list(out.a) == list(np.array(keep)[iu[0]]) and list(out.b) == list(np.array(keep)[iu[1]])
    for s_ in SIGNALS:
        for tm in TIMES:
            r, n = T85.pair_corr(sig[s_][masks[s_ == "sd"][tm]])
            out[f"{s_}|{tm}"] = r[iu]
        out[f"{s_}|weekday day (t85)"] = old[f"{s_}|weekday day"]
        out[f"{s_}|class-night"] = out[f"{s_}|class"] - out[f"{s_}|night"]
        out[f"{s_}|class-weekend"] = out[f"{s_}|class"] - out[f"{s_}|weekend class"]
        out[f"{s_}|break-class"] = out[f"{s_}|break"] - out[f"{s_}|class"]
    out.to_csv(os.path.join(W.HERE, "t97_link_pairs_class.csv"), index=False, float_format="%.4f")
    N(f"pairs: {len(out)}")
    for s_ in SIGNALS:
        for tm in TIMES + ["weekday day (t85)"]:
            v = out[f"{s_}|{tm}"]
            N(f"[{s_}] {tm}: pairs {int(v.notna().sum())}, median {v.median():.3f}, mean {v.mean():.3f}, "
              f"|r| >= 0.3 {pct((v.abs() >= 0.3).mean())}, r >= 0.5 {pct((v >= 0.5).mean())}")
        for k in KINDS:
            z = out[out.kind == k]
            N(f"[{s_}]   {k} ({len(z)} pairs): " + ", ".join(f"{tm} {z[f'{s_}|{tm}'].mean():.3f}" for tm in TIMES + ["weekday day (t85)"])
              + f"; class minus night {z[f'{s_}|class-night'].mean():+.3f}, class minus weekend {z[f'{s_}|class-weekend'].mean():+.3f}, "
              f"break minus class {z[f'{s_}|break-class'].mean():+.3f}")
        top = out.sort_values(f"{s_}|class-night", ascending=False).head(10)
        N(f"[{s_}] pairs that move together most more in class time than at night: " +
          ", ".join(f"{r.a}&{r.b} ({r.kind}, {r[f'{s_}|class']:.2f} vs {r[f'{s_}|night']:.2f})" for _, r in top.iterrows()))
        top = out.sort_values(f"{s_}|class", ascending=False).head(10)
        N(f"[{s_}] highest in class time: " +
          ", ".join(f"{r.a}&{r.b} ({r.kind}, {r[f'{s_}|class']:.2f}; night {r[f'{s_}|night']:.2f})" for _, r in top.iterrows()))
    z = out[out.kind == "none"]
    for s_ in ("change", "sd"):
        rr = z[[f"{s_}|class-night", "dist_mid"]].dropna()
        N(f"[{s_}] pairs sharing no node: correlation of 'class minus night' with the distance between the link middles "
          f"{np.corrcoef(rr[f'{s_}|class-night'], rr.dist_mid)[0, 1]:.3f}; near (< 60 map units) {rr[rr.dist_mid < 60][f'{s_}|class-night'].mean():+.3f}, "
          f"far (>= 150) {rr[rr.dist_mid >= 150][f'{s_}|class-night'].mean():+.3f}")
    # class time with the mean of each link in each day x period taken away: only the moves inside a period are left
    cm = masks[True]["class"]
    pid = np.full(len(sec), -1)
    for j, (a, b) in enumerate(per):
        pid[(sec >= W.hm(a)) & (sec + W.WIN <= W.hm(b))] = j
    g = pd.Series(d[cm]).astype(str) + "_" + pd.Series(pid[cm]).astype(str)
    S = pd.DataFrame(sig["sd"][cm])
    Sd = (S - S.groupby(g.values).transform("mean")).values
    r, n = T85.pair_corr(Sd)
    out["sd|class within period"] = r[iu]
    v = out["sd|class within period"]
    N(f"[sd] class within period (mean of each day x period taken away): median {v.median():.3f}, mean {v.mean():.3f}, "
      f"|r| >= 0.3 {pct((v.abs() >= 0.3).mean())}")
    for k in KINDS:
        N(f"[sd]   {k}: class within period {out[out.kind == k]['sd|class within period'].mean():.3f} (class {out[out.kind == k]['sd|class'].mean():.3f})")
    top = out.sort_values("sd|class within period", ascending=False).head(10)
    N("[sd] highest in class within period: " + ", ".join(f"{r.a}&{r.b} ({r.kind}, {r['sd|class within period']:.2f})" for _, r in top.iterrows()))
    out.to_csv(os.path.join(W.HERE, "t97_link_pairs_class.csv"), index=False, float_format="%.4f")
    # senders 8, 11, 12, 13, 15, 16 (the block seen in t85)
    blk = {"8", "11", "12", "13", "15", "16"}
    inb = out.a.str.split("-").str[0].isin(blk) & out.b.str.split("-").str[0].isin(blk)
    for tm in TIMES:
        N(f"[sd] pairs whose senders are both in 8/11/12/13/15/16 ({int(inb.sum())} pairs): {tm} mean {out[inb][f'sd|{tm}'].mean():.3f}; "
          f"other pairs {out[~inb][f'sd|{tm}'].mean():.3f}")
    figure(out, keep)
    N.save()


def figure(out, keep):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig = plt.figure(figsize=(19, 11))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.32, width_ratios=[1.25, 1, 1, 1])
    floor = {**{x: 2 for x in (3, 4, 6, 7, 8, 9)}, **{x: 3 for x in (10, 11, 12, 13, 18, 22)}, **{x: 4 for x in (14, 15, 16, 17, 23, 24)}}
    order = sorted(keep, key=lambda l: (floor[int(l.split("-")[0])], int(l.split("-")[0]), int(l.split("-")[1])))
    idx = {l: i for i, l in enumerate(order)}
    for r_, (col, ttl) in enumerate((("sd|class", "(a) 10分の揺れの相関：授業時間"), ("sd|break", "(e) 10分の揺れの相関：休み時間"))):
        a_ = fig.add_subplot(gs[r_, 0])
        Mx = np.full((len(order), len(order)), np.nan)
        for a, b, v in zip(out.a, out.b, out[col]):
            Mx[idx[a], idx[b]] = Mx[idx[b], idx[a]] = v
        im = a_.imshow(Mx, cmap="RdBu_r", vmin=-0.5, vmax=0.5, interpolation="nearest")
        senders = [int(l.split("-")[0]) for l in order]
        ticks = [i for i in range(len(order)) if i == 0 or senders[i] != senders[i - 1]]
        a_.set_xticks(ticks); a_.set_xticklabels([str(senders[i]) for i in ticks], fontsize=6.5)
        a_.set_yticks(ticks); a_.set_yticklabels([str(senders[i]) for i in ticks], fontsize=6.5)
        a_.set_xlabel("リンク（送る側のノードの番号の順、2→3→4階）", fontsize=9)
        fig.colorbar(im, ax=a_, fraction=0.045)
        a_.set_title(ttl, fontsize=10.5, loc="left")
    cols = {"class": "#d0632b", "break": "#7a3b9a", "weekend class": "#6f9fd8", "night": "#9aa4b1"}
    for c_, (s_, tag) in enumerate((("level", "(b)"), ("change", "(c)"), ("sd", "(d)"))):
        a_ = fig.add_subplot(gs[0, c_ + 1])
        xs = np.arange(len(KINDS))
        wb = 0.8 / len(TIMES)
        for j, tm in enumerate(TIMES):
            v = [out[out.kind == k][f"{s_}|{tm}"].mean() for k in KINDS]
            a_.bar(xs + (j - (len(TIMES) - 1) / 2) * wb, v, wb, color=cols[tm], label=TIME_JA[tm])
        a_.axhline(0, color="#111111", lw=0.8)
        a_.set_xticks(xs); a_.set_xticklabels([KIND_JA[k] for k in KINDS], fontsize=8)
        a_.set_ylabel("相関の平均")
        a_.set_title(f"{tag} {SIG_JA[s_]}", fontsize=10.5, loc="left")
        if c_ == 0:
            a_.legend(frameon=False, fontsize=8.5)
    for c_, s_ in enumerate(("change", "sd")):
        a_ = fig.add_subplot(gs[1, c_ + 1])
        z = out[out.kind == "none"].dropna(subset=[f"{s_}|class-night"])
        a_.scatter(z.dist_mid, z[f"{s_}|class-night"], s=3, color="#2f6db3", alpha=0.3)
        bins = np.arange(0, z.dist_mid.max() + 30, 30)
        cen = 0.5 * (bins[1:] + bins[:-1])
        mm = [z[(z.dist_mid >= lo) & (z.dist_mid < hi)][f"{s_}|class-night"].mean() for lo, hi in zip(bins[:-1], bins[1:])]
        a_.plot(cen, mm, "-o", color="#d0632b", ms=4, lw=2, label="30きざみの平均")
        a_.axhline(0, color="#111111", lw=0.8)
        a_.set_ylim(-0.3, 0.5)
        a_.set_xlabel("2本のリンクの真ん中どうしの距離（地図の単位）")
        a_.set_ylabel("相関：授業時間 − 夜")
        a_.legend(frameon=False, fontsize=8.5)
        a_.set_title(f"({'fg'[c_]}) ノードを共有しない組：{SIG_JA[s_]}", fontsize=10.5, loc="left")
    a_ = fig.add_subplot(gs[1, 3])
    for tm in TIMES:
        v = out[f"sd|{tm}"].dropna()
        a_.hist(v, bins=np.arange(-0.6, 1.01, 0.05), histtype="step", lw=2, color=cols[tm], label=TIME_JA[tm], density=True)
    a_.set_xlabel("10分の揺れの相関（すべての組）"); a_.set_ylabel("割合（密度）")
    a_.legend(frameon=False, fontsize=8.5)
    a_.set_title("(h) 10分の揺れの相関の分布", fontsize=10.5, loc="left")
    for a_ in fig.axes:
        if a_.get_label() != "<colorbar>":
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    save(fig, "fig_link_corr_class")


if __name__ == "__main__":
    main()

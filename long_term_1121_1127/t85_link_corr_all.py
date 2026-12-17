"""
t85: the correlation of EVERY pair of links (all columns of the RSSI sheet with data, not only the 148 usable links),
for three signals and three kinds of time. RSSI sheet only, three weeks.
Signals (per link, 36-s samples):
  level    the RSSI itself (dBm)
  change   RSSI minus the sample 36 s before (none if either is missing)
  sd       the 10-min SD of the window starting at the sample (17 samples, >= 5 received, floored at 0.3 dB), as log
Times:
  weekday day   class days 9:00-18:40 (people about)
  weekend day   Sat/Sun 9:00-18:40 (few people)
  night         every day 1:00-5:00 (nobody)
Pearson correlation for every pair with >= 500 samples where both have a value.
Pair kinds: the two directions of the same two nodes (reciprocal), same sender, same receiver, sharing one node,
nothing shared. Also: floors of the four ends, and the distance between the middles of the two links on the map.
"People effect" of a pair = its correlation on weekday days minus at night.

Output fig_link_corr_all (.png/.pdf), t85_link_corr_numbers.txt, t85_link_pairs_all.csv (every pair, every correlation)
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t85_link_corr_numbers.txt"))
MIN_N = 500
KINDS = ["reciprocal", "same sender", "same receiver", "share node", "none"]
KIND_JA = {"reciprocal": "同じ2台の\n両方向", "same sender": "送る側が\n同じ", "same receiver": "受ける側が\n同じ",
           "share node": "ノードを\n1台共有", "none": "共有なし"}
SIGNALS = ["level", "change", "sd"]
SIG_JA = {"level": "受信の強さそのもの", "change": "36秒ごとの変化", "sd": "10分の揺れ（log SD）"}
TIMES = ["weekday day", "weekend day", "night"]
TIME_JA = {"weekday day": "平日の昼", "weekend day": "土日の昼", "night": "夜（1〜5時）"}


def pct(x):
    return f"{100 * x:.2f} %"


def pair_corr(A):
    """pairwise Pearson with missing values; returns r (k x k) and n (k x k)"""
    M = np.isfinite(A).astype(np.float64)
    Z = np.where(np.isfinite(A), A, 0.0)
    n = M.T @ M
    sx = Z.T @ M
    sxx = (Z * Z).T @ M
    sxy = Z.T @ Z
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx ** 2 / n
        r = cov / np.sqrt(vx * vx.T)
    r[n < MIN_N] = np.nan
    return r, n


def kind(a, b):
    sa, ra = a.split("-")
    sb, rb = b.split("-")
    if sa == rb and ra == sb:
        return "reciprocal"
    if sa == sb:
        return "same sender"
    if ra == rb:
        return "same receiver"
    if {sa, ra} & {sb, rb}:
        return "share node"
    return "none"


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
    wke = ~wkd & np.isin(d, [x for x in sum(W.WEEKS.values(), []) if x not in W.CLASS_DAYS])
    day = (sec >= W.hm("09:00")) & (sec < W.hm("18:40"))
    night = (sec >= W.hm("01:00")) & (sec < W.hm("05:00"))
    masks = {"weekday day": wkd & day, "weekend day": wke & day, "night": night}
    sig = {"level": X.values, "change": X.diff().values,
           "sd": np.log(mlfeat.roll(X, W.L, W.MIN_VALID).std().clip(lower=W.FLOOR_DB).values)}
    nodes = pd.read_csv(os.path.join(W.HERE, "building_nodes.csv")).set_index("node")
    iu = np.triu_indices(len(keep), 1)
    out = pd.DataFrame({"a": np.array(keep)[iu[0]], "b": np.array(keep)[iu[1]]})
    out["kind"] = [kind(a, b) for a, b in zip(out.a, out.b)]

    def mid(l):
        s_, r_ = (int(x) for x in l.split("-"))
        return (nodes.loc[s_].x + nodes.loc[r_].x) / 2, (nodes.loc[s_].y + nodes.loc[r_].y) / 2, (nodes.loc[s_].floor + nodes.loc[r_].floor) / 2
    mids = {l: mid(l) for l in keep}
    out["dist_mid"] = [float(np.hypot(mids[a][0] - mids[b][0], mids[a][1] - mids[b][1])) for a, b in zip(out.a, out.b)]
    out["floor_gap_mid"] = [abs(mids[a][2] - mids[b][2]) for a, b in zip(out.a, out.b)]
    for s_ in SIGNALS:
        for tm in TIMES:
            r, n = pair_corr(sig[s_][masks[tm]])
            out[f"{s_}|{tm}"] = r[iu]
            out[f"n|{s_}|{tm}"] = n[iu].astype(int)
    for s_ in SIGNALS:
        out[f"{s_}|people"] = out[f"{s_}|weekday day"] - out[f"{s_}|night"]
    out.drop(columns=[c for c in out.columns if c.startswith("n|")]).to_csv(os.path.join(W.HERE, "t85_link_pairs_all.csv"), index=False, float_format="%.4f")
    N(f"pairs: {len(out)}; with a correlation on weekday days (level): {int(out['level|weekday day'].notna().sum())}")
    for s_ in SIGNALS:
        for tm in TIMES:
            v = out[f"{s_}|{tm}"]
            N(f"[{s_}] {tm}: median {v.median():.3f}, mean {v.mean():.3f}, |r| >= 0.3 {pct((v.abs() >= 0.3).mean())}, r >= 0.5 {pct((v >= 0.5).mean())}")
        for k in KINDS:
            z = out[out.kind == k]
            N(f"[{s_}]   {k} ({len(z)} pairs): weekday day {z[f'{s_}|weekday day'].mean():.3f}, weekend day {z[f'{s_}|weekend day'].mean():.3f}, "
              f"night {z[f'{s_}|night'].mean():.3f}; weekday minus night {z[f'{s_}|people'].mean():+.3f}")
        top = out.sort_values(f"{s_}|people", ascending=False).head(10)
        N(f"[{s_}] pairs that move together most more on weekday days than at night: " +
          ", ".join(f"{r.a}&{r.b} ({r.kind}, {r[f'{s_}|weekday day']:.2f} vs {r[f'{s_}|night']:.2f})" for _, r in top.iterrows()))
    z = out[out.kind == "none"]
    for s_ in ("change", "sd"):
        rr = z[[f"{s_}|people", "dist_mid"]].dropna()
        N(f"[{s_}] pairs sharing no node: correlation of 'weekday minus night' with the distance between the link middles "
          f"{np.corrcoef(rr[f'{s_}|people'], rr.dist_mid)[0, 1]:.3f}; near (< 60 map units) {rr[rr.dist_mid < 60][f'{s_}|people'].mean():+.3f}, "
          f"far (>= 150) {rr[rr.dist_mid >= 150][f'{s_}|people'].mean():+.3f}")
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
    for r_, (s_, tm, ttl) in enumerate((("sd", "weekday day", "(a) 10分の揺れの相関：平日の昼"), ("sd", "people", "(e) 10分の揺れの相関：平日の昼 − 夜"))):
        a_ = fig.add_subplot(gs[r_, 0])
        Mx = np.full((len(order), len(order)), np.nan)
        col = f"{s_}|{tm}"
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
    panels = [("level", "(b)"), ("change", "(c)"), ("sd", "(d)")]
    for c_, (s_, tag) in enumerate(panels):
        a_ = fig.add_subplot(gs[0, c_ + 1])
        xs = np.arange(len(KINDS))
        for j, (tm, colr) in enumerate((("weekday day", "#d0632b"), ("weekend day", "#6f9fd8"), ("night", "#9aa4b1"))):
            v = [out[out.kind == k][f"{s_}|{tm}"].mean() for k in KINDS]
            a_.bar(xs + (j - 1) * 0.27, v, 0.27, color=colr, label=TIME_JA[tm])
        a_.axhline(0, color="#111111", lw=0.8)
        a_.set_xticks(xs); a_.set_xticklabels([KIND_JA[k] for k in KINDS], fontsize=8)
        a_.set_ylabel("相関の平均")
        a_.set_title(f"{tag} {SIG_JA[s_]}", fontsize=10.5, loc="left")
        if c_ == 0:
            a_.legend(frameon=False, fontsize=8.5)
    for c_, s_ in enumerate(("change", "sd")):
        a_ = fig.add_subplot(gs[1, c_ + 1])
        z = out[out.kind == "none"].dropna(subset=[f"{s_}|people"])
        a_.scatter(z.dist_mid, z[f"{s_}|people"], s=3, color="#2f6db3", alpha=0.3)
        bins = np.arange(0, z.dist_mid.max() + 30, 30)
        cen = 0.5 * (bins[1:] + bins[:-1])
        mm = [z[(z.dist_mid >= lo) & (z.dist_mid < hi)][f"{s_}|people"].mean() for lo, hi in zip(bins[:-1], bins[1:])]
        a_.plot(cen, mm, "-o", color="#d0632b", ms=4, lw=2, label="30きざみの平均")
        a_.axhline(0, color="#111111", lw=0.8)
        a_.set_ylim(-0.3, 0.5)
        a_.set_xlabel("2本のリンクの真ん中どうしの距離（地図の単位）")
        a_.set_ylabel("相関：平日の昼 − 夜")
        a_.legend(frameon=False, fontsize=8.5)
        a_.set_title(f"({'fg'[c_]}) ノードを共有しない組：{SIG_JA[s_]}", fontsize=10.5, loc="left")
    a_ = fig.add_subplot(gs[1, 3])
    for s_, colr in (("level", "#9aa4b1"), ("change", "#2f6db3"), ("sd", "#d0632b")):
        v = out[f"{s_}|weekday day"].dropna()
        a_.hist(v, bins=np.arange(-0.6, 1.01, 0.05), histtype="step", lw=2, color=colr, label=SIG_JA[s_], density=True)
    a_.set_xlabel("相関（平日の昼、すべての組）"); a_.set_ylabel("割合（密度）")
    a_.legend(frameon=False, fontsize=8.5)
    a_.set_title("(h) すべての組の相関の分布", fontsize=10.5, loc="left")
    for a_ in fig.axes:
        if a_.get_label() != "<colorbar>":
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    save(fig, "fig_link_corr_all")


if __name__ == "__main__":
    main()

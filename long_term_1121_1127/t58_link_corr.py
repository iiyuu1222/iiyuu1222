"""
t58: how links change together. RSSI sheet only, three weeks (11/21-12/11), the 148 links usable in all three weeks
(three_weeks.py). The two-week version is in old_versions/two_weeks_analysis/.

The absolute level of a link says little about the state (it differs from link to link), so only the CHANGE is used:
  change  = value - value of the previous sample (36 s before); none if either sample is missing.
1. Links that moved at the same time
   A link "moves" at a sample when |change| >= 3 dB (3.30 % of the samples on the quiet Sundays 11/22 and 12/06, 7.72 % on class
   days; t54). For each pair of links, on class days 9:00-18:40: the number of samples where both moved, and the lift
   = P(both) / (P(one) x P(other)) (1 = as often as by chance).
2. Is the correlation of the changes usually stable, and where does it break?
   For each pair, the Pearson correlation of the changes inside each hour (100 samples, at least 60 with both).
   Usual = the 84 night hours 1:00-5:00 of the 21 days. An hour "breaks" for a pair when its correlation is above
   usual mean + 3 x usual SD (SD floored at 0.05).
Kinds of pairs: both directions of one pair of nodes, same sender, same receiver, sharing another node, nothing shared.
Also: whether the two links pass over a common room (ellipse of t30, 13 rooms of the reservation screens).

Output fig_link_corr (.png/.pdf), t58_link_corr_numbers.txt, t58_pairs.csv
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t58_link_corr_numbers.txt"))
KINDS = ["reciprocal", "same sender", "same receiver", "share node", "none"]
KIND_JA = {"reciprocal": "同じ 2 台の\n両方向", "same sender": "送る側が\n同じ", "same receiver": "受ける側が\n同じ",
           "share node": "ほかに 1 台\n共通", "none": "共通の\nノードなし"}
MOVE = 3


def pct(x):
    return f"{100 * x:.2f} %"


def kind(a, b):
    s1, r1 = a.split("-")
    s2, r2 = b.split("-")
    if s1 == r2 and r1 == s2:
        return "reciprocal"
    if s1 == s2:
        return "same sender"
    if r1 == r2:
        return "same receiver"
    if {s1, r1} & {s2, r2}:
        return "share node"
    return "none"


def main():
    t, X = W.data()
    J = W.judgement()
    links = list(J["links"][J["all"]])
    n = len(links)
    D = X[links].diff()
    Dv = D.values
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second)
    iu = np.triu_indices(n, 1)
    K = np.array([kind(links[i], links[j]) for i, j in zip(*iu)])
    R = W.rooms_over(links)
    inroom = np.zeros((n, len(R)), bool)
    for k, (room, c) in enumerate(R.items()):
        inroom[c, k] = True
    common = (inroom.astype(int) @ inroom.T.astype(int))[iu] > 0
    N(f"[pairs] links {n}, pairs {len(K)}: " + ", ".join(f"{k} {(K == k).sum()}" for k in KINDS) +
      f"; pairs passing over a common room {common.sum()}")

    # 1. moving together
    day = (sec >= W.hm("09:00")) & (sec < W.hm("18:40"))
    for name, m in (("class days 9:00-18:40", np.isin(d, W.CLASS_DAYS) & day), ("quiet Sundays 11/22, 12/06 9:00-18:40", np.isin(d, W.QUIET_DAYS) & day)):
        A = np.abs(Dv[m]) >= MOVE
        ok = np.isfinite(Dv[m])
        both_ok = ok.astype(int).T @ ok.astype(int)
        co = A.astype(int).T @ A.astype(int)
        p = A.sum(0) / np.maximum(ok.sum(0), 1)
        exp = np.outer(p, p) * both_ok
        lift = np.where(exp > 0, co / np.maximum(exp, 1e-9), np.nan)
        N(f"[move] {name}: samples where a link moved (|change| >= {MOVE} dB): {pct(A.sum() / ok.sum())}")
        for k in KINDS:
            sel = K == k
            N(f"[move]   {k}: lift median {np.nanmedian(lift[iu][sel]):.3f}, pairs with lift >= 3 and >= 20 joint moves "
              f"{int(((lift[iu] >= 3) & (co[iu] >= 20))[sel].sum())} of {sel.sum()}")
        if name.startswith("class"):
            L1, C1 = lift[iu], co[iu]
    big = (L1 >= 3) & (C1 >= 20)
    shared = {}
    for (i, j), b in zip(zip(*iu), big):
        if not b:
            continue
        sn = set(links[i].split("-")) & set(links[j].split("-"))
        for x in (sn if sn else {"なし"}):
            shared[x] = shared.get(x, 0) + 1
    places = pd.read_csv(os.path.join(W.HERE, "building_nodes.csv")).set_index("node")
    N("[move] class days, shared node of the pairs that moved together: " + ", ".join(
        f"{k} ({places.place_ja[int(k)] if k != 'なし' else '共通なし'}) {v}" for k, v in sorted(shared.items(), key=lambda x: -x[1])))
    N(f"[move] class days: pairs that moved together (lift >= 3, >= 20 joint moves) {big.sum()}; of these over a common room "
      f"{pct(common[big].mean())} (all pairs {pct(common.mean())})")
    P = pd.DataFrame({"a": [links[i] for i in iu[0]], "b": [links[j] for j in iu[1]], "kind": K, "common_room": common,
                      "joint_moves_class": C1, "lift_class": L1})
    top = P[P.joint_moves_class >= 20].sort_values("lift_class", ascending=False)
    N("[move] class days, top 15 pairs by lift (at least 20 joint moves): " + "; ".join(
        f"{r.a} & {r.b} ({r.kind}, lift {r.lift_class:.1f}, {r.joint_moves_class} times)" for r in top.head(15).itertuples()))
    # without the pairs that share a node
    top2 = top[top.kind == "none"]
    N("[move] class days, top 10 pairs that share no node: " + "; ".join(
        f"{r.a} & {r.b} (lift {r.lift_class:.1f}, {r.joint_moves_class} times, common room {r.common_room})" for r in top2.head(10).itertuples()))

    # 2. hourly correlation
    blk = np.asarray(t.strftime("%Y-%m-%d %H"))
    blocks = list(dict.fromkeys(blk))
    Rr = np.full((len(blocks), len(K)), np.nan, np.float32)
    for b, key in enumerate(blocks):
        Rr[b] = D[blk == key].corr(min_periods=60).values[iu]
    bday = np.array([k[:10] for k in blocks])
    bh = np.array([int(k[11:]) for k in blocks])
    night = (bh >= 1) & (bh < 5)
    nn = np.isfinite(Rr[night]).sum(0)
    enough = nn >= 20                                    # a usual value needs at least 20 night hours with data
    mu = np.where(enough, np.nanmean(Rr[night], 0), np.nan)
    sd = np.where(enough, np.maximum(np.nanstd(Rr[night], 0), 0.05), np.nan)
    N(f"[corr] pairs with at least 20 night hours of data (others left out of the breaks): {enough.sum()} of {len(K)}")
    N(f"[corr] hours: {len(blocks)}; usual (nights 1-5 h, {night.sum()} hours): mean correlation per pair median {np.nanmedian(mu):.3f}, "
      f"SD per pair median {np.nanmedian(np.where(enough, np.nanstd(Rr[night], 0), np.nan)):.3f} (about 1 / sqrt(100) = 0.1 for unrelated changes)")
    for k in KINDS:
        N(f"[corr]   {k}: usual mean median {np.nanmedian(mu[K == k]):.3f}, 10-90 % {np.nanpercentile(mu[K == k], 10):.3f} to "
          f"{np.nanpercentile(mu[K == k], 90):.3f}")
    brk = Rr > (mu + 3 * sd)[None, :]
    valid = np.isfinite(Rr) & enough[None, :]
    share = np.where(valid.sum(1) > 0, (brk & valid).sum(1) / np.maximum(valid.sum(1), 1), np.nan)
    cls = np.isin(bday, W.CLASS_DAYS)
    we = np.isin(bday, W.WEEKEND)
    prof = {}
    for name, m in (("class days", cls), ("weekend", we), ("quiet Sundays", np.isin(bday, W.QUIET_DAYS))):
        prof[name] = np.array([np.nanmean(share[m & (bh == h)]) for h in range(24)])
        N(f"[corr] {name}: share of pairs whose hour breaks, by hour: " + ", ".join(f"{h} {pct(v)}" for h, v in enumerate(prof[name])))
    dayb = cls & (bh >= 9) & (bh < 19)
    frac = np.nanmean(np.where(valid[dayb], brk[dayb], np.nan), 0)
    nday = valid[dayb].sum(0)
    N(f"[corr] class days 9-19 h: hours per pair {dayb.sum()}; pairs with at least 50 hours of data {int((nday >= 50).sum())} (the lists below use only these)")
    for k in KINDS:
        N(f"[corr] class days 9-19 h, hours broken per pair, {k}: median {pct(np.nanmedian(frac[K == k]))}, mean {pct(np.nanmean(frac[K == k]))}")
    for c in (True, False):
        N(f"[corr] class days 9-19 h, hours broken per pair, {'over a common room' if c else 'no common room'}: mean {pct(np.nanmean(frac[common == c]))}")
    N(f"[corr] usual nights themselves (by construction about 0.1-0.5 %): {pct(np.nanmean(share[night]))}")
    P["usual_mean_r"] = mu
    P["usual_sd_r"] = np.where(enough, np.nanstd(Rr[night], 0), np.nan)
    P["hours_broken_class_day"] = frac
    P.to_csv(os.path.join(W.HERE, "t58_pairs.csv"), index=False, float_format="%.4f")
    P["hours_class_day"] = nday
    top3 = P[(P.kind == "none") & (P.hours_class_day >= 50)].sort_values("hours_broken_class_day", ascending=False)
    N("[corr] pairs sharing no node, most often broken on class days 9-19 h: " + "; ".join(
        f"{r.a} & {r.b} ({pct(r.hours_broken_class_day)} of {r.hours_class_day} h, common room {r.common_room})" for r in top3.head(10).itertuples()))
    top4 = P[(P.hours_class_day >= 50)].sort_values("hours_broken_class_day", ascending=False)
    N("[corr] all pairs, most often broken on class days 9-19 h: " + "; ".join(
        f"{r.a} & {r.b} ({r.kind}, {pct(r.hours_broken_class_day)} of {r.hours_class_day} h)" for r in top4.head(10).itertuples()))
    figure(mu, K, prof, frac, common, shared, places)
    N.save()


def figure(mu, K, prof, frac, common, shared, places):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, axs = plt.subplots(2, 2, figsize=(16, 10.5))
    ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    data = [mu[K == k][np.isfinite(mu[K == k])] for k in KINDS]
    bp = ax[0].boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
    for b in bp["boxes"]:
        b.set(facecolor="#9aa4b1", alpha=0.8)
    ax[0].axhline(0, color="#555555", lw=0.8, ls="--")
    ax[0].set_xticks(range(1, 6))
    ax[0].set_xticklabels([KIND_JA[k] for k in KINDS], fontsize=9)
    ax[0].set_ylabel("ふだん（夜 1〜5 時）の変化の相関の平均")
    h = np.arange(24)
    for name, c, lab in (("class days", "#d0632b", "授業日（15 日）"), ("weekend", "#2a6fb0", "土日（6 日）")):
        ax[1].plot(h, prof[name] * 100, "-o", color=c, ms=4, lw=1.6, label=lab)
    for a, b in W.PERIODS.values():
        ax[1].axvspan(W.hm(a) / 3600, W.hm(b) / 3600, color="#eeeae2", lw=0, zorder=0)
    ax[1].axvspan(1, 4.9, color="#dbe7f3", lw=0, zorder=0)
    ax[1].text(2.95, 0.6, "ふだん\n（基準）", ha="center", va="center", fontsize=10,
               color="#2d4a6b", transform=ax[1].get_xaxis_transform())
    ax[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    ax[1].set_xlim(0, 23.5)
    ax[1].set_xticks(range(0, 24, 2))
    ax[1].set_xlabel("時刻（その 1 時間の始め、時）")
    ax[1].set_ylabel("ふだんの相関から外れた組の割合（%）")
    cats = [(KIND_JA[k].replace("\n", ""), np.nanmean(frac[K == k]) * 100) for k in KINDS]
    cats += [("同じ部屋の上を通る", np.nanmean(frac[common]) * 100), ("同じ部屋なし", np.nanmean(frac[~common]) * 100)]
    y = np.arange(len(cats))
    ax[2].barh(y, [v for _, v in cats], color=["#9aa4b1"] * 5 + ["#d0632b", "#2a6fb0"])
    for yi, (_, v) in zip(y, cats):
        ax[2].text(v + 0.1, yi, f"{v:.2f}", va="center", fontsize=9)
    ax[2].set_yticks(y)
    ax[2].set_yticklabels([c for c, _ in cats], fontsize=9)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("授業日 9〜19 時に外れた時間の割合（%、組の平均）")
    items = sorted(shared.items(), key=lambda x: -x[1])
    lab = [f"{k}（{places.place_ja[int(k)].split('（')[0]}、{places.floor[int(k)]} 階）" if k != "なし" else "共通のノードなし" for k, _ in items]
    y = np.arange(len(items))
    ax[3].barh(y, [v for _, v in items], color=["#7a3b9c" if k != "なし" else "#9aa4b1" for k, _ in items])
    for yi, (_, v) in zip(y, items):
        ax[3].text(v + 0.2, yi, str(v), va="center", fontsize=9)
    ax[3].set_yticks(y)
    ax[3].set_yticklabels(lab, fontsize=9)
    ax[3].invert_yaxis()
    ax[3].set_xlabel("いっしょに動いた組（授業日 9:00〜18:40）のうち、そのノードを共有する数")
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    for a, s in zip(ax, "abcd"):
        a.text(-0.1, 1.03, f"({s})", transform=a.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_link_corr")


if __name__ == "__main__":
    main()

"""
t83: the inverse way. Instead of one classifier per room, a FORWARD model says how each room in use moves each link's
value against its threshold, and the rooms of a test period are found by inverting it: which of the 2^12 = 4096
combinations of the 12 rooms (class or not) best explains the link values observed in that period?

Link values (relative to the threshold T, no future of the same day, as t81 "past 100" with one T for all weeks):
  for each of the 148 links, log(SD/T) of the 10-min windows inside the period (sd) and of the break BEFORE the period
  (brk) = 296 values; standardised on the training periods; a missing value = its training median.
Forward model (fitted on the training weeks, ridge, lambda 5 on the room effects):
  value(link, period) = base(link, period number 1-6) + sum over rooms r of w(link, r) * x_r + noise(link)
  x_r = 1 class, 0.5 other booking or part of the period, 0 no booking. noise SD per link from the training residuals.
Inversion (per test period): log-likelihood of every combination x in {0,1}^12 = -sum_link (residual / SD)^2 / (2 tau).
  tau (how much the links are trusted, as they are not independent) is chosen inside the training weeks by
  leave-one-day-out (grid 1, 3, 10, 30, 100), never on the test week.
  flat prior   every combination equally likely (radio only)
  with prior   each room independently in use with its share of class in that period in the training weeks (the "no
               radio" answer of t72, clipped to 0.05-0.95)
  P(room r in use) = sum of the posterior over the combinations with x_r = 1; answer 1 if >= 0.5.
Compared with: no radio, and a direct per-room logistic regression (t72 settings) on the same 296 values.
Tests: all five (1+2 -> 3, 1+3 -> 2, 2+3 -> 1, 1 -> 2, 1 -> 3); scored on class / no-booking room-periods.
Scores: 0/1 accuracy, within-period AUC, and the share of periods where every scored room is right.

Output fig_inverse (.png/.pdf), t83_inverse_numbers.txt, t83_inverse.csv, t83_room_effects.csv
"""
import itertools
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t81_no_future as T81
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t83_inverse_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
COMBOS = np.array(list(itertools.product([0, 1], repeat=len(ROOMS))), dtype=float)   # 4096 x 12
TAUS = [1, 3, 10, 30, 100]
LAMBDA = 5.0
METHODS = ["usual", "direct", "inverse flat", "inverse prior"]
NAME = {"usual": "電波なし（時限の傾向）", "direct": "直接：部屋ごとのロジスティック回帰",
        "inverse flat": "逆問題：電波だけ", "inverse prior": "逆問題：電波＋時限の傾向"}


def pct(x):
    return f"{100 * x:.2f} %"


def fit_forward(Z, Xr, per):
    """ridge with period intercepts (not penalised) and room effects (penalised); returns base (6 x L), Wr (12 x L), sd (L)"""
    D = np.c_[np.eye(6)[per - 1], Xr]
    P = np.diag([0.0] * 6 + [LAMBDA] * Xr.shape[1])
    B = np.linalg.solve(D.T @ D + P, D.T @ Z)
    res = Z - D @ B
    sd = np.maximum(res.std(0), 0.2)
    return B[:6], B[6:], sd


def posterior(z, base_p, Wr, sd, tau, prior=None):
    pred = base_p[None, :] + COMBOS @ Wr
    ll = -0.5 * (((z[None, :] - pred) / sd[None, :]) ** 2).sum(1) / tau
    if prior is not None:
        pr = np.clip(prior, 0.05, 0.95)
        ll = ll + (COMBOS * np.log(pr) + (1 - COMBOS) * np.log(1 - pr)).sum(1)
    ll -= ll.max()
    w = np.exp(ll)
    w /= w.sum()
    return w @ COMBOS


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"])
    raw = X[links].values.astype(float)
    cols = np.where(J["all"])[0]
    meta, F = T81.features(J, raw, cols, J["T"].astype(float), 100)
    n = len(cols)
    V = np.c_[F[:, :n], F[:, 2 * n:]]                       # sd and brk (before) of the 148 links
    Y = T70.labels(S, meta)
    Xr = np.c_[[np.where(Y[r] == 1, 1.0, np.where(Y[r] == 0, 0.0, 0.5)) for r in ROOMS]].T
    per = meta.period.values
    days = meta.day.values
    rows, effects = [], []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        med = np.nanmedian(V[trm], 0)
        Vf = np.where(np.isfinite(V), V, med)
        mu, sg = Vf[trm].mean(0), Vf[trm].std(0) + 1e-9
        Z = (Vf - mu) / sg
        # tau by leave-one-day-out inside the training weeks
        score = {}
        for tau in TAUS:
            ll = 0.0
            for dd in np.unique(days[trm]):
                fit = trm & (days != dd)
                base, Wr, sd = fit_forward(Z[fit], Xr[fit], per[fit])
                for k in np.where(days == dd)[0]:
                    p = posterior(Z[k], base[per[k] - 1], Wr, sd, tau)
                    ok = np.array([Y[r][k] >= 0 for r in ROOMS])
                    yk = np.array([Y[r][k] for r in ROOMS])
                    pk = np.clip(p, 1e-3, 1 - 1e-3)
                    ll += (yk * np.log(pk) + (1 - yk) * np.log(1 - pk))[ok].sum()
            score[tau] = ll
        tau = max(score, key=score.get)
        base, Wr, sd = fit_forward(Z[trm], Xr[trm], per[trm])
        N(f"{'+'.join(train)} -> {test}: tau {tau} (held-out log-likelihood " + ", ".join(f"{k}: {v:.0f}" for k, v in score.items()) + ")")
        for j, room in enumerate(ROOMS):
            for i, l in enumerate(links[c] for c in cols):
                effects.append(dict(train="+".join(train), room=room, link=l, kind="sd", effect=Wr[j, i]))
                effects.append(dict(train="+".join(train), room=room, link=l, kind="brk", effect=Wr[j, n + i]))
        share = {r: {p: (Y[r][trm & (per == p)] == 1).mean() if (trm & (per == p) & (Y[r] >= 0)).any() else 0.5
                     for p in range(1, 7)} for r in ROOMS}
        te_idx = np.where(tem)[0]
        P_flat = np.array([posterior(Z[k], base[per[k] - 1], Wr, sd, tau) for k in te_idx])
        P_prior = np.array([posterior(Z[k], base[per[k] - 1], Wr, sd, tau,
                                      prior=np.array([share[r][per[k]] for r in ROOMS])) for k in te_idx])
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            ok = y[tem] >= 0
            if not tr.any() or not ok.any():
                continue
            yt = y[tem][ok]
            prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean()),
                    "direct": T72.radio_prob(V[tr], y[tr], V[tem]),
                    "inverse flat": P_flat[:, j], "inverse prior": P_prior[:, j]}
            for k, p in prob.items():
                for dd, pp, tt, pr in zip(days[tem][ok], per[tem][ok], yt, p[ok]):
                    rows.append(dict(train="+".join(train), test=test, room=room, day=dd, period=int(pp), truth=int(tt),
                                     method=k, prob=float(pr)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t83_inverse.csv"), index=False, float_format="%.4f")
    pd.DataFrame(effects).to_csv(os.path.join(W.HERE, "t83_room_effects.csv"), index=False, float_format="%.4f")
    summary(R)
    figure(R)
    N.save()


def scores(x):
    acc = ((x.prob >= 0.5).astype(int) == x.truth).mean()
    aucs = []
    for _, g in x.groupby(["train", "test", "room"]):
        if g.truth.nunique() == 2:
            aucs.append(T70.within(g.truth.values, g.prob.values, g.period.values))
    allright = x.assign(ok=(x.prob >= 0.5).astype(int) == x.truth).groupby(["train", "test", "day", "period"]).ok.all().mean()
    return acc, np.nanmean(aucs), allright


def summary(R):
    for sch, m_ in (("two weeks", R.train.str.contains(r"\+")), ("one week", ~R.train.str.contains(r"\+"))):
        for grp, g in (("all 12 rooms", R.room.notna()), ("node rooms", R.room.isin(NODE_ROOMS)), ("other rooms", ~R.room.isin(NODE_ROOMS))):
            for k in METHODS:
                acc, auc, allr = scores(R[m_ & g & (R.method == k)])
                N(f"[{sch}] {grp}: {k}: right {pct(acc)}, within-period AUC {auc:.3f}, periods with every scored room right {pct(allr)}")


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t83_inverse.csv"), dtype={"room": str})
    E = pd.read_csv(os.path.join(W.HERE, "t83_room_effects.csv"), dtype={"room": str})
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.42, wspace=0.25)
    cols = {"usual": "#ffffff", "direct": "#9aa4b1", "inverse flat": "#2f6db3", "inverse prior": "#d0632b"}
    groups = [("中にノードがある3部屋", R.room.isin(NODE_ROOMS)), ("ほかの9部屋", ~R.room.isin(NODE_ROOMS)), ("12部屋", R.room.notna())]
    x2 = R.train.str.contains(r"\+")
    for c_, (idx, lab, lo, hi) in enumerate(((0, "0/1 の正解率（%）", 0.6, 1.0), (1, "同じ時限どうしの AUC", 0.4, 0.9),
                                             (2, "時限ごとに、全部の部屋が当たった割合（%）", 0.0, 1.0))):
        a_ = fig.add_subplot(gs[0, c_])
        xs = np.arange(len(groups))
        for j, k in enumerate(METHODS):
            if idx == 1 and k == "usual":
                continue
            if idx == 2:
                v = [scores(R[x2 & m & (R.method == k)])[2] for _, m in groups]
            else:
                v = [scores(R[x2 & m & (R.method == k)])[idx] for _, m in groups]
            pos = xs + (j - 1.5) * 0.2
            a_.bar(pos, v, 0.2, color=cols[k], edgecolor="#555555" if k == "usual" else "none", hatch="//" if k == "usual" else None,
                   lw=0.8, label=NAME[k])
            for p_, v_ in zip(pos, v):
                a_.text(p_, v_ + 0.006, f"{v_:.2f}" if idx == 1 else f"{100 * v_:.0f}", ha="center", fontsize=8)
        if idx == 1:
            a_.axhline(0.5, color="#111111", lw=1, ls="--")
        a_.set_xticks(xs); a_.set_xticklabels([g for g, _ in groups], fontsize=9.5)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.1)
        a_.set_yticks(ticks); a_.set_yticklabels([f"{t_:.1f}" if idx == 1 else f"{int(round(100 * t_))}" for t_ in ticks])
        a_.set_title(f"({'abc'[c_]}) {lab}（2週で学習、3テスト）", fontsize=10.5, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        if c_ == 0:
            a_.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    # (d) room effects on the links (training weeks 1+2), sd values
    a_ = fig.add_subplot(gs[1, :])
    e = E[(E.train == "w1+w2") & (E.kind == "sd")]
    floor = {**{x: 2 for x in (3, 4, 6, 7, 8, 9)}, **{x: 3 for x in (10, 11, 12, 13, 18, 22)}, **{x: 4 for x in (14, 15, 16, 17, 23, 24)}}
    lk = sorted(e.link.unique(), key=lambda l: (sorted(floor[int(x)] for x in l.split("-")), [int(x) for x in l.split("-")]))
    Mx = e.pivot(index="room", columns="link", values="effect").reindex(index=ROOMS, columns=lk)
    im = a_.imshow(Mx.values, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    a_.set_yticks(range(len(ROOMS))); a_.set_yticklabels([f"{r}（ノード）" if r in NODE_ROOMS else r for r in ROOMS], fontsize=9)
    a_.set_xticks(range(len(lk))); a_.set_xticklabels(lk, rotation=90, fontsize=5)
    a_.set_xlabel("リンク（送る側−受ける側、両端の階の順に並べた）")
    a_.set_title("(d) 逆問題の順方向の模型：その部屋で授業があると、リンクの時限中の揺れ（閾値から）がどれだけ変わるか（第1・2週で学習、標準化した単位）",
                 fontsize=10.5, loc="left")
    cb = fig.colorbar(im, ax=a_, fraction=0.02)
    cb.set_label("赤＝揺れが増える")
    save(fig, "fig_inverse")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

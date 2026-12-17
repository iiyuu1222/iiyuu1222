"""
t75: does the t70 model of a room read THAT room, or only how busy its floor / the building is at that time?
For rooms without a node, 87 % of the best single values in t70 are break values (people moving before and after
the period) and about half of their link ends are the central corridor nodes. If the corridor only shows "the floor is
busy", the model of room A would score the class periods of room B (same floor) just as well as those of room A.

Test: per room A, the t70 logistic regression (148 links x sd, lev, brk; C = 0.05, balanced) trained on two weeks.
Its score on the test week is compared with the bookings of every room B, with the within-period AUC (only class and
no-booking periods of the same period number, so the time of day cannot help). Then:
  own          A's score vs A's bookings
  same floor   A's score vs the bookings of the other rooms on A's floor
  other floor  A's score vs the bookings of the rooms on other floors
and the sharpest test: only the periods where A and B differ (one has a class, the other has no booking at all),
how often A's score is higher when A has the class than when B has it, comparing only periods with the same period
number (1-6) so that the time of day cannot help (fixed 2026-12-17: the first version compared any periods, where
the time of day alone scores 71-85 %).
Training -> test: 1+2 -> 3, 1+3 -> 2, 2+3 -> 1.

Output fig_room_specific (.png/.pdf), t75_room_specific_numbers.txt, t75_room_specific.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t75_room_specific_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
SCHEMES = [s for s in T70.SCHEMES if len(s[0]) == 2]


def pct(x):
    return f"{100 * x:.2f} %"


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, _ = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    per = meta.period.values
    rows, pairs = [], []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        score = {}
        for a in ROOMS:
            y = Y[a]
            tr = trm & (y >= 0)
            score[a] = T72.radio_prob(F[tr], y[tr], F[tem])
        for a in ROOMS:
            for b in ROOMS:
                yb = Y[b][tem]
                ok = yb >= 0
                w = T70.within(yb[ok], score[a][ok], per[tem][ok])
                rows.append(dict(test=test, model=a, bookings=b, within_auc=w,
                                 kind="own" if a == b else ("same floor" if a[1] == b[1] else "other floor")))
                if a == b:
                    continue
                ya = Y[a][tem]
                # periods where exactly one of A, B has a class and the other has no booking at all, compared only
                # with periods of the same period number (otherwise the time of day alone scores well above 50 %)
                num = den = 0.0
                na = nb = 0
                for pp in range(1, 7):
                    mp = per[tem] == pp
                    sa = score[a][mp & (ya == 1) & (yb == 0)]
                    sb = score[a][mp & (yb == 1) & (ya == 0)]
                    if len(sa) and len(sb):
                        cmp = sa[:, None] - sb[None, :]
                        num += (cmp > 0).sum() + 0.5 * (cmp == 0).sum()
                        den += cmp.size
                        na += len(sa); nb += len(sb)
                if den:
                    pairs.append(dict(test=test, model=a, other=b, same_floor=a[1] == b[1], n_a=na, n_b=nb, n_pairs=den,
                                      share=num / den))
    R = pd.DataFrame(rows)
    Pp = pd.DataFrame(pairs)
    R.to_csv(os.path.join(W.HERE, "t75_room_specific.csv"), index=False, float_format="%.4f")
    Pp.to_csv(os.path.join(W.HERE, "t75_room_specific_pairs.csv"), index=False, float_format="%.4f")
    for grp, rooms in (("rooms with a node inside", NODE_ROOMS), ("other rooms", [r for r in ROOMS if r not in NODE_ROOMS])):
        x = R[R.model.isin(rooms)]
        N(f"{grp}: within-period AUC of the room's model against " +
          ", ".join(f"{k} bookings {x[x.kind == k].within_auc.mean():.3f} (n {x[x.kind == k].within_auc.notna().sum()})"
                    for k in ("own", "same floor", "other floor")))
        y = Pp[Pp.model.isin(rooms)]
        for sf, lab in ((True, "same floor"), (False, "other floor")):
            z = y[y.same_floor == sf]
            wt = (z.share * z.n_pairs).sum() / z.n_pairs.sum()
            N(f"{grp}: same period number, only the room or only another {lab} room has a class: the room's score is higher when "
              f"the room itself has it in {pct(wt)} of the pairs (room pairs {len(z)}, mean over room pairs {pct(z.share.mean())})")
    for a in ROOMS:
        x = R[R.model == a]
        own = x[x.kind == "own"].within_auc.mean()
        sf = x[x.kind == "same floor"].within_auc.mean()
        of = x[x.kind == "other floor"].within_auc.mean()
        z = Pp[(Pp.model == a) & Pp.same_floor]
        wt = (z.share * z.n_pairs).sum() / max(1, z.n_pairs.sum())
        N(f"  {a}{' (node inside)' if a in NODE_ROOMS else ''}: own {own:.3f}, same floor {sf:.3f}, other floor {of:.3f}; "
          f"only-one-has-class on the same floor: own higher {pct(wt)}")
    figure(R, Pp)
    N.save()


def figure(R=None, Pp=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t75_room_specific.csv"), dtype={"model": str, "bookings": str})
    M_ = R.groupby(["model", "bookings"]).within_auc.mean().unstack().reindex(index=ROOMS, columns=ROOMS)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(M_.values, cmap="RdBu_r", vmin=0.2, vmax=0.8)
    for i in range(len(ROOMS)):
        for j in range(len(ROOMS)):
            v = M_.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if abs(v - 0.5) > 0.2 else "#222222")
    lab = [f"{r}（ノード）" if r in NODE_ROOMS else r for r in ROOMS]
    ax.set_xticks(range(len(ROOMS))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(ROOMS))); ax.set_yticklabels(lab, fontsize=9)
    edges = [i - 0.5 for i in range(1, len(ROOMS)) if ROOMS[i][1] != ROOMS[i - 1][1]]
    for e in edges:
        ax.axhline(e, color="#111111", lw=1.5)
        ax.axvline(e, color="#111111", lw=1.5)
    ax.set_xlabel("この部屋の予約（授業あり／なし）と比べた")
    ax.set_ylabel("この部屋のために作ったモデル")
    ax.set_title("同じ時限どうしの AUC（2週で学習、3テストの平均）\n対角線＝自分の部屋。太線は階の区切り", fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("0.5＝見分けられない")
    fig.tight_layout()
    save(fig, "fig_room_specific")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

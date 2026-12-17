"""
t74: what do the three floors (2F-4F, links between floors) add? The t72/t73 room answer (class in this room now? 0/1)
with fewer links:
  room floor     only the links whose two nodes are both on the floor of the room (a one-floor, flat setup)
  same floor     every link whose two nodes are on the same floor (any floor), no link between floors
  between floors only the links between two floors
  all            all 148 links (as t72/t73)
Everything else as t72 (radio only, L2 logistic regression C = 0.05, balanced, 1 if probability >= 0.5, 12 rooms,
periods with other bookings left out, nothing tuned on the test) at two moments: 30 min after the period started
(t73, only data so far) and the whole period with both breaks (t72). Two weeks to train (3 tests) and one week (2 tests).
Also the share of links between floors among the 5 best single values of each room in t70.

Output fig_floors (.png/.pdf), t74_floors_numbers.txt, t74_floors_scores.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t73_room_realtime as T73
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t74_floors_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
FLOOR = {**{n: 2 for n in (3, 4, 6, 7, 8, 9)}, **{n: 3 for n in (10, 11, 12, 13, 18, 22)}, **{n: 4 for n in (14, 15, 16, 17, 23, 24)}}
SETS = ["room floor", "same floor", "between floors", "all"]
NAMES = {"room floor": "部屋の階のリンクだけ（平面）", "same floor": "同じ階どうしのリンクだけ（階をまたがない）",
         "between floors": "階をまたぐリンクだけ", "all": "全部（立体、148本）"}


def pct(x):
    return f"{100 * x:.2f} %"


def floors(link):
    a, b = (int(x) for x in str(link).split("-"))
    return FLOOR[a], FLOOR[b]


def run(meta, F, Y, links):
    n = len(links)
    fl = [floors(l) for l in links]
    rows = []
    for room in ROOMS:
        rf = int(room[1])
        keep = {"room floor": [i for i, (a, b) in enumerate(fl) if a == b == rf],
                "same floor": [i for i, (a, b) in enumerate(fl) if a == b],
                "between floors": [i for i, (a, b) in enumerate(fl) if a != b],
                "all": list(range(n))}
        for key, idx in keep.items():
            cols = idx + [n + i for i in idx] + [2 * n + i for i in idx]
            for train, test in SCHEMES:
                trm, tem = meta.week.isin(train).values, (meta.week == test).values
                y = Y[room]
                tr, te = trm & (y >= 0), tem & (y >= 0)
                if not tr.any() or not te.any():
                    continue
                p = T72.radio_prob(F[tr][:, cols], y[tr], F[te][:, cols])
                s_per = T72.share(y[tr], meta.period.values[tr], meta.period.values[te], y[tr].mean())
                rows.append(dict(set=key, n_links=len(idx), train="+".join(train), test=test, room=room,
                                 n=int(te.sum()), right=int(((p >= 0.5).astype(int) == y[te]).sum()),
                                 usual=int(((s_per >= 0.5).astype(int) == y[te]).sum())))
    return pd.DataFrame(rows)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    fl = [floors(l) for l in links]
    N(f"148 links: {sum(a == b for a, b in fl)} on one floor "
      + ", ".join(f"{f}F {sum(a == b == f for a, b in fl)}" for f in (2, 3, 4))
      + f"; {sum(a != b for a, b in fl)} between floors")
    out = []
    meta, F = T73.features_until(J, X, 30)
    out.append(run(meta, F, T70.labels(S, meta), links).assign(when="30 min"))
    meta, F, _ = T70.period_features(J, X)
    out.append(run(meta, F, T70.labels(S, meta), links).assign(when="whole period"))
    R = pd.concat(out, ignore_index=True)
    R.to_csv(os.path.join(W.HERE, "t74_floors_scores.csv"), index=False)
    for when in ("30 min", "whole period"):
        for sch in ("two weeks", "one week"):
            x = R[(R.when == when) & (R.train.str.contains(r"\+") == (sch == "two weeks"))]
            for grp, m in (("node rooms", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS)), ("all 12 rooms", x.room.notna())):
                z = x[m]
                base = z[z.set == "all"]
                N(f"[{when}, {sch}] {grp}: " + ", ".join(f"{k} {pct(z[z.set == k].right.sum() / z[z.set == k].n.sum())}" for k in SETS)
                  + f"; no radio {pct(base.usual.sum() / base.n.sum())}")
    x = R[(R.when == "30 min") & R.train.str.contains(r"\+")]
    for room in ROOMS:
        z = x[x.room == room]
        N(f"[30 min, two weeks]   {room}: " + ", ".join(
            f"{k} {pct(z[z.set == k].right.sum() / z[z.set == k].n.sum())} ({z[z.set == k].n_links.iloc[0]} links)" for k in SETS)
          + f"; no radio {pct(z[z.set == 'all'].usual.sum() / z[z.set == 'all'].n.sum())}")
    # the 5 best single values of each room in t70: on one floor or between floors?
    P = pd.read_csv(os.path.join(W.HERE, "t70_room_links.csv"), dtype={"room": str})
    vals = [str(v).split(":")[1].split(" ")[0] for c in ("f1", "f2", "f3", "f4", "f5") for v in P[c]]
    btw = sum(floors(l)[0] != floors(l)[1] for l in vals)
    N(f"t70 best 5 single values of every room and test: {btw} of {len(vals)} ({pct(btw / len(vals))}) are links between floors "
      f"(links between floors are {pct(sum(a != b for a, b in fl) / len(fl))} of the 148)")
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t74_floors_scores.csv"), dtype={"room": str})
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
    cols = {"room floor": "#c9c9c9", "same floor": "#9aa4b1", "between floors": "#6f9fd8", "all": "#d0632b"}
    groups = [("node rooms", "中にノードがある3部屋"), ("other rooms", "ほかの9部屋"), ("all 12 rooms", "12部屋の合計")]
    for a_, when, title in ((ax[0], "30 min", "時限が始まって30分の時点（それまでのデータだけ）"), (ax[1], "whole period", "時限の後の休み時間まで")):
        x = R[(R.when == when) & R.train.str.contains(r"\+")]
        xs = np.arange(3)
        wb = 0.17
        for j, k in enumerate(SETS + ["usual"]):
            v = []
            for g, _ in groups:
                z = x[(x.set == ("all" if k == "usual" else k)) & (x.room.isin(NODE_ROOMS) if g == "node rooms" else
                                                                   ~x.room.isin(NODE_ROOMS) if g == "other rooms" else x.room.notna())]
                v.append((z.usual.sum() if k == "usual" else z.right.sum()) / z.n.sum())
            pos = xs + (j - 2) * wb
            a_.bar(pos, v, wb, color="#ffffff" if k == "usual" else cols[k], edgecolor="#555555" if k == "usual" else "none",
                   hatch="//" if k == "usual" else None, lw=0.8, label="電波なし（時限の傾向だけ）" if k == "usual" else NAMES[k])
            for p_, v_ in zip(pos, v):
                a_.text(p_, v_ + 0.005, f"{100 * v_:.0f}", ha="center", fontsize=8.5)
        a_.set_xticks(xs); a_.set_xticklabels([g[1] for g in groups], fontsize=10)
        a_.set_ylim(0.6, 1.0)
        a_.set_yticks(np.arange(0.6, 1.01, 0.1)); a_.set_yticklabels([f"{int(round(100 * v))}" for v in np.arange(0.6, 1.01, 0.1)])
        a_.set_title(title + "（2週で学習）", fontsize=11.5, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].set_ylabel("授業があるか 0/1 の正解率（%）")
    ax[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_floors")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

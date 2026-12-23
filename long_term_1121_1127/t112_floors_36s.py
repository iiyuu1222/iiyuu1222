"""
t112: are the links between floors (縦リンク) needed? The answers every 36 s of pattern ① (weeks 1+2 -> 3), threshold
method with the samples received (t108 "received", T from the training weekends), with only part of the 148 links:
  room floor      only the links whose two nodes are both on the floor of the room (flat, one floor; per-room models only)
  same floor      every link whose two nodes are on the same floor, no link between floors
  between floors  only the links between two floors
  all             the 148 links
Floors of the nodes as t74. Logistic regression (per room) and the MLP (one network for the 12 rooms; not for "room
floor", whose links differ by room). Pattern ① only, as asked.

Output t112_floors_36s.csv, t112_floors_36s_numbers.txt
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t74_floors as T74
import t77_room01_models as T77
import t95_per_window as T95
import t108_T_train_weekends as T108

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t112_floors_36s_numbers.txt"))
OUT = os.path.join(W.HERE, "t112_floors_36s.csv")
ROOMS = T70.ROOMS


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    cols = [list(J["links"]).index(l) for l in links]
    train, test = ("w1", "w2"), "w3"
    Jp = dict(J)
    Tfull = J["T"].astype(float).copy()
    Tfull[cols] = T108.T_received(J, cols, T108.train_weekend(train))
    Jp["T"] = Tfull
    meta, F = T95.build(Jp, X, links)["window slide 3"]
    n = len(links)
    fl = [tuple(T74.FLOOR[int(v)] for v in l.split("-")) for l in links]
    def cols_of(idx):
        idx = np.asarray(idx)
        return np.r_[idx, n + idx, 2 * n + idx]
    sets = {"same floor": [i for i, (a, b) in enumerate(fl) if a == b],
            "between floors": [i for i, (a, b) in enumerate(fl) if a != b],
            "all": list(range(n))}
    N(f"links: same floor {len(sets['same floor'])}, between floors {len(sets['between floors'])}, all {n}")
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
    Y = {r: Yp[r][pidx] for r in ROOMS}
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    trm, tem = meta.week.isin(train).values, (meta.week == test).values
    rows = []
    for name in ["room floor", "same floor", "between floors", "all"]:
        Pm = None
        if name != "room floor":
            Pm = T77.deep_probs("mlp", F[:, cols_of(sets[name])], None, Ylab, trm, tem)
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            ok = y[tem] >= 0
            if not tr.any() or not ok.any():
                continue
            rf = int(room[1])
            idx = [i for i, (a, b) in enumerate(fl) if a == b == rf] if name == "room floor" else sets[name]
            c = cols_of(idx)
            probs = {"logistic": T77.tab_prob("logistic", F[tr][:, c], y[tr], F[tem][:, c])}
            if Pm is not None:
                probs["mlp"] = Pm[:, j]
            for k, p in probs.items():
                rows.append(dict(set=name, room=room, model=k, links=len(idx), n=int(ok.sum()),
                                 right=int(((p[ok] >= 0.5).astype(int) == y[tem][ok]).sum())))
        R = pd.DataFrame(rows)
        R.to_csv(OUT, index=False)
        z = R[R.set == name]
        N(f"{name}: " + ", ".join(f"{k} {100 * z[z.model == k].right.sum() / z[z.model == k].n.sum():.2f} %"
                                  for k in ["logistic", "mlp"] if (z.model == k).any()))
        N.save()


if __name__ == "__main__":
    main()

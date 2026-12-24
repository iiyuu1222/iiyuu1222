"""
t113: the MLP with only the links of the room's floor (平面), which t112 could not do with one network for the 12
rooms (every room would need a different input). Here one network per floor: input = the links whose two nodes are
both on that floor (3 values each), outputs = the rooms on that floor. Pattern ① (weeks 1+2 -> 3), threshold method
with the samples received, T from the training weekends (as t112). The rows are added to t112_floors_36s.csv
(set "room floor", model "mlp").

Output t112_floors_36s.csv (rows added), t113_floor_mlp_numbers.txt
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
N = W.Notes(os.path.join(W.HERE, "t113_floor_mlp_numbers.txt"))
CSV = os.path.join(W.HERE, "t112_floors_36s.csv")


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
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
    trm, tem = meta.week.isin(train).values, (meta.week == test).values
    rows = []
    for floor in (2, 3, 4):
        rooms = [r for r in T70.ROOMS if int(str(r)[1]) == floor]
        idx = np.array([i for i, (a, b) in enumerate(fl) if a == b == floor])
        c = np.r_[idx, n + idx, 2 * n + idx]
        Ylab = np.c_[[Yp[r][pidx] for r in rooms]].T
        # deep_probs builds 12 outputs; pad the labels with unlabelled rooms (-1, masked out of the loss)
        pad = np.full((len(Ylab), 12 - len(rooms)), -1)
        P = T77.deep_probs("mlp", F[:, c], None, np.c_[Ylab, pad], trm, tem)
        for j, room in enumerate(rooms):
            y = Yp[room][pidx][tem]
            ok = y >= 0
            rows.append(dict(set="room floor", room=str(room), model="mlp", links=len(idx), n=int(ok.sum()),
                             right=int(((P[ok, j] >= 0.5).astype(int) == y[ok]).sum())))
        N(f"floor {floor}: {len(idx)} links, rooms {rooms}")
    R = pd.read_csv(CSV, dtype={"room": str})
    R = R[~((R.set == "room floor") & (R.model == "mlp"))]
    R = pd.concat([R, pd.DataFrame(rows)], ignore_index=True)
    R.to_csv(CSV, index=False)
    z = pd.DataFrame(rows)
    N(f"room floor, MLP per floor: {100 * z.right.sum() / z.n.sum():.2f} %")
    for r in rows:
        N(f"  {r['room']}: {100 * r['right'] / r['n']:.2f} %")
    N.save()


if __name__ == "__main__":
    main()

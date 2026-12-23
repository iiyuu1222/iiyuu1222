"""
t111: the threshold T from the SUNDAYS of the training weeks only (pattern ①: 11/22 and 11/29), Saturdays left out
(on Saturdays some rooms are booked). Everything else as t108 (all four missing-value treatments, same models).
Pattern ① only, as asked.

Output t111_T_sundays.csv, t111_T_sundays_numbers.txt
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t95_per_window as T95
import t96_per_window_missing as T96
import t108_T_train_weekends as T108

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t111_T_sundays_numbers.txt"))
T108.OUT = os.path.join(W.HERE, "t111_T_sundays.csv")


def main(only=("①",)):
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    cols = [list(J["links"]).index(l) for l in links]
    X0 = X[links].astype(float)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    ex = links.index("9-8")
    rows = []
    for (train, test), pj in zip(T95.PATS, T95.PAT_JA):
        if pj not in only:
            continue
        days = [d_ for d_ in T108.train_weekend(train) if pd.Timestamp(d_).dayofweek == 6]
        N(f"{pj} train {'+'.join(train)} -> {test}: Sundays for T {days}")
        Jp = dict(J)
        Tfull = J["T"].astype(float).copy()
        Tp = T108.T_received(J, cols, days)
        Tfull[cols] = Tp
        Jp["T"] = Tfull
        N(f"  received: T of link 9-8 {Tp[ex]:.3f} dB; median over the 148 links {np.median(Tp):.3f}")
        meta, F = T95.build(Jp, X, links)["window slide 3"]
        T108.fit_score("received", pj, train, test, meta, F, Yp, pmeta, key_p, T95.MODELS, False, rows)
        N.save()
        T96.WEEKEND = days
        for name, Xf, ms, nanm in (("previous", X0.ffill().fillna(-105.0), T95.MODELS, False),
                                   ("-105", X0.fillna(-105.0), T95.MODELS, False),
                                   ("nan", X0, T108.NAN_MODELS, True)):
            meta, F, T = T96.windows(J, Xf, X0)
            N(f"  {name}: T of link 9-8 {T[ex]:.3f} dB")
            T108.fit_score(name, pj, train, test, meta, F, Yp, pmeta, key_p, ms, nanm, rows)
            N.save()
        T96.WEEKEND = W.WEEKEND
    R = pd.DataFrame(rows)
    for v in ["received", "previous", "-105", "nan"]:
        z0 = R[R.variant == v]
        N(f"[{v}] " + ", ".join(f"{k} {100 * z0[z0.model == k].right.sum() / z0[z0.model == k].n.sum():.2f} %"
                                for k in T95.MODELS if (z0.model == k).any()))
    N.save()


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("①",))

"""
t110: raw input (148 RSSI values of one 36-s sample, one answer every 36 s) with every missing sample filled with the
median of that link's RSSI in the training rows (each link its own median; the test week filled with the training
median), so that the raw input has the same treatment as the threshold method's "受け取れた値だけ" column.
For logistic regression, the tree models and the MLP the median comes from the rows each model is trained on (per room
for the per-room models, all training rows for the MLP), as in t77 fill(). Patterns ①-⑤ never pooled; models and
settings as t95 / t96.

Output t110_raw_median.csv, t110_raw_median_numbers.txt
"""
import os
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
N = W.Notes(os.path.join(W.HERE, "t110_raw_median_numbers.txt"))
T108.OUT = os.path.join(W.HERE, "t110_raw_median.csv")


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    X0 = X[links].astype(float)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    meta, F = T96.samples(J, X0)          # missing samples left as NaN; the models fill them with the training median
    N(f"raw samples {F.shape}, missing {100 * np.isnan(F).mean():.2f} %")
    rows = []
    for (train, test), pj in zip(T95.PATS, T95.PAT_JA):
        T108.fit_score("raw median", pj, train, test, meta, F, Yp, pmeta, key_p, T95.MODELS, False, rows)
        N(f"  {pj} done")
        N.save()
    R = pd.DataFrame(rows)
    for k in T95.MODELS:
        z = R[R.model == k]
        N(f"[raw median] {k}: " + ", ".join(
            f"{pj} {100 * z[z.pattern == pj].right.sum() / z[z.pattern == pj].n.sum():.2f} %" for pj in T95.PAT_JA))
    N.save()


if __name__ == "__main__":
    main()

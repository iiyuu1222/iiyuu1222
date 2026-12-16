"""
t68: a few more numbers for three results the user asked about (2026-12-16), from the same settings as t64 and t67.
  1. k-means clusters of t64 (C1): inside the 3 rooms with a node, the share of class / no-booking periods in the active
     cluster, by week.
  2. Weekday periods (t67): training on two weeks (F1 = mean log(SD/T) per node, no reduction, LDA), the period alone
     (1-6限) per true period, and the confusion between periods, pooled over the three tests.
Output t68_detail_numbers.txt
"""
import os

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t64_ml_weeks as T64
import t66_identify_periods as T66

N = W.Notes(os.path.join(W.HERE, "t68_detail_numbers.txt"))


def pct(x):
    return f"{100 * x:.2f} %"


def clusters():
    J = W.judgement()
    S = W.schedule()
    P, _ = T64.room_periods(J, S)
    T64.N.lines = []
    C, sc, km, out, allsame = T64.task_c1(P)
    for w in ("w1", "w2", "w3"):
        x = C[(C.week == w) & C.room.isin(["5251", "5351", "5451"])]
        N(f"[cluster] {w}, rooms with a node inside: in the active cluster class {pct(x[x.booking == '授業'].active.mean())} "
          f"of {int((x.booking == '授業').sum())}, no booking {pct(x[x.booking == 'なし'].active.mean())} of {int((x.booking == 'なし').sum())}")
    x = C[C.room.isin(["5251", "5351", "5451"])]
    for p in range(1, 7):
        y = x[x.period == p]
        N(f"[cluster]   all weeks, rooms with a node inside, period {p}: active {pct(y.active.mean())}")


def periods():
    J = W.judgement()
    t, X = W.data()
    F = T66.build(J, X)
    slot, keys = T66.slots(J)
    wk = np.array([keys[k][1] if k >= 0 else "" for k in slot])
    lab = np.array([f"{keys[k][2]}{keys[k][3]}" if k >= 0 else "" for k in slot])
    A = F["F1"]
    rows = []
    for train, test in ((("w1", "w2"), "w3"), (("w1", "w3"), "w2"), (("w2", "w3"), "w1")):
        tr = (slot >= 0) & np.isin(wk, train)
        med = np.nanmedian(A[tr], 0)
        Xf = np.where(np.isfinite(A), A, med[None, :])[:, np.isfinite(med)]
        sc = StandardScaler().fit(Xf[tr])
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Xf[tr]), lab[tr])
        cl = list(clf.classes_)
        for k, (day, w, wd, p) in enumerate(keys):
            if w != test:
                continue
            pred = cl[int(np.argmax(clf.predict_log_proba(sc.transform(Xf[slot == k])).sum(0)))]
            rows.append(dict(test=test, wd=wd, period=p, pred_period=int(pred[1]), pred_wd=pred[0]))
    R = pd.DataFrame(rows)
    N(f"[period] F1, no reduction, LDA, two training weeks (three tests pooled, 90 periods): period right {pct(np.mean(R.period == R.pred_period))}, "
      f"within one period {pct(np.mean(np.abs(R.period - R.pred_period) <= 1))}")
    for p in range(1, 7):
        y = R[R.period == p]
        N(f"[period]   true {p}限: right {pct(np.mean(y.pred_period == p))}; answered as " +
          ", ".join(f"{q}限 {int((y.pred_period == q).sum())}" for q in range(1, 7) if (y.pred_period == q).sum()))
    for test in ("w1", "w2", "w3"):
        y = R[R.test == test]
        N(f"[period]   test {test}: period right {pct(np.mean(y.period == y.pred_period))}")


def main():
    clusters()
    periods()
    N.save()


if __name__ == "__main__":
    main()

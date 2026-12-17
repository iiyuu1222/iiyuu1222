"""
t71: two steps to tell which weekday and period it is, with the few nodes we have.
  step 1  for each of the 12 rooms, the chance that it has a class in the period (t70: all 148 links, the three kinds of
          values sd / lev / brk, L2 logistic regression per room, trained on the training weeks);
  step 2  each weekday x period of the training weeks has a booking pattern over the 12 rooms (share of the training
          weeks with a class); the test period gets the weekday x period whose pattern fits the 12 chances best
          (sum over rooms of q log p + (1 - q) log(1 - p)).
Compared with the direct way of t69 (one classifier on the windows, random forest, 148 links) and with the best
possible from bookings (t66: the true 12-room pattern of the test period matched the same way).
Training -> test: weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1, and week 1 -> weeks 2, 3. Weekdays only; RSSI sheet only.

Output t71_two_stage_numbers.txt
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t70_room_all_links as T70

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t71_two_stage_numbers.txt"))
SCHEMES = T70.SCHEMES
WD = ["月", "火", "水", "木", "金"]


def pct(x):
    return f"{100 * x:.2f} %"


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, names = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    rooms = T70.ROOMS
    meta["wd"] = [W.DOW[d] for d in meta.day]
    B = np.column_stack([(Y[r] == 1).astype(float) for r in rooms])        # 1 = class (>= half), else 0
    res = []
    for train, test in SCHEMES:
        trm = meta.week.isin(train).values
        tem = (meta.week == test).values
        P = np.full((tem.sum(), len(rooms)), 0.5)
        for j, room in enumerate(rooms):
            y = Y[room]
            tr = trm & (y >= 0)
            if len(set(y[tr])) < 2:
                P[:, j] = y[tr].mean() if tr.sum() else 0.5
                continue
            med = np.nanmedian(F[tr], 0)
            good = np.isfinite(med)
            Xtr = np.where(np.isfinite(F[tr]), F[tr], med)[:, good]
            Xte = np.where(np.isfinite(F[tem]), F[tem], med)[:, good]
            sc = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), y[tr])
            P[:, j] = lr.predict_proba(sc.transform(Xte))[:, 1]
        P = np.clip(P, 0.02, 0.98)
        # patterns of the training weeks
        tmp = meta[trm].assign(**{f"b{j}": B[trm, j] for j in range(len(rooms))})
        Q = tmp.groupby(["wd", "period"])[[f"b{j}" for j in range(len(rooms))]].mean()
        cand = list(Q.index)
        Qv = Q.values
        te_meta = meta[tem].reset_index(drop=True)
        Bt = B[tem]
        for i, r in te_meta.iterrows():
            ll = (Qv * np.log(P[i]) + (1 - Qv) * np.log(1 - P[i])).sum(1)
            pred = cand[int(np.argmax(ll))]
            top3 = [cand[k] for k in np.argsort(-ll)[:3]]
            # best possible: the true pattern of the test period
            dist = np.abs(Qv - Bt[i]).sum(1)
            best = [cand[k] for k in np.where(dist == dist.min())[0]]
            res.append(dict(train="+".join(train), test=test, wd=r.wd, period=r.period, pred_wd=pred[0], pred_period=pred[1],
                            exact=pred == (r.wd, r.period), top3=(r.wd, r.period) in top3,
                            bound=((r.wd, r.period) in best) / len(best)))
    R = pd.DataFrame(res)
    R["wd_ok"] = R.pred_wd == R.wd
    R["per_ok"] = R.pred_period == R.period
    for sch, m in (("two weeks", R.train.str.contains(r"\+")), ("one week", ~R.train.str.contains(r"\+"))):
        x = R[m]
        N(f"[{sch}] two steps: weekday x period {pct(x.exact.mean())}, top 3 {pct(x.top3.mean())}, weekday {pct(x.wd_ok.mean())}, "
          f"period {pct(x.per_ok.mean())}; best possible from the true 12-room bookings {pct(x.bound.mean())}")
        for (tr, te), y in x.groupby(["train", "test"]):
            N(f"[{sch}]   {tr} -> {te}: weekday x period {pct(y.exact.mean())}, top 3 {pct(y.top3.mean())}, weekday {pct(y.wd_ok.mean())}, "
              f"period {pct(y.per_ok.mean())}")
    T69 = pd.read_csv(os.path.join(W.HERE, "t69_five_models_table.csv"))
    for sch, tests in (("two weeks", ["w1+w2", "w1+w3", "w2+w3"]), ("one week", ["w1"])):
        d = T69[(T69.features == "F0") & (T69.model == "rf") & T69.train.isin(tests) & (T69.target == "slot")]
        N(f"[{sch}] direct way (t69, random forest, 148 links): weekday x period {pct(d.right.mean())}, weekday {pct(d.weekday_from_slot.mean())}, "
          f"period {pct(d.period_from_slot.mean())}")
    N.save()


if __name__ == "__main__":
    main()

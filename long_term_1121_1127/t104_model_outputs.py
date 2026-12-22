"""
t104: what each model of t86 actually puts out, period by period. The same inputs, models and settings as t86 (the
processed values, no future of the same day), only for pattern ① (train weeks 1+2 -> test week 3); every model's
probability of "class" for every room and test period is written out, so that the outputs can be shown and checked.

  inputs   table models and MLP: one row per period = 444 values (148 links x 揺れ, 強さの変化, 休み時間の揺れ)
           1D CNN and GRU: per period the 36-s series from 10 min before to the end of the period, 2 channels per link
  outputs  per room and period a probability of class (0-1); the answer is 1 when it is 0.5 or more
           logistic / tree / rf / xgb / lgbm / svm: one model per room (12 models), each gives one probability
           mlp / cnn / gru: one network, 12 outputs at once (one per room)
           usual (no radio): the share of class of that room in that period number in the training weeks

Output t104_model_outputs.csv (room, day, period, truth, model, prob, answer), t104_model_outputs_numbers.txt
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
import t81_no_future as T81
import t86_raw_vs_processed as T86

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t104_model_outputs_numbers.txt"))
ROOMS = T70.ROOMS


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    cols = np.where(J["all"])[0]
    raw_all = X[list(J["links"])].values.astype(float)
    meta, F = T81.features(J, raw_all, cols, J["T"].astype(float), 100)
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    Seq = T86.processed_sequences(J, X, meta, cols)
    N(f"inputs: table {F.shape} (periods x values), series {Seq.shape} (periods x channels x steps)")
    per = meta.period.values
    T77.STEPS = T86.STEPS
    train, test = ("w1", "w2"), "w3"
    trm, tem = meta.week.isin(train).values, (meta.week == test).values
    P = {k: T77.deep_probs(k, F, Seq, Ylab, trm, tem) for k in T77.DEEP}
    rows = []
    mt = meta[tem].reset_index(drop=True)
    for j, room in enumerate(ROOMS):
        y = Y[room]
        tr = trm & (y >= 0)
        prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean())}
        for k in T77.TAB:
            prob[k] = T77.tab_prob(k, F[tr], y[tr], F[tem])
        for k in T77.DEEP:
            prob[k] = P[k][:, j]
        for k, p in prob.items():
            for i in range(len(mt)):
                rows.append(dict(room=room, day=mt.day[i], period=int(mt.period[i]), truth=int(y[tem][i]), model=k,
                                 prob=float(p[i]), answer=int(p[i] >= 0.5)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t104_model_outputs.csv"), index=False, float_format="%.4f")
    z = R[R.truth >= 0]
    for k, g in z.groupby("model", sort=False):
        N(f"[{k}] accuracy {100 * (g.answer == g.truth).mean():.2f} % ({len(g)} room-periods); distinct probabilities {g.prob.round(4).nunique()}")
    N.save()


if __name__ == "__main__":
    main()

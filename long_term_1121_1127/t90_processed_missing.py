"""
t90: the processed values (揺れ, 強さの変化, 休み時間の揺れ; 148 links, 444 values) with the same ways to treat missing
samples as the raw data (t82). No data from the future of the same day (as t81/t86), all five tests, the same nine
models and settings as t77/t86.
  current     (t86) samples are not filled: each 10-min SD uses the samples received (>= 5 of 17), a period value
              averages what exists; a period value that is missing as a whole (0.95 %) = its median in the training weeks
  previous    every missing sample is first set to the last value received on that link (past only; the very first
              samples of the three weeks with nothing before them = -105 dBm), then SD, T and the three values
  -105        every missing sample is first set to -105 dBm (weaker than any value received), then the same
  nan         as "current" but the period values that are missing as a whole are left missing (NaN); only the models
              that take NaN: decision tree, random forest, XGBoost, LightGBM
For "previous" and "-105" the threshold T is made again from the filled data (99th percentile of the 10-min SD on the
weekend daytime 9:00-18:40). The CNN and GRU get the 2-channel series of t86 made from the filled data.
Scores: 0/1 accuracy and within-period AUC, pooled over rooms and tests.

Output fig_processed_missing (.png/.pdf), t90_processed_missing_numbers.txt, t90_processed_missing.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
import t82_raw_missing as T82
from common import save

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t90_processed_missing_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
MODELS = T77.TAB + T77.DEEP
NAN_MODELS = ["tree", "rf", "xgb", "lgbm"]
FILLS = ["current", "previous", "-105", "nan"]
FILL_JA = {"current": "① 今の形（埋めずに計算、まるごと空は中央値）", "previous": "② 直前の値で埋めてから計算",
           "-105": "③ −105 dBm で埋めてから計算", "nan": "④ 埋めない（NaN のまま、木のモデルだけ）"}
WEEKEND = [d for d in sum(W.WEEKS.values(), []) if d not in W.CLASS_DAYS]
PAD, STEPS = 600, (600 + 6000) // 36


def pct(x):
    return f"{100 * x:.2f} %"


def build(J, Xf):
    """SD, T, the 444 values and the 2-channel series from a (possibly filled) RSSI table of the 148 links"""
    d, s = J["d"], J["sec"]
    R = Xf.values.astype(float)
    V = mlfeat.roll(Xf, W.L, W.MIN_VALID).std().clip(lower=W.FLOOR_DB).values
    ref = np.isin(d, WEEKEND) & (s >= W.hm("09:00")) & (s + W.WIN < W.hm("18:40"))
    T = np.nanpercentile(V[ref], W.Q, axis=0)
    lsd = np.log(np.maximum(V, 1e-3) / T[None, :])
    rows, feats = [], []
    seq = []
    for day in W.CLASS_DAYS:
        dm = d == day
        idx_day = np.where(dm)[0]
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(R[early], 0)
        for p, (a, b) in W.PERIODS.items():
            a_, end = W.hm(a), W.hm(b)
            inside = dm & (s >= a_) & (s + W.WIN <= end)
            during = dm & (s >= a_) & (s < end)
            g0, g1 = T70.GAPS[p][0]
            brk = dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0)) & (s + W.WIN <= end)
            feats.append(np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(R[during], 0) - base, np.nanmean(lsd[brk], 0)]))
            rows.append(dict(day=day, week=W.week_of(day), period=p))
            st = a_ - PAD
            idx = idx_day[(s[idx_day] >= st) & (s[idx_day] < st + 36 * STEPS)]
            idx = idx[np.argsort(s[idx])]
            q = np.full((2 * R.shape[1], STEPS), np.nan, np.float32)
            q[:R.shape[1], :len(idx)] = (R[idx] - base).T
            l_ = lsd[idx].copy()
            l_[s[idx] + W.WIN > end] = np.nan
            q[R.shape[1]:, :len(idx)] = l_.T
            seq.append(q)
    return pd.DataFrame(rows), np.array(feats), np.array(seq), T


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    X0 = X[links].astype(float)
    T77.STEPS = STEPS
    data = {"previous": X0.ffill().fillna(-105.0), "-105": X0.fillna(-105.0)}
    rows = []
    meta = None
    for fill in ("previous", "-105", "nan"):
        if fill == "nan":
            import t81_no_future as T81
            meta_, F = T81.features(J, X[list(J["links"])].values.astype(float), np.where(J["all"])[0], J["T"].astype(float), 100)
            Seq = None
        else:
            meta_, F, Seq, T = build(J, data[fill])
            N(f"{fill}: T median {np.nanmedian(T):.3f} dB; period values missing {pct(np.isnan(F).mean())}; series missing {pct(np.isnan(Seq).mean())}")
        if meta is None:
            meta = meta_
            Y = T70.labels(S, meta)
            Ylab = np.c_[[Y[r] for r in ROOMS]].T
            per = meta.period.values
        models = NAN_MODELS if fill == "nan" else MODELS
        for train, test in SCHEMES:
            trm, tem = meta.week.isin(train).values, (meta.week == test).values
            P = {k: T77.deep_probs(k, F, Seq, Ylab, trm, tem) for k in T77.DEEP if k in models}
            for j, room in enumerate(ROOMS):
                y = Y[room]
                tr = trm & (y >= 0)
                ok = y[tem] >= 0
                if not tr.any() or not ok.any():
                    continue
                yt = y[tem][ok]
                prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean())}
                for k in models:
                    if k in P:
                        prob[k] = P[k][:, j]
                    elif fill == "nan":
                        prob[k] = T82.nan_prob(k, F[tr], y[tr], F[tem])
                    else:
                        prob[k] = T77.tab_prob(k, F[tr], y[tr], F[tem])
                for k, p in prob.items():
                    rows.append(dict(fill=fill, train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                     right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
            N(f"  {fill}: {'+'.join(train)} -> {test} done")
            pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t90_processed_missing.csv"), index=False, float_format="%.4f")
    R = pd.DataFrame(rows)
    cur = pd.read_csv(os.path.join(W.HERE, "t86_processed.csv"), dtype={"room": str}).assign(fill="current")
    R = pd.concat([cur, R], ignore_index=True)
    R.to_csv(os.path.join(W.HERE, "t90_processed_missing.csv"), index=False, float_format="%.4f")
    for sch, two in (("two weeks", True), ("one week", False)):
        for grp in ("all 12 rooms", "node rooms", "other rooms"):
            x = R[R.train.str.contains(r"\+") == two]
            x = x[x.room.isin(NODE_ROOMS)] if grp == "node rooms" else (x[~x.room.isin(NODE_ROOMS)] if grp == "other rooms" else x)
            for fill in FILLS:
                z = x[x.fill == fill]
                ks = ["usual"] + (NAN_MODELS if fill == "nan" else MODELS)
                N(f"[{sch}] {grp}: {fill}: " + ", ".join(
                    f"{k} {pct(z[z.model == k].right.sum() / z[z.model == k].n.sum())} AUC {z[z.model == k].within_auc.mean():.3f}" for k in ks))
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t90_processed_missing.csv"), dtype={"room": str})
    x = R[R.train.str.contains(r"\+")]
    z = x[(x.model == "usual") & (x.fill == "current")]
    base = z.right.sum() / z.n.sum()
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    cols = {"current": "#d0632b", "previous": "#2f6db3", "-105": "#9aa4b1", "nan": "#3f8f4f"}
    for a_, (m, ttl, lo, hi) in zip(ax, (("acc", "0/1 の正解率（%）", 0.6, 0.88), ("auc", "同じ時限どうしの AUC", 0.45, 0.78))):
        xs = np.arange(len(MODELS))
        for j, fill in enumerate(FILLS):
            v = []
            for k in MODELS:
                zz = x[(x.fill == fill) & (x.model == k)]
                v.append(np.nan if not len(zz) else (zz.right.sum() / zz.n.sum() if m == "acc" else zz.within_auc.mean()))
            pos = xs + (j - 1.5) * 0.2
            a_.bar(pos, v, 0.2, color=cols[fill], label=FILL_JA[fill])
            for p_, v_ in zip(pos, v):
                if np.isfinite(v_):
                    a_.text(p_, v_ + 0.003, f"{100 * v_:.0f}" if m == "acc" else f"{v_:.2f}", ha="center", fontsize=6.8)
        ref = base if m == "acc" else 0.5
        a_.axhline(ref, color="#111111", lw=1.1, ls="--")
        a_.text(len(MODELS) - 0.5, ref + 0.003, f"電波なし {100 * ref:.0f}" if m == "acc" else "見分けられない 0.50", ha="right", fontsize=9)
        a_.set_xticks(xs); a_.set_xticklabels([T77.NAME[k].replace("DL：", "DL\n") for k in MODELS], fontsize=9)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.05)
        a_.set_yticks(ticks); a_.set_yticklabels([f"{int(round(100 * t_))}" if m == "acc" else f"{t_:.2f}" for t_ in ticks])
        a_.set_title(f"{ttl}、12部屋（2週で学習、3テスト）", fontsize=11, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.suptitle("加工したデータ（揺れ・強さの変化・休み時間の揺れ）の欠損の扱い（同じ日の未来は使わない）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_processed_missing")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

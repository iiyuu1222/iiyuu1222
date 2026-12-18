"""
t86: raw values against processed values, side by side, under the same conditions: the 0/1 room answer (t72), the 12
rooms, weekdays, all five tests (1+2 -> 3, 1+3 -> 2, 2+3 -> 1, 1 -> 2, 1 -> 3), the same nine models and settings as
t77, and NO data from the future of the same day (only up to the end of the period, the break BEFORE the period).

  raw          the 36-s RSSI (dBm, as measured) of the 148 links from 10 min before the start to the end of the
               period (183 samples), a missing sample = the last value received before it (the best fill of t82).
               Results taken from t82 (same tests, models and settings), also the -105 dBm fill.
  processed    for each of the 148 links (t81 "past 100", one T for all weeks):
                 sd   mean log(SD/T) of the 10-min windows inside the period (complete by its end)
                 lev  mean RSSI from the start to the end of the period minus the 7:00-8:30 median of the same day
                 brk  mean log(SD/T) of the windows over the break before the period
               = 444 values for the table models and the MLP; for the 1D CNN and the GRU the series from 10 min before
               to the end of the period with 2 channels per link (RSSI minus the morning median; log SD/T of the window
               starting there, only if the window ends by the end of the period).
Scores: 0/1 accuracy and within-period AUC (same period only), pooled over rooms and tests; "no radio" for reference.

Output fig_raw_vs_processed (.png/.pdf), t86_raw_vs_processed_numbers.txt, t86_processed.csv, t86_table.csv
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
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t86_raw_vs_processed_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
MODELS = T77.TAB + T77.DEEP
PAD = 600
STEPS = (PAD + 6000) // 36


def pct(x):
    return f"{100 * x:.2f} %"


def processed_sequences(J, X, meta, cols):
    links = list(J["links"])
    use = [links[c] for c in cols]
    raw = X[use].values.astype(float)
    lsd = np.log(np.maximum(J["v"][:, cols].astype(float), 1e-3) / J["T"][cols].astype(float)[None, :])
    d, s = J["d"], J["sec"]
    out = np.full((len(meta), 2 * len(cols), STEPS), np.nan, np.float32)
    for k, r in enumerate(meta.itertuples()):
        dm = np.where(d == r.day)[0]
        early = dm[(s[dm] >= W.hm("07:00")) & (s[dm] < W.hm("08:30"))]
        base = np.nanmedian(raw[early], 0)
        a = W.hm(W.PERIODS[r.period][0]) - PAD
        end = W.hm(W.PERIODS[r.period][1])
        idx = dm[(s[dm] >= a) & (s[dm] < a + 36 * STEPS)]
        idx = idx[np.argsort(s[idx])]
        out[k, :len(cols), :len(idx)] = (raw[idx] - base).T
        l_ = lsd[idx].copy()
        l_[s[idx] + W.WIN > end] = np.nan          # windows that would end after the period: future, left out
        out[k, len(cols):, :len(idx)] = l_.T
    return out


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    cols = np.where(J["all"])[0]
    raw_all = X[list(J["links"])].values.astype(float)
    meta, F = T81.features(J, raw_all, cols, J["T"].astype(float), 100)
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    Seq = processed_sequences(J, X, meta, cols)
    N(f"processed: {F.shape[1]} values a period, missing {pct(np.isnan(F).mean())}; series {Seq.shape}, missing {pct(np.isnan(Seq).mean())}")
    per = meta.period.values
    T77.STEPS = STEPS
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        P = {k: T77.deep_probs(k, F, Seq, Ylab, trm, tem) for k in T77.DEEP}
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            ok = y[tem] >= 0
            if not tr.any() or not ok.any():
                continue
            yt = y[tem][ok]
            prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean())}
            for k in T77.TAB:
                prob[k] = T77.tab_prob(k, F[tr], y[tr], F[tem])
            for k in T77.DEEP:
                prob[k] = P[k][:, j]
            for k, p in prob.items():
                rows.append(dict(train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                 right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                 within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
        N(f"  {'+'.join(train)} -> {test} done")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t86_processed.csv"), index=False, float_format="%.4f")
    table(R)
    figure()
    N.save()


def agg(x):
    return x.right.sum() / x.n.sum(), x.within_auc.mean()


def table(R=None):
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t86_processed.csv"), dtype={"room": str})
    Q = pd.read_csv(os.path.join(W.HERE, "t82_raw_missing.csv"), dtype={"room": str})
    out = []
    for sch, two in (("two weeks", True), ("one week", False)):
        for grp in ("all 12 rooms", "node rooms", "other rooms"):
            def pick(D):
                D = D[D.train.str.contains(r"\+") == two]
                if grp == "node rooms":
                    return D[D.room.isin(NODE_ROOMS)]
                if grp == "other rooms":
                    return D[~D.room.isin(NODE_ROOMS)]
                return D
            Rp, Qp = pick(R), pick(Q)
            for k in ["usual"] + MODELS:
                r = dict(scheme=sch, group=grp, model=k)
                r["processed_acc"], r["processed_auc"] = agg(Rp[Rp.model == k])
                for fill, tag in (("previous", "raw_prev"), ("-105", "raw_105")):
                    z = Qp[(Qp.fill == fill) & (Qp.model == k)]
                    r[f"{tag}_acc"], r[f"{tag}_auc"] = agg(z) if len(z) else (np.nan, np.nan)
                out.append(r)
                N(f"[{sch}] {grp}: {k}: processed {pct(r['processed_acc'])} AUC {r['processed_auc']:.3f} | raw (previous) "
                  f"{pct(r['raw_prev_acc'])} AUC {r['raw_prev_auc']:.3f} | raw (-105) {pct(r['raw_105_acc'])} AUC {r['raw_105_auc']:.3f}")
    Tb = pd.DataFrame(out)
    Tb.to_csv(os.path.join(W.HERE, "t86_table.csv"), index=False, float_format="%.4f")
    return Tb


def figure():
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    Tb = pd.read_csv(os.path.join(W.HERE, "t86_table.csv"))
    fig, ax = plt.subplots(2, 2, figsize=(17, 10))
    for r_, sch in enumerate(("two weeks", "one week")):
        x = Tb[(Tb.scheme == sch) & (Tb.group == "all 12 rooms")].set_index("model")
        base = x.loc["usual", "processed_acc"]
        for c_, (m, lab, lo, hi) in enumerate((("acc", "0/1 の正解率（%）", 0.55, 0.9), ("auc", "同じ時限どうしの AUC", 0.4, 0.8))):
            a_ = ax[r_, c_]
            xs = np.arange(len(MODELS))
            for j, (tag, name, col) in enumerate((("raw_prev", "生データ（欠けたら直前の値）", "#9aa4b1"),
                                                  ("raw_105", "生データ（欠けたら −105 dBm）", "#c9c9c9"),
                                                  ("processed", "加工したデータ（揺れ・強さの変化・休み時間）", "#d0632b"))):
                v = [x.loc[k, f"{tag}_{m}"] for k in MODELS]
                pos = xs + (j - 1) * 0.27
                a_.bar(pos, v, 0.27, color=col, label=name)
                for p_, v_ in zip(pos, v):
                    if np.isfinite(v_):
                        a_.text(p_, v_ + 0.004, f"{100 * v_:.0f}" if m == "acc" else f"{v_:.2f}", ha="center", fontsize=7.5)
            ref = base if m == "acc" else 0.5
            a_.axhline(ref, color="#111111", lw=1.1, ls="--")
            a_.text(len(MODELS) - 0.5, ref + 0.004, f"電波なし {100 * ref:.0f}" if m == "acc" else "見分けられない 0.50", ha="right", fontsize=9)
            a_.set_xticks(xs); a_.set_xticklabels([T77.NAME[k].replace("DL：", "DL\n") for k in MODELS], fontsize=9)
            a_.set_ylim(lo, hi)
            ticks = np.arange(lo, hi + 0.001, 0.05)
            a_.set_yticks(ticks); a_.set_yticklabels([f"{int(round(100 * t_))}" if m == "acc" else f"{t_:.2f}" for t_ in ticks])
            a_.set_title(f"{'2週で学習（3テスト）' if sch == 'two weeks' else '1週で学習（2テスト）'}：{lab}、12部屋", fontsize=11, loc="left")
            if r_ == 0 and c_ == 0:
                a_.legend(frameon=False, fontsize=9, loc="upper left")
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    fig.suptitle("生データと加工したデータ（同じ日の未来は使わない、同じモデル・同じテスト）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_raw_vs_processed")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        table()
        figure()
    else:
        main()

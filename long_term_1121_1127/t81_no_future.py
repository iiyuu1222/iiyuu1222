"""
t81: the 0/1 room answer (t72/t77) without data from the FUTURE OF THE SAME DAY.
t72/t77 used the whole period and the break AFTER the period, which would not exist yet when answering. Here:
  values      at m minutes after the period started (m = 10, 30, 100 = the end of the period): sd from the 10-min
              windows complete by then, lev = mean from the start to then minus the 7:00-8:30 median of the same day,
              brk from the break BEFORE the period only (windows complete by then)
Kept as before (agreed with the user, 2026-12-17): the 148 links usable in all three weeks, and all five tests
(1+2 -> 3, 1+3 -> 2, 2+3 -> 1, 1 -> 2, 1 -> 3), so some tests are trained on later weeks.
T (the 99th percentile of the weekend daytime 9:00-18:40 10-min SD of each link): made only from the weekend that
starts the same week (Sat/Sun before its weekdays), so the test week is judged with a T from its own weekend and no
other week; each training week likewise with its own weekend ("own T"). For comparison: T from all 6 weekend days
(the earlier way, later weekends too) and T from the weekends of the training weeks only.
Filling: a value missing in a period is filled with its median in the training periods (as before).
Models (settings as t77): no radio (the period's share of class in the training weeks), logistic regression, random
forest, deep learning MLP (one network for the 12 rooms). Compared with the earlier way (whole period, both breaks).
Scores: 0/1 accuracy and within-period AUC (same period only), pooled over rooms and tests.

Output fig_no_future (.png/.pdf), t81_no_future_numbers.txt, t81_no_future.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t81_no_future_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
SCHEMES = T70.SCHEMES
MODELS = ["usual", "logistic", "rf", "mlp"]
NAME = {"usual": "電波なし", "logistic": "ロジスティック回帰", "rf": "ランダムフォレスト", "mlp": "DL：全結合（MLP）"}
WAYS = ["earlier", "past 100 allT", "past 100 trainT", "past 100", "past 30", "past 10"]
WAY_NAME = {"earlier": "これまで（後の休み時間あり・T は3週の土日すべて）",
            "past 100 allT": "時限の終わりに判定・T は3週の土日すべて",
            "past 100 trainT": "時限の終わりに判定・T は学習の週の土日だけ",
            "past 100": "時限の終わりに判定・T はその週の土日だけ",
            "past 30": "開始30分で判定・T はその週の土日だけ",
            "past 10": "開始10分で判定・T はその週の土日だけ"}
OWN_WEEKEND = {"w1": ["2026-11-21", "2026-11-22"], "w2": ["2026-11-28", "2026-11-29"], "w3": ["2026-12-05", "2026-12-06"]}


def pct(x):
    return f"{100 * x:.2f} %"


def past_T(J, days):
    d, s = J["d"], J["sec"]
    m = np.isin(d, days) & (s >= W.hm("09:00")) & (s + W.WIN < W.hm("18:40"))
    return np.nanpercentile(J["v"][m].astype(float), W.Q, axis=0)


def features(J, raw, cols, Tw, minutes):
    """values of every class-day period from the past of 'minutes' after the start; cols index J['links'];
    Tw: week -> T (one T for all weeks when it is not a dict)"""
    v = np.maximum(J["v"][:, cols].astype(float), 1e-3)
    wk = np.array([W.week_of(x) if x in W.CLASS_DAYS else "" for x in J["d"]])
    lsd = np.full(v.shape, np.nan)
    for w in ("w1", "w2", "w3"):
        T = Tw[w] if isinstance(Tw, dict) else Tw
        m = wk == w
        lsd[m] = np.log(v[m] / T[cols][None, :])
    r = raw[:, cols]
    d, s = J["d"], J["sec"]
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = d == day
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(r[early], 0)
        for p, (a, b) in W.PERIODS.items():
            cut = min(W.hm(a) + 60 * minutes, W.hm(b))
            inside = dm & (s >= W.hm(a)) & (s + W.WIN <= cut)
            during = dm & (s >= W.hm(a)) & (s < cut)
            g0, g1 = T70.GAPS[p][0]
            brk = dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0)) & (s + W.WIN <= cut)
            feats.append(np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(r[during], 0) - base, np.nanmean(lsd[brk], 0)]))
            rows.append(dict(day=day, week=W.week_of(day), period=p))
    return pd.DataFrame(rows), np.array(feats)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"])
    raw = X[links].values.astype(float)
    meta0, F0, _ = T70.period_features(J, X)          # the earlier way: 148 links, T from all weekends, whole period
    Y = T70.labels(S, meta0)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta0.period.values
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta0.week.isin(train).values, (meta0.week == test).values
        cols = np.where(J["all"])[0]
        Tall = J["T"].astype(float)
        Town = {w: past_T(J, OWN_WEEKEND[w]) for w in ("w1", "w2", "w3")}
        Ttrain = past_T(J, sum([OWN_WEEKEND[w] for w in train], []))
        N(f"{'+'.join(train)} -> {test}: {len(cols)} links; T of the test week's own weekend / T of all weekends: median "
          f"{np.nanmedian(Town[test][cols] / Tall[cols]):.3f}; T of the training weekends / all: {np.nanmedian(Ttrain[cols] / Tall[cols]):.3f}")
        Fs = {"earlier": F0}
        meta, Fs["past 100 allT"] = features(J, raw, cols, Tall, 100)
        assert (meta.day.values == meta0.day.values).all() and (meta.period.values == per).all()
        Fs["past 100 trainT"] = features(J, raw, cols, Ttrain, 100)[1]
        for m in (100, 30, 10):
            Fs[f"past {m}"] = features(J, raw, cols, Town, m)[1]
        for way, F in Fs.items():
            Pm = T77.deep_probs("mlp", F, None, Ylab, trm, tem)
            for j, room in enumerate(ROOMS):
                y = Y[room]
                tr = trm & (y >= 0)
                ok = y[tem] >= 0
                if not tr.any() or not ok.any():
                    continue
                yt = y[tem][ok]
                prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean()),
                        "logistic": T77.tab_prob("logistic", F[tr], y[tr], F[tem]),
                        "rf": T77.tab_prob("rf", F[tr], y[tr], F[tem]),
                        "mlp": Pm[:, j]}
                for k, p in prob.items():
                    rows.append(dict(train="+".join(train), test=test, way=way, room=room, model=k, n=int(ok.sum()),
                                     right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
            N(f"  {'+'.join(train)} -> {test}: {way} done")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t81_no_future.csv"), index=False, float_format="%.4f")
    for sch, m_ in (("two weeks (3 tests)", R.train.str.contains(r"\+")), ("one week (1 -> 2, 1 -> 3)", ~R.train.str.contains(r"\+"))):
        for grp, g in (("all 12 rooms", R.room.notna()), ("node rooms", R.room.isin(NODE_ROOMS)), ("other rooms", ~R.room.isin(NODE_ROOMS))):
            for way in WAYS:
                x = R[m_ & g & (R.way == way)]
                N(f"[{sch}] {grp}: {way}: " + ", ".join(
                    f"{k} right {pct(x[x.model == k].right.sum() / x[x.model == k].n.sum())} AUC {x[x.model == k].within_auc.mean():.3f}"
                    for k in MODELS))
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t81_no_future.csv"), dtype={"room": str})
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    cols = {"earlier": "#9aa4b1", "past 100 allT": "#c9c9c9", "past 100 trainT": "#6f9fd8", "past 100": "#d0632b", "past 30": "#e8a33c", "past 10": "#f2cf8a"}
    for r_, (sch, m_) in enumerate((("2週で学習（3テスト）", R.train.str.contains(r"\+")),
                                    ("1週で学習（第1週 → 第2週、第1週 → 第3週）", ~R.train.str.contains(r"\+")))):
        for c_, (metric, lab, lo, hi) in enumerate((("acc", "0/1 の正解率（%）、12部屋", 0.6, 0.92),
                                                    ("auc", "同じ時限どうしの AUC、12部屋", 0.4, 0.85))):
            a_ = ax[r_, c_]
            models = [k for k in MODELS if not (metric == "auc" and k == "usual")]
            xs = np.arange(len(models))
            for j, way in enumerate(WAYS):
                v = []
                for k in models:
                    x = R[m_ & (R.way == way) & (R.model == k)]
                    v.append(x.right.sum() / x.n.sum() if metric == "acc" else x.within_auc.mean())
                pos = xs + (j - 2.5) * 0.135
                a_.bar(pos, v, 0.135, color=cols[way], label=WAY_NAME[way])
                for p_, v_ in zip(pos, v):
                    a_.text(p_, v_ + 0.004, f"{100 * v_:.0f}" if metric == "acc" else f"{v_:.2f}", ha="center", fontsize=8)
            if metric == "auc":
                a_.axhline(0.5, color="#111111", lw=1.1, ls="--")
            a_.set_xticks(xs); a_.set_xticklabels([NAME[k] for k in models], fontsize=9.5)
            a_.set_ylim(lo, hi)
            ticks = np.arange(lo, hi + 0.001, 0.05)
            a_.set_yticks(ticks)
            a_.set_yticklabels([f"{int(round(100 * t_))}" if metric == "acc" else f"{t_:.2f}" for t_ in ticks])
            a_.set_title(f"{sch}：{lab}", fontsize=11, loc="left")
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    ax[0, 0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "fig_no_future")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

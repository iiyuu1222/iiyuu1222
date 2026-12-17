"""
t73: the t72 answer (class in this room now? 0/1) as it would be used for real: at a moment during the period, with only
the data up to that moment. t70/t72 used the whole period and the break AFTER it, which is not known yet in real time.

At "m minutes after the period started" (m = 10, 20, 30, 50, 100 = the whole period) the values of each of the 148
links are made only from what has been measured so far:
  sd     mean log(SD/T) of the windows that are complete by then (a window covers 576 s, so at 10 min there is about one)
  lev    mean of the 36-s values from the start of the period to then, minus the median of 7:00-8:30 of the same day
  brk    mean log(SD/T) of the windows overlapping the break (or lunch) just BEFORE the period (people going in)
The rest is as t72: per room L2 logistic regression (C = 0.05, balanced), 1 if probability >= 0.5, the 12 rooms,
periods with other bookings left out, two weeks to train (3 tests) and one week (2 tests), nothing tuned on the test.
Also "t72" (whole period + both breaks) and "usual" (no radio, as t72) for comparison.

Output fig_room_realtime (.png/.pdf), t73_room_realtime_numbers.txt, t73_room_realtime_scores.csv,
t73_room_realtime_rooms.csv (per room), t73_room_realtime_answers.csv (every answer)
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t73_room_realtime_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
MINUTES = [10, 20, 30, 50, 100]


def pct(x):
    return f"{100 * x:.2f} %"


def features_until(J, X, minutes):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    lsd = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    raw = X[links].values
    d, s = J["d"], J["sec"]
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = d == day
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(raw[early], 0)
        for p, (a, b) in W.PERIODS.items():
            cut = min(W.hm(a) + 60 * minutes, W.hm(b))
            inside = dm & (s >= W.hm(a)) & (s + W.WIN <= cut)
            during = dm & (s >= W.hm(a)) & (s < cut)
            g0, g1 = T70.GAPS[p][0]
            brk = dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0)) & (s + W.WIN <= cut)
            feats.append(np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(raw[during], 0) - base, np.nanmean(lsd[brk], 0)]))
            rows.append(dict(day=day, week=W.week_of(day), period=p))
    return pd.DataFrame(rows), np.array(feats)


def run(meta, F, Y):
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        for room in ROOMS:
            y = Y[room]
            tr, te = trm & (y >= 0), tem & (y >= 0)
            if not tr.any() or not te.any():
                continue
            p = T72.radio_prob(F[tr], y[tr], F[te])
            s_per = T72.share(y[tr], meta.period.values[tr], meta.period.values[te], y[tr].mean())
            for i, dd in enumerate(meta.day.values[te]):
                rows.append(dict(train="+".join(train), test=test, room=room, day=dd, period=int(meta.period.values[te][i]),
                                 truth=int(y[te][i]), radio=int(p[i] >= 0.5), usual=int(s_per[i] >= 0.5)))
    return pd.DataFrame(rows)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    out = []
    answers = {}
    for m in MINUTES:
        meta, F = features_until(J, X, m)
        Y = T70.labels(S, meta)
        answers[m] = run(meta, F, Y)
    meta, F, _ = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    answers["t72"] = run(meta, F, Y)
    for key, A in answers.items():
        for sch in ("two weeks", "one week"):
            x = A[A.train.str.contains(r"\+")] if sch == "two weeks" else A[~A.train.str.contains(r"\+")]
            for grp, mk in (("node rooms", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS)), ("all 12 rooms", x.room.notna())):
                z = x[mk]
                out.append(dict(when=str(key), scheme=sch, group=grp, n=len(z), radio=(z.radio == z.truth).mean(),
                                usual=(z.usual == z.truth).mean(),
                                recall=((z.radio == 1) & (z.truth == 1)).sum() / max(1, (z.truth == 1).sum()),
                                precision=((z.radio == 1) & (z.truth == 1)).sum() / max(1, (z.radio == 1).sum())))
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(W.HERE, "t73_room_realtime_scores.csv"), index=False, float_format="%.4f")
    AA = pd.concat([A.assign(when=str(k)) for k, A in answers.items()], ignore_index=True)
    AA.to_csv(os.path.join(W.HERE, "t73_room_realtime_answers.csv"), index=False)
    rr = []
    for sch in ("two weeks", "one week"):
        x = AA[AA.train.str.contains(r"\+")] if sch == "two weeks" else AA[~AA.train.str.contains(r"\+")]
        for room in ROOMS:
            z = x[x.room == room]
            r = dict(scheme=sch, room=room, node=room in NODE_ROOMS, n=int((z.when == "t72").sum()),
                     n_class=int(z[z.when == "t72"].truth.sum()), usual=(z[z.when == "t72"].usual == z[z.when == "t72"].truth).mean())
            for k in [str(m) for m in MINUTES] + ["t72"]:
                w = z[z.when == k]
                r[f"radio_{k}"] = (w.radio == w.truth).mean()
            rr.append(r)
    RR = pd.DataFrame(rr)
    RR.to_csv(os.path.join(W.HERE, "t73_room_realtime_rooms.csv"), index=False, float_format="%.4f")
    for r in RR.itertuples():
        N(f"[{r.scheme}]   {r.room}{' (node inside)' if r.node else ''}: {r.n} periods, {r.n_class} with class; usual {pct(r.usual)}; "
          + ", ".join(f"radio at {m} min {pct(getattr(r, f'radio_{m}'))}" for m in MINUTES) + f", radio t72 {pct(r.radio_t72)}")
    for r in R.itertuples():
        when = "whole period + both breaks (t72)" if r.when == "t72" else f"{r.when} min after the start"
        N(f"[{r.scheme}] {r.group} ({r.n} room-periods) at {when}: radio right {pct(r.radio)} "
          f"(class found {pct(r.recall)}, 'class' answers right {pct(r.precision)}); usual (no radio) {pct(r.usual)}")
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t73_room_realtime_scores.csv"), dtype={"when": str})
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    cols = {"node rooms": "#2f6db3", "other rooms": "#d0632b", "all 12 rooms": "#333333"}
    names = {"node rooms": "中にノードがある3部屋", "other rooms": "ほかの9部屋", "all 12 rooms": "12部屋の合計"}
    for a_, sch, title in ((ax[0], "two weeks", "2週で学習"), (ax[1], "one week", "1週で学習")):
        x = R[R.scheme == sch]
        for grp in ("node rooms", "other rooms", "all 12 rooms"):
            z = x[(x.group == grp) & (x.when != "t72")]
            mins = z.when.astype(int).values
            a_.plot(mins, z.radio.values, "-o", color=cols[grp], lw=2, ms=7, label=f"{names[grp]}（電波）")
            u = z.usual.iloc[0]
            a_.axhline(u, color=cols[grp], lw=1.2, ls=":")
            up = grp != "node rooms"
            a_.text(75, u + (0.002 if up else -0.002), f"電波なし {100 * u:.0f}", color=cols[grp], fontsize=8.5,
                    ha="center", va="bottom" if up else "top")
            full = x[(x.group == grp) & (x.when == "t72")].radio.iloc[0]
            a_.plot([122], [full], "D", color=cols[grp], ms=7)
            dy, va = (-0.008, "top") if grp == "other rooms" else (0.008, "bottom")
            for mm, v in zip(list(mins) + [122], list(z.radio.values) + [full]):
                a_.text(mm, v + dy, f"{100 * v:.0f}", ha="center", va=va, fontsize=8.5, color=cols[grp])
        a_.set_xticks(MINUTES + [122])
        a_.set_xticklabels([f"{m}分" for m in MINUTES[:-1]] + ["100分\n（終わり）", "参考：後の\n休みまで"], fontsize=9)
        a_.set_xlim(0, 130)
        a_.set_ylim(0.72, 0.96)
        a_.set_yticks(np.arange(0.75, 0.96, 0.05)); a_.set_yticklabels([f"{int(round(100 * v))}" for v in np.arange(0.75, 0.96, 0.05)])
        a_.set_xlabel("時限が始まってから何分の時点で判定するか（それまでのデータだけ使う）")
        a_.set_title(title, fontsize=12, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].set_ylabel("授業があるか 0/1 の正解率（%）")
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_room_realtime")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()

"""
t65: learn on week 1 only, then identify weeks 2 and 3: from the radio alone, which weekday and which period is it?
RSSI sheet only, three weeks (three_weeks.py judgement), the 148 links usable in all three weeks. The answer (weekday,
period) is never given to the model for weeks 2 and 3; it is only used to score.

Slot = class day x period 1-6 (week 1: 5 days x 6 = 30 slots = 30 classes to tell apart).
  1. Day: each day is described by the share of "reaction" of every link in every hour 8-21 h. A day of week 2 or 3 is
     given the weekday of the most alike day of week 1, alike = Pearson correlation, or = small root-mean-square
     difference (5 classes, chance 20 %). Also weekend or weekday against the 7 days of week 1 (both measures).
  2. Slot by nearest slot: each slot is described by the share of reaction of every link inside the period. A slot of
     week 2 or 3 is given the weekday x period of the most alike slot of week 1 (30 classes, chance 3.33 %).
  3. Slot by a trained model: every window (17 samples, moved by one) of week 1 lying wholly inside a period is one
     example, its label is the weekday x period; features = log(SD / T) of the 148 links (missing = the median of the
     link on week 1). Multinomial logistic regression, standardised on week 1. For a slot of week 2 or 3 the log
     probabilities of its windows are added and the most likely of the 30 is taken; also the top 3.
  For 2 and 3, the weekday alone (5 classes) and the period alone (6 classes) are also scored from the same answers.

Output fig_identify_weeks (.png/.pdf), t65_identify_numbers.txt, t65_identify_slots.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t65_identify_numbers.txt"))
WD = ["月", "火", "水", "木", "金"]


def pct(x):
    return f"{100 * x:.2f} %"


def day_profiles(J, lab):
    d, s = J["d"], J["sec"]
    F = {}
    for day in W.DAYS:
        row = []
        for h in range(8, 21):
            m = (d == day) & (s >= h * 3600) & (s < (h + 1) * 3600)
            q = lab[m]
            ok = (q >= 0).sum(0)
            row.append(np.where(ok > 0, (q == 2).sum(0) / np.maximum(ok, 1), np.nan))
        F[day] = np.concatenate(row)
    return F


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1]


def rmsd(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.sqrt(np.mean((a[m] - b[m]) ** 2))


def slot_profiles(J, lab):
    d, s = J["d"], J["sec"]
    rows = []
    for day in W.CLASS_DAYS:
        for p, (a, b) in W.PERIODS.items():
            m = (d == day) & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            q = lab[m]
            ok = (q >= 0).sum(0)
            rows.append(dict(day=day, week=W.week_of(day), wd=W.DOW[day], period=p,
                             v=np.where(ok > 0, (q == 2).sum(0) / np.maximum(ok, 1), np.nan)))
    return rows


def main():
    J = W.judgement()
    use = np.where(J["all"])[0]
    lab = J["lab"][:, use]
    N(f"[data] links usable in all three weeks {len(use)}; training = week 1 only (11/21-11/27); test = weeks 2 and 3")

    # 1. days
    F = day_profiles(J, lab)
    res_day = []
    for te in W.W2 + W.W3:
        cand = W.W1[2:] if te in W.CLASS_DAYS else W.W1
        best = max(cand, key=lambda x: corr(F[te], F[x]))
        allc = max(W.W1, key=lambda x: corr(F[te], F[x]))
        best_d = min(cand, key=lambda x: rmsd(F[te], F[x]))
        allc_d = min(W.W1, key=lambda x: rmsd(F[te], F[x]))
        we_true = W.DOW[te] in ("土", "日")
        res_day.append(dict(day=te, true=W.DOW[te], pred=W.DOW[best], correct=W.DOW[best] == W.DOW[te],
                            pred_d=W.DOW[best_d], correct_d=W.DOW[best_d] == W.DOW[te],
                            weekend_true=we_true, weekend_pred=W.DOW[allc] in ("土", "日"), weekend_pred_d=W.DOW[allc_d] in ("土", "日")))
        N(f"[day] {W.label_day(te)}: most alike day of week 1 by correlation {W.label_day(best)} ({corr(F[te], F[best]):.3f}), "
          f"by difference {W.label_day(best_d)} ({rmsd(F[te], F[best_d]):.4f}); among all 7 days of week 1: {W.label_day(allc)} / "
          f"{W.label_day(allc_d)}")
    D = pd.DataFrame(res_day)
    cls = D[D.true.isin(WD)]
    for c, nm in (("correct", "correlation"), ("correct_d", "difference")):
        N(f"[day] weekday of the class days of weeks 2-3 right by {nm}: {int(cls[c].sum())} of {len(cls)} ({pct(cls[c].mean())}; "
          f"chance 20.00 %); week 2 {int(cls[cls.day.isin(W.W2)][c].sum())} of 5, week 3 {int(cls[cls.day.isin(W.W3)][c].sum())} of 5")
    N(f"[day] weekend or weekday right (7 days of week 1 as the reference): by correlation {int((D.weekend_true == D.weekend_pred).sum())} "
      f"of {len(D)}, by difference {int((D.weekend_true == D.weekend_pred_d).sum())} of {len(D)}")

    # 2. slots, nearest slot
    S = slot_profiles(J, lab)
    tr = [r for r in S if r["week"] == "w1"]
    out = []
    for r in S:
        if r["week"] == "w1":
            continue
        cs = np.array([corr(r["v"], t["v"]) for t in tr])
        order = np.argsort(-cs)
        top = [(tr[i]["wd"], tr[i]["period"]) for i in order[:3]]
        out.append(dict(day=r["day"], week=r["week"], wd=r["wd"], period=r["period"],
                        nn_wd=top[0][0], nn_period=top[0][1], nn_top3=any(t == (r["wd"], r["period"]) for t in top)))
    O = pd.DataFrame(out)
    O["nn_slot"] = (O.nn_wd == O.wd) & (O.nn_period == O.period)

    # 3. slots, logistic regression on the windows of week 1
    d, s = J["d"], J["sec"]
    v = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    slot_of = np.full(len(d), -1)
    keys = []
    for day in W.CLASS_DAYS:
        for p, (a, b) in W.PERIODS.items():
            m = (d == day) & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            slot_of[m] = len(keys)
            keys.append((day, W.DOW[day], p))
    wk = np.array([W.week_of(x) if x in W.DAYS else "" for x in d])
    trm = (slot_of >= 0) & (wk == "w1")
    med = np.nanmedian(v[trm], 0)
    X = np.where(np.isfinite(v), v, med[None, :])
    ylab = np.array([f"{keys[k][1]}{keys[k][2]}" if k >= 0 else "" for k in slot_of])
    sc = StandardScaler().fit(X[trm])
    lr = LogisticRegression(max_iter=3000, C=0.05).fit(sc.transform(X[trm]), ylab[trm])
    classes = list(lr.classes_)
    N(f"[model] training windows of week 1: {trm.sum()} in {len(classes)} classes (weekday x period)")
    rows = []
    for k, (day, wd, p) in enumerate(keys):
        if W.week_of(day) == "w1":
            continue
        m = slot_of == k
        lp = lr.predict_log_proba(sc.transform(X[m])).sum(0)
        order = np.argsort(-lp)
        top3 = [classes[i] for i in order[:3]]
        rows.append(dict(day=day, lr_pred=top3[0], lr_top3=f"{wd}{p}" in top3))
    L = pd.DataFrame(rows)
    O = O.merge(L, on="day", how="left") if False else O
    O["lr_pred"] = [r["lr_pred"] for r in rows]
    O["lr_top3"] = [r["lr_top3"] for r in rows]
    O["lr_wd"] = O.lr_pred.str[0]
    O["lr_period"] = O.lr_pred.str[1].astype(int)
    O["lr_slot"] = (O.lr_wd == O.wd) & (O.lr_period == O.period)
    O.to_csv(os.path.join(W.HERE, "t65_identify_slots.csv"), index=False)
    for meth, nm in (("nn", "nearest slot of week 1"), ("lr", "logistic regression on the windows of week 1")):
        for w in ("w2", "w3"):
            x = O[O.week == w]
            N(f"[{meth}] {nm}, {w}: weekday x period right {int(x[f'{meth}_slot'].sum())} of {len(x)} ({pct(x[f'{meth}_slot'].mean())}, "
              f"chance 3.33 %); in the top 3 {pct(x[f'{meth}_top3'].mean())} (chance 10.00 %); weekday right "
              f"{pct((x[f'{meth}_wd'] == x.wd).mean())} (chance 20.00 %); period right {pct((x[f'{meth}_period'] == x.period).mean())} "
              f"(chance 16.67 %)")
        for p in range(1, 7):
            x = O[O.period == p]
            N(f"[{meth}]   period {p}: weekday x period right {pct(x[f'{meth}_slot'].mean())}, weekday right "
              f"{pct((x[f'{meth}_wd'] == x.wd).mean())}, period right {pct((x[f'{meth}_period'] == x.period).mean())}")
    figure(D, O)
    N.save()


def figure(D, O):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    labels = [f"{w}{p}" for w in WD for p in range(1, 7)]
    fig = plt.figure(figsize=(22, 7.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.25)
    for k, w in enumerate(("w2", "w3")):
        ax = fig.add_subplot(gs[0, k])
        x = O[O.week == w]
        Mx = np.zeros((30, 30))
        for r in x.itertuples():
            Mx[labels.index(f"{r.wd}{r.period}"), labels.index(r.lr_pred)] += 1
        ax.imshow(Mx, cmap="Reds", vmin=0, vmax=1)
        for i in range(30):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#9ca3af", lw=0.6))
        for g in range(1, 5):
            ax.axhline(g * 6 - 0.5, color="#555555", lw=0.8)
            ax.axvline(g * 6 - 0.5, color="#555555", lw=0.8)
        ax.set_xticks(range(30)); ax.set_xticklabels(labels, fontsize=7, rotation=90)
        ax.set_yticks(range(30)); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("当てた曜日・時限（第1週で学習）")
        ax.set_ylabel(f"本当の曜日・時限（{'第2週' if w == 'w2' else '第3週'}）")
        ok = x.lr_slot.mean()
        ax.set_title(f"{'第2週' if w == 'w2' else '第3週'}：曜日・時限まで当たった {int(x.lr_slot.sum())}／30（{ok * 100:.1f}%）\n"
                     f"曜日 {(x.lr_wd == x.wd).mean() * 100:.1f}%　時限 {(x.lr_period == x.period).mean() * 100:.1f}%　"
                     f"上位3つに入った {x.lr_top3.mean() * 100:.1f}%", fontsize=11.5, loc="left")
    ax = fig.add_subplot(gs[0, 2])
    names = ["曜日・時限\n（30択）", "上位3つに\n入る", "時限の曜日\n（5択）", "時限\n（6択）", "日の曜日\n（5択）", "土日か平日か\n（日ごと）"]
    chance = [1 / 30, 0.1, 0.2, 1 / 6, 0.2, 0.5]
    xs = np.arange(len(names))
    for k, (w, col) in enumerate((("w2", "#d0632b"), ("w3", "#3f8f4f"))):
        x = O[O.week == w]
        dd = D[D.true.isin(WD) & D.day.isin(W.W2 if w == "w2" else W.W3)]
        de = D[D.day.isin(W.W2 if w == "w2" else W.W3)]
        vals = [x.lr_slot.mean(), x.lr_top3.mean(), (x.lr_wd == x.wd).mean(), (x.lr_period == x.period).mean(), dd.correct.mean(),
                (de.weekend_true == de.weekend_pred_d).mean()]
        ax.bar(xs + (k - 0.5) * 0.36, np.array(vals) * 100, 0.36, color=col, label="第2週" if w == "w2" else "第3週")
        for xi, vi in zip(xs + (k - 0.5) * 0.36, vals):
            ax.text(xi, vi * 100 + 1.5, f"{vi * 100:.0f}", ha="center", fontsize=9)
    for xi, c in zip(xs, chance):
        ax.plot([xi - 0.4, xi + 0.4], [c * 100, c * 100], color="#111111", lw=1.6, ls="--")
    ax.plot([], [], color="#111111", lw=1.6, ls="--", label="偶然")
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("当たった割合（%）")
    ax.set_title("第1週で学習して当てた割合", fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_identify_weeks")


if __name__ == "__main__":
    main()

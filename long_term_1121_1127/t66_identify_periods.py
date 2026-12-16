"""
t66: weekdays only. Learn on week 1 (11/23-27), then tell, for every period 1-6 of weeks 2 and 3 (11/30-12/04,
12/07-11), which weekday and which period it is. Weekend days are not used for learning (they only set T for SD/T).
RSSI sheet only, the 148 links usable in all three weeks.

Every window (17 samples, moved by one, stamped at its first sample) lying wholly inside a period is one example; its
label is weekday x period (30 classes). For a period of week 2 or 3 the log probabilities of its windows are added and
the most likely class is taken (also the top 3, the weekday alone and the period alone).

Feature sets compared (all standardised on week 1, missing = the week-1 median):
  F0  log(SD / T) of the 148 links                                             (what t65 used)
  F1  per node: mean log(SD / T) over the links of the node (18)                (changes happen near the nodes, t58)
  F2  raw level: window mean of the 36-s values minus the link's median of the week-1 nights 1-5 h (148)
  F3  per node: mean raw level change over its links (18)
  F4  F1 + F3 (36)
  F5  per room (the 9 rooms with links, t46): mean log(SD / T) and mean level change of the links over the room (18)
  F6  F4 + F5 (54)
Classifiers: multinomial logistic regression (L2, C = 0.05) and linear discriminant analysis (shrinkage).
Separate 6-class (period) and 5-class (weekday) models are also trained on F4 for the period alone and the weekday
alone. Two checks: (a) the best possible from the bookings: if the use of the rooms (booked >= half the period, from
the reservation screens) were sensed perfectly, how many periods of weeks 2-3 would match the week-1 period with the same
pattern (ties shared)? For the 12 rooms and for the 3 rooms with a node inside. (b) Training on weeks 1 and 2, testing
on week 3.

Output fig_identify_periods (.png/.pdf), t66_identify_numbers.txt
"""
import os

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import mlfeat
import t29_map as M
from common import save

N = W.Notes(os.path.join(W.HERE, "t66_identify_numbers.txt"))
WD = ["月", "火", "水", "木", "金"]


def pct(x):
    return f"{100 * x:.2f} %"


def build(J, X):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    d, s = J["d"], J["sec"]
    lsd = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    Y = X[links]
    wmean = mlfeat.roll(Y, W.L, 5).mean().values                       # window mean of the raw values
    night = np.isin(d, W.W1[2:]) & (s >= W.hm("01:00")) & (s < W.hm("05:00"))
    base = np.nanmedian(Y.values[night], 0)
    lev = wmean - base[None, :]
    nodes = sorted(M.NODES)
    ends = [tuple(map(int, lk.split("-"))) for lk in links]
    nmask = np.array([[n in e for e in ends] for n in nodes], float)    # node x link
    def per_node(A):
        ok = np.isfinite(A)
        num = np.where(ok, A, 0) @ nmask.T
        den = ok.astype(float) @ nmask.T
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    R = W.rooms_over(links)
    rooms = [r for r, c in R.items() if len(c) and r != "5271"]
    def per_room(A):
        return np.column_stack([np.nanmean(A[:, R[r]], 1) for r in rooms])
    F = {"F0": lsd, "F1": per_node(lsd), "F2": lev, "F3": per_node(lev)}
    F["F4"] = np.hstack([F["F1"], F["F3"]])
    F["F5"] = np.hstack([per_room(lsd), per_room(lev)])
    F["F6"] = np.hstack([F["F4"], F["F5"]])
    N(f"[features] links {len(links)}, nodes {len(nodes)}, rooms with links {rooms}")
    return F


def slots(J):
    d, s = J["d"], J["sec"]
    slot = np.full(len(d), -1)
    keys = []
    for day in W.CLASS_DAYS:
        for p, (a, b) in W.PERIODS.items():
            m = (d == day) & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            slot[m] = len(keys)
            keys.append((day, W.week_of(day), W.DOW[day], p))
    return slot, keys


def evaluate(F, slot, keys, model, target="slot"):
    wk = np.array([keys[k][1] if k >= 0 else "" for k in slot])
    lab = np.array([(f"{keys[k][2]}{keys[k][3]}" if target == "slot" else (keys[k][2] if target == "wd" else str(keys[k][3])))
                    if k >= 0 else "" for k in slot])
    tr = (slot >= 0) & (wk == "w1")
    med = np.nanmedian(F[tr], 0)
    X = np.where(np.isfinite(F), F, med[None, :])
    good = np.isfinite(med)
    X = X[:, good]
    sc = StandardScaler().fit(X[tr])
    clf = (LogisticRegression(max_iter=3000, C=0.05) if model == "lr" else
           LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(sc.transform(X[tr]), lab[tr])
    cl = list(clf.classes_)
    out = []
    for k, (day, w, wd, p) in enumerate(keys):
        if w == "w1":
            continue
        m = slot == k
        lp = clf.predict_log_proba(sc.transform(X[m])).sum(0)
        order = np.argsort(-lp)
        out.append(dict(day=day, week=w, wd=wd, period=p, pred=cl[order[0]], top3=[cl[i] for i in order[:3]]))
    return pd.DataFrame(out)


def score(O, target="slot"):
    r = {}
    for w in ("w2", "w3"):
        x = O[O.week == w]
        if target == "slot":
            truth = x.wd + x.period.astype(str)
            r[w] = dict(slot=np.mean(x.pred == truth), top3=np.mean([t in tp for t, tp in zip(truth, x.top3)]),
                        wd=np.mean(x.pred.str[0] == x.wd), period=np.mean(x.pred.str[1].astype(int) == x.period))
        elif target == "wd":
            r[w] = dict(wd=np.mean(x.pred == x.wd))
        else:
            r[w] = dict(period=np.mean(x.pred.astype(int) == x.period))
    return r


def main():
    J = W.judgement()
    t, X = W.data()
    F = build(J, X)
    slot, keys = slots(J)
    N("[setup] training: week-1 windows inside periods 1-6 of the class days (weekends not used); test: weeks 2 and 3; "
      "chance: weekday x period 3.33 %, top 3 10.00 %, weekday 20.00 %, period 16.67 %")
    table = []
    for fs in ("F0", "F1", "F2", "F3", "F4", "F5", "F6"):
        for model in ("lr", "lda"):
            r = score(evaluate(F[fs], slot, keys, model))
            table.append(dict(features=fs, model=model, **{f"{k}_{w}": v for w in r for k, v in r[w].items()}))
            N(f"[30 classes] {fs} {model}: " + "; ".join(
                f"{w} weekday x period {pct(r[w]['slot'])}, top 3 {pct(r[w]['top3'])}, weekday {pct(r[w]['wd'])}, period {pct(r[w]['period'])}"
                for w in r))
    T = pd.DataFrame(table)
    sep = {}
    for target in ("period", "wd"):
        for model in ("lr", "lda"):
            r = score(evaluate(F["F4"], slot, keys, model, target=target), target)
            key = "period" if target == "period" else "wd"
            sep[(target, model)] = r
            N(f"[{'6 classes, period' if target == 'period' else '5 classes, weekday'}] F4 {model}: " +
              "; ".join(f"{w} {pct(r[w][key])}" for w in r))
    T.to_csv(os.path.join(W.HERE, "t66_identify_table.csv"), index=False, float_format="%.4f")
    bound = booking_bound()
    two_weeks_training(F, slot, keys)
    figure(T, sep, bound)
    N.save()


def booking_bound():
    S = W.schedule()
    rooms12 = [r for r in W.ROOMS13 if r != "5271"]
    def vec(day, p, rooms):
        a, b = W.PERIODS[p]
        return tuple(int(sum(W.booked(S, day, r, W.hm(a), W.hm(b))) >= 0.5) for r in rooms)
    out = {}
    for name, rooms in (("12", rooms12), ("3", ["5251", "5351", "5451"])):
        train = {(W.DOW[d], p): vec(d, p, rooms) for d in W.W1[2:] for p in W.PERIODS}
        for w, days in (("w2", W.W2[2:]), ("w3", W.W3[2:])):
            ok = 0.0
            for d in days:
                for p in W.PERIODS:
                    v = vec(d, p, rooms)
                    dist = {k: sum(x != y for x, y in zip(v, t)) for k, t in train.items()}
                    best = [k for k, x in dist.items() if x == min(dist.values())]
                    ok += ((W.DOW[d], p) in best) / len(best)
            out[(name, w)] = ok / 30
            N(f"[bound] use of the {name} rooms sensed perfectly, {w}: weekday x period right {pct(ok / 30)} (ties shared)")
    return out


def two_weeks_training(F, slot, keys):
    wk = np.array([keys[k][1] if k >= 0 else "" for k in slot])
    lab = np.array([f"{keys[k][2]}{keys[k][3]}" if k >= 0 else "" for k in slot])
    for fs in ("F0", "F1"):
        A = F[fs]
        tr = (slot >= 0) & np.isin(wk, ["w1", "w2"])
        med = np.nanmedian(A[tr], 0)
        Xf = np.where(np.isfinite(A), A, med[None, :])[:, np.isfinite(med)]
        sc = StandardScaler().fit(Xf[tr])
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Xf[tr]), lab[tr])
        cl = list(clf.classes_)
        ok = top3 = 0
        for k, (day, w, wd, p) in enumerate(keys):
            if w != "w3":
                continue
            o = np.argsort(-clf.predict_log_proba(sc.transform(Xf[slot == k])).sum(0))
            ok += cl[o[0]] == f"{wd}{p}"
            top3 += f"{wd}{p}" in [cl[i] for i in o[:3]]
        N(f"[weeks 1+2 -> week 3] {fs} lda: weekday x period {ok} of 30 ({pct(ok / 30)}), top 3 {pct(top3 / 30)}")


def figure(T, sep, bound):
    import matplotlib.pyplot as plt
    M._font()
    names = {"F0": "SD/T\n148リンク", "F1": "SD/T\nノードごと", "F2": "受信の強さの変化\n148リンク", "F3": "受信の強さの変化\nノードごと",
             "F4": "F1＋F3", "F5": "部屋ごと\n（SD/T＋強さ）", "F6": "F4＋F5"}
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.8), gridspec_kw=dict(width_ratios=[1.5, 1.5, 0.9]))
    x = np.arange(len(names))
    for ax, col, title, ch in ((axes[0], "slot", "曜日・時限まで当たった割合（30択）", 1 / 30), (axes[1], "top3", "上位3つに入った割合", 0.1)):
        wb = 0.2
        for k, (w, model, c) in enumerate((("w2", "lr", "#d0632b"), ("w3", "lr", "#3f8f4f"), ("w2", "lda", "#f2b48f"), ("w3", "lda", "#a8d5b0"))):
            v = [T[(T.features == f) & (T.model == model)][f"{col}_{w}"].iloc[0] * 100 for f in names]
            ax.bar(x + (k - 1.5) * wb, v, wb, color=c, label=f"{'第2週' if w == 'w2' else '第3週'}・{'ロジスティック回帰' if model == 'lr' else '判別分析'}")
            for xi, vi in zip(x + (k - 1.5) * wb, v):
                ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=7.5)
        ax.axhline(ch * 100, color="#111111", lw=1.4, ls="--", label="偶然")
        if col == "slot":
            for nm, ls in (("3", ":"), ("12", "-.")):
                b = np.mean([bound[(nm, w)] for w in ("w2", "w3")]) * 100
                ax.axhline(b, color="#7a3b9c", lw=1.4, ls=ls,
                           label=f"予約が完全に分かった場合（{'中にノードがある3部屋' if nm == '3' else '12部屋'}、2週の平均）")
        ax.set_xticks(x); ax.set_xticklabels(list(names.values()), fontsize=8.5)
        ax.set_ylabel("割合（%）")
        ax.set_title(title, fontsize=12, loc="left")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
        ax.set_ylim(0, 100 if col == "slot" else 85)
    ax = axes[2]
    labels = ["時限だけ\n（6択）", "曜日だけ\n（5択）"]
    xs = np.arange(2)
    for k, (w, c) in enumerate((("w2", "#d0632b"), ("w3", "#3f8f4f"))):
        v = [max(sep[("period", m)][w]["period"] for m in ("lr", "lda")) * 100, max(sep[("wd", m)][w]["wd"] for m in ("lr", "lda")) * 100]
        ax.bar(xs + (k - 0.5) * 0.36, v, 0.36, color=c, label="第2週" if w == "w2" else "第3週")
        for xi, vi in zip(xs + (k - 0.5) * 0.36, v):
            ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=9)
    for xi, ch in zip(xs, (1 / 6, 0.2)):
        ax.plot([xi - 0.4, xi + 0.4], [ch * 100, ch * 100], color="#111111", lw=1.4, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("当たった割合（%）")
    ax.set_title("別々に学習（F4、良いほうのモデル）", fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_identify_periods")


if __name__ == "__main__":
    main()

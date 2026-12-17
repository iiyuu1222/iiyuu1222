"""
t84: values shifted by one week (and two weeks), in detail. Assumption tested: the timetable repeats every week, so the
same weekday and period should look alike in different weeks, and where the bookings change between the weeks, the
values should change with them.
Value of a link in a slot (class day x period 1-6): mean log(SD/T) of its 10-min windows inside the period (the value
against the link's threshold; T from the weekend daytime, one T for all weeks). The 148 links usable in all weeks.
Pairs of weeks: 1-2 and 2-3 (one week apart), 1-3 (two weeks apart).
  A. day likeness: correlation of the 148 x 6 values between every two class days (15 x 15)
  B. per link: correlation over the 30 slots between two weeks with the weekdays matched, against the same with the
     weekdays mismatched (the 4 other rotations of Monday-Friday); which links repeat week to week
  C. per period: correlation of the 148 values of a slot with the same slot of the other week, against the same period
     on another weekday of the other week
  D. per room, when the booking of a slot changes between the weeks (class -> no booking, no booking -> class) against
     when it stays: the change of the room's radio score. The score is the out-of-sample probability of t83 (inverse,
     radio only, trained on the two other weeks; no data from the future of the same day), taken as log-odds.
  E. per room with a node inside: the same with the plain link values: mean of log(SD/T) of the links of the node in
     the room (no model at all).

Output fig_week_shift_detail (.png/.pdf), t84_week_shift_numbers.txt, t84_link_repeat.csv, t84_slot_changes.csv
"""
import itertools
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t81_no_future as T81
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t84_week_shift_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
INNODE = {"5251": 9, "5351": 13, "5451": 16}
WEEKS = ["w1", "w2", "w3"]
PAIRS = [("w1", "w2"), ("w2", "w3"), ("w1", "w3")]


def pct(x):
    return f"{100 * x:.2f} %"


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return np.corrcoef(a[m], b[m])[0, 1]


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"])
    cols = np.where(J["all"])[0]
    names = [links[c] for c in cols]
    meta, F = T81.features(J, X[links].values.astype(float), cols, J["T"].astype(float), 100)
    n = len(cols)
    V = F[:, :n]                                         # 90 slots x 148 links
    Y = T70.labels(S, meta)
    days = W.CLASS_DAYS
    wd = {d: pd.Timestamp(d).dayofweek for d in days}
    slot = {(r.day, r.period): i for i, r in enumerate(meta.itertuples())}

    def week_mat(w):
        ds = [d for d in days if W.week_of(d) == w]
        return np.array([[V[slot[(d, p)]] for p in range(1, 7)] for d in ds])   # 5 x 6 x 148
    M = {w: week_mat(w) for w in WEEKS}
    # A. day likeness
    D = np.array([np.r_[[V[slot[(d, p)]] for p in range(1, 7)]].ravel() for d in days])
    C = np.array([[corr(D[i], D[j]) for j in range(15)] for i in range(15)])
    for lag, lab in ((1, "one week apart"), (2, "two weeks apart")):
        same, other = [], []
        for i in range(15):
            for j in range(15):
                wi, wj = int(W.week_of(days[i])[1]), int(W.week_of(days[j])[1])
                if wj - wi == lag:
                    (same if wd[days[i]] == wd[days[j]] else other).append(C[i, j])
        N(f"[A] {lab}: day correlation same weekday {np.mean(same):.3f} ({len(same)} pairs), other weekday {np.mean(other):.3f} ({len(other)})")
    best = sum(1 for i in range(15) if wd[days[int(np.nanargmax(np.where([W.week_of(days[j]) != W.week_of(days[i]) for j in range(15)], C[i], -9)))]] == wd[days[i]])
    N(f"[A] days whose most alike day in another week is the same weekday: {best} of 15")
    # B. per link
    rep = []
    for a, b in PAIRS:
        for k, l in enumerate(names):
            A_, B_ = M[a][:, :, k], M[b][:, :, k]
            matched = corr(A_.ravel(), B_.ravel())
            mis = np.nanmean([corr(A_.ravel(), np.roll(B_, s, axis=0).ravel()) for s in range(1, 5)])
            rep.append(dict(pair=f"{a}-{b}", link=l, matched=matched, mismatched=mis))
    Rp = pd.DataFrame(rep)
    Rp.to_csv(os.path.join(W.HERE, "t84_link_repeat.csv"), index=False, float_format="%.4f")
    for pr in ("w1-w2", "w2-w3", "w1-w3"):
        z = Rp[Rp.pair == pr]
        N(f"[B] weeks {pr}: per-link correlation over the 30 slots, weekdays matched {z.matched.mean():.3f} (median {z.matched.median():.3f}), "
          f"mismatched {z.mismatched.mean():.3f}; links with matched > mismatched {int((z.matched > z.mismatched).sum())} of {len(z)}, "
          f"matched >= 0.5 {int((z.matched >= 0.5).sum())}")
    g = Rp.groupby("link")[["matched", "mismatched"]].mean()
    g["gain"] = g.matched - g.mismatched
    N("[B] links that repeat best week to week (mean over the 3 pairs, matched - mismatched): " +
      ", ".join(f"{l} {r.matched:.2f} ({r.gain:+.2f})" for l, r in g.sort_values("gain", ascending=False).head(10).iterrows()))
    inr = [l for l in names if any(str(nd) in l.split("-") for nd in INNODE.values())]
    N(f"[B] links with a classroom node: matched {g.loc[inr].matched.mean():.3f}, mismatched {g.loc[inr].mismatched.mean():.3f}; "
      f"other links {g.drop(inr).matched.mean():.3f}, {g.drop(inr).mismatched.mean():.3f}")
    # C. per period
    for p in range(1, 7):
        same, other = [], []
        for a, b in PAIRS[:2]:
            for i in range(5):
                same.append(corr(M[a][i, p - 1], M[b][i, p - 1]))
                other.extend(corr(M[a][i, p - 1], M[b][j, p - 1]) for j in range(5) if j != i)
        N(f"[C] period {p}: 148-link pattern vs the same slot one week later {np.nanmean(same):.3f}, vs the same period on another weekday {np.nanmean(other):.3f}")
    # D/E. booking changes
    P83 = pd.read_csv(os.path.join(W.HERE, "t83_inverse.csv"), dtype={"room": str})
    P83 = P83[(P83.method == "inverse flat") & P83.train.str.contains(r"\+")]
    sc = {(r.room, r.day, r.period): np.log(np.clip(r.prob, 1e-4, 1 - 1e-4) / (1 - np.clip(r.prob, 1e-4, 1 - 1e-4))) for r in P83.itertuples()}
    rows = []
    for a, b in PAIRS:
        da = [d for d in days if W.week_of(d) == a]
        db = [d for d in days if W.week_of(d) == b]
        for x, y in zip(da, db):
            for p in range(1, 7):
                for room in ROOMS:
                    ya, yb = Y[room][slot[(x, p)]], Y[room][slot[(y, p)]]
                    if ya < 0 or yb < 0:
                        continue
                    kind = {(1, 1): "class both", (0, 0): "none both", (1, 0): "class removed", (0, 1): "class added"}[(ya, yb)]
                    d_score = sc.get((room, y, p), np.nan) - sc.get((room, x, p), np.nan)
                    d_link = np.nan
                    if room in INNODE:
                        k = [i for i, l in enumerate(names) if str(INNODE[room]) in l.split("-")]
                        d_link = np.nanmean(V[slot[(y, p)], k]) - np.nanmean(V[slot[(x, p)], k])
                    rows.append(dict(pair=f"{a}-{b}", room=room, day_a=x, day_b=y, period=p, kind=kind, d_score=d_score, d_link=d_link))
    Q = pd.DataFrame(rows)
    Q.to_csv(os.path.join(W.HERE, "t84_slot_changes.csv"), index=False, float_format="%.4f")
    for grp, m in (("all 12 rooms", Q.room.notna()), ("node rooms", Q.room.isin(NODE_ROOMS)), ("other rooms", ~Q.room.isin(NODE_ROOMS))):
        z = Q[m]
        N(f"[D] {grp}: slots class both {int((z.kind == 'class both').sum())}, none both {int((z.kind == 'none both').sum())}, "
          f"added {int((z.kind == 'class added').sum())}, removed {int((z.kind == 'class removed').sum())}; "
          f"mean change of the radio score (log-odds): " + ", ".join(f"{k} {z[z.kind == k].d_score.mean():+.2f}" for k in ("class added", "class removed", "class both", "none both")))
        ad, rm = z[z.kind == "class added"].d_score.dropna().values, z[z.kind == "class removed"].d_score.dropna().values
        if len(ad) and len(rm):
            N(f"[D] {grp}: the score went up when a class was added in {pct((ad > 0).mean())}, down when removed in {pct((rm < 0).mean())}; "
              f"added vs removed told apart (AUC of the change) {((ad[:, None] > rm[None, :]).mean() + 0.5 * (ad[:, None] == rm[None, :]).mean()):.3f}")
    z = Q[Q.room.isin(NODE_ROOMS)]
    ad, rm = z[z.kind == "class added"].d_link.dropna().values, z[z.kind == "class removed"].d_link.dropna().values
    N(f"[E] node rooms, plain link values of the node in the room (log SD/T): mean change " +
      ", ".join(f"{k} {z[z.kind == k].d_link.mean():+.3f}" for k in ("class added", "class removed", "class both", "none both")) +
      (f"; up when added {pct((ad > 0).mean())}, down when removed {pct((rm < 0).mean())}" if len(ad) and len(rm) else ""))
    figure(C, days, Rp, Q)
    N.save()


def figure(C, days, Rp, Q):
    import matplotlib.pyplot as plt
    import t29_map as M_
    M_._font()
    fig = plt.figure(figsize=(18, 10.5))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)
    a_ = fig.add_subplot(gs[0, 0])
    im = a_.imshow(C, cmap="RdBu_r", vmin=0.2, vmax=0.8)
    lab = [f"{d[5:7].lstrip('0')}/{d[8:].lstrip('0')}{'月火水木金'[pd.Timestamp(d).dayofweek]}" for d in days]
    a_.set_xticks(range(15)); a_.set_xticklabels(lab, rotation=90, fontsize=8)
    a_.set_yticks(range(15)); a_.set_yticklabels(lab, fontsize=8)
    for e in (4.5, 9.5):
        a_.axhline(e, color="#111111", lw=1); a_.axvline(e, color="#111111", lw=1)
    fig.colorbar(im, ax=a_, fraction=0.045).set_label("相関")
    a_.set_title("(a) 授業日どうしの似かた（148リンク×6時限）", fontsize=10.5, loc="left")
    a_ = fig.add_subplot(gs[0, 1])
    for pr, col in (("w1-w2", "#2a6fb0"), ("w2-w3", "#d0632b"), ("w1-w3", "#7a3b9c")):
        z = Rp[Rp.pair == pr]
        a_.scatter(z.mismatched, z.matched, s=10, color=col, alpha=0.6, label={"w1-w2": "第1週と第2週", "w2-w3": "第2週と第3週", "w1-w3": "第1週と第3週（2週ずれ）"}[pr])
    a_.plot([-0.5, 1], [-0.5, 1], color="#111111", lw=1, ls="--")
    a_.set_xlabel("曜日をずらして並べたときの相関"); a_.set_ylabel("同じ曜日・時限で並べたときの相関")
    a_.legend(frameon=False, fontsize=8.5)
    a_.set_title("(b) リンクごと：1週間ずらして同じ曜日・時限と比べる", fontsize=10.5, loc="left")
    a_ = fig.add_subplot(gs[0, 2])
    g = Rp.groupby("link")[["matched", "mismatched"]].mean()
    g = (g.matched - g.mismatched).sort_values()
    a_.hist(g, bins=np.arange(-0.4, 0.71, 0.05), color="#2f6db3")
    a_.axvline(0, color="#111111", lw=1)
    a_.set_xlabel("同じ曜日の相関 − 曜日をずらした相関（3組の平均）"); a_.set_ylabel("リンクの数")
    a_.set_title(f"(c) 148リンクのうち {int((g > 0).sum())} 本で、同じ曜日の方が似る", fontsize=10.5, loc="left")
    kinds = [("class added", "授業が増えた", "#d0632b"), ("class removed", "授業がなくなった", "#2f6db3"),
             ("class both", "両週とも授業", "#e8a33c"), ("none both", "両週とも予約なし", "#9aa4b1")]
    for c_, (grp, m, ttl) in enumerate((("node", Q.room.isin(NODE_ROOMS), "(d) ノードのある3部屋"), ("other", ~Q.room.isin(NODE_ROOMS), "(e) ほかの9部屋"))):
        a_ = fig.add_subplot(gs[1, c_])
        data = [Q[m & (Q.kind == k)].d_score.dropna().values for k, _, _ in kinds]
        bp = a_.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="#111111"))
        for patch, (_, _, col) in zip(bp["boxes"], kinds):
            patch.set_facecolor(col)
        a_.axhline(0, color="#111111", lw=1, ls="--")
        a_.set_xticklabels([f"{l}\n（{len(d)}）" for (_, l, _), d in zip(kinds, data)], fontsize=9)
        a_.set_ylabel("電波の点数の変化（後の週 − 前の週、対数オッズ）")
        a_.set_title(f"{ttl}：1週間で予約が変わった時限", fontsize=10.5, loc="left")
    a_ = fig.add_subplot(gs[1, 2])
    z = Q[Q.room.isin(NODE_ROOMS)]
    data = [z[z.kind == k].d_link.dropna().values for k, _, _ in kinds]
    bp = a_.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="#111111"))
    for patch, (_, _, col) in zip(bp["boxes"], kinds):
        patch.set_facecolor(col)
    a_.axhline(0, color="#111111", lw=1, ls="--")
    a_.set_xticklabels([f"{l}\n（{len(d)}）" for (_, l, _), d in zip(kinds, data)], fontsize=9)
    a_.set_ylabel("教室の中のノードのリンクの log(SD/T) の変化")
    a_.set_title("(f) ノードのある3部屋：モデルなしの値そのもの", fontsize=10.5, loc="left")
    for a_ in fig.axes:
        if a_.get_label() != "<colorbar>":
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    save(fig, "fig_week_shift_detail")


if __name__ == "__main__":
    main()

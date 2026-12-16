"""
t57: weeks shifted. Assumption: the same weekday and the same period give the same situation (the timetable repeats
every week). The three weeks (class days 11/23-27, 11/30-12/04, 12/07-11) are compared with one another, link by link.
RSSI sheet only, judgement of three_weeks.py, the 148 links usable in all three weeks. (The two-week version is in
old_versions/two_weeks_analysis/.)

Value of a link in a slot (day, period 1-6): share of "reaction" among its windows lying wholly inside the period.
  1. Day-to-day likeness: for each pair of the 15 class days, the Pearson correlation of the 148 x 6 values. If the
     assumption holds, a day is most like the same weekday of another week.
  2. Per link: for each pair of weeks, mean |week a - week b| over the 30 slots of the same weekday, against the same
     with the weekday changed (day k of week a against day k' != k of week b); averaged over the three pairs of weeks.
  3. Rooms (t63 table, 13 rooms, links over the room): for each pair of weeks, the slots (1-5限) whose booking differs
     (booked >= half the period in one week only) against the slots booked alike.

Output fig_week_shift (.png/.pdf), t57_week_shift_numbers.txt, t57_link_slots.csv
"""
import itertools
import os

import numpy as np
import pandas as pd

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t57_week_shift_numbers.txt"))
WK = list(W.WEEKS)
PAIRS = list(itertools.combinations(range(3), 2))
JA = {0: "第 1 週", 1: "第 2 週", 2: "第 3 週"}
COL = {(0, 1): "#2a6fb0", (1, 2): "#d0632b", (0, 2): "#7a3b9c"}


def pct(x):
    return f"{100 * x:.2f} %"


def slots(J):
    use = np.where(J["all"])[0]
    lab = J["lab"][:, use]
    d, s = J["d"], J["sec"]
    V = np.full((len(W.CLASS_DAYS), 6, len(use)), np.nan)
    for i, day in enumerate(W.CLASS_DAYS):
        for p, (a, b) in W.PERIODS.items():
            m = (d == day) & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            q = lab[m]
            ok = (q >= 0).sum(0)
            V[i, p - 1] = np.where(ok > 0, (q == 2).sum(0) / np.maximum(ok, 1), np.nan)
    return V, J["links"][use]


def main():
    J = W.judgement()
    V, links = slots(J)
    rows = [dict(link=lk, day=day, period=p + 1, share=V[i, p, j]) for i, day in enumerate(W.CLASS_DAYS)
            for p in range(6) for j, lk in enumerate(links)]
    pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t57_link_slots.csv"), index=False, float_format="%.4f")
    nd = len(W.CLASS_DAYS)
    wk_of, dow_of = np.arange(nd) // 5, np.arange(nd) % 5
    # 1. day-to-day likeness
    F = V.reshape(nd, -1)
    ok = np.all(np.isfinite(F), 0)
    C = np.corrcoef(F[:, ok])
    N(f"[days] values per day: {ok.sum()} ({len(links)} links x 6 periods, slots with data on every day)")
    best = 0
    for i, day in enumerate(W.CLASS_DAYS):
        other = np.where(wk_of != wk_of[i])[0]
        k = other[np.argmax(C[i, other])]
        best += dow_of[k] == dow_of[i]
        N(f"[days] {W.label_day(day)}: most alike day of another week {W.label_day(W.CLASS_DAYS[k])} ({C[i, k]:.3f}); "
          "same weekday of the other weeks " + ", ".join(f"{W.label_day(W.CLASS_DAYS[j])} {C[i, j]:.3f}"
                                                          for j in other if dow_of[j] == dow_of[i]))
    N(f"[days] class days whose most alike day of another week is the same weekday: {best} of {nd}")
    same = [C[i, j] for i in range(nd) for j in range(nd) if wk_of[i] != wk_of[j] and dow_of[i] == dow_of[j]]
    oth = [C[i, j] for i in range(nd) for j in range(nd) if wk_of[i] != wk_of[j] and dow_of[i] != dow_of[j]]
    within = [C[i, j] for i in range(nd) for j in range(nd) if i != j and wk_of[i] == wk_of[j]]
    N(f"[days] mean correlation: same weekday across weeks {np.mean(same):.3f}, other weekday across weeks {np.mean(oth):.3f}, "
      f"other weekday within a week {np.mean(within):.3f}")
    for a, b in PAIRS:
        sm = [C[a * 5 + k, b * 5 + k] for k in range(5)]
        ot = [C[a * 5 + k, b * 5 + j] for k in range(5) for j in range(5) if j != k]
        N(f"[days]   {WK[a]} vs {WK[b]}: same weekday {np.mean(sm):.3f}, other weekday {np.mean(ot):.3f}")
    # 2. per link
    B = [V[k * 5:(k + 1) * 5] for k in range(3)]
    dsame = np.nanmean([np.nanmean(np.abs(B[a] - B[b]), axis=(0, 1)) for a, b in PAIRS], axis=0)
    dother = np.nanmean([np.nanmean([np.abs(B[a][i] - B[b][k]) for i in range(5) for k in range(5) if k != i], axis=(0, 1))
                         for a, b in PAIRS], axis=0)
    act = np.nanmean(V, axis=(0, 1))
    N(f"[links] mean |week a - week b| per link (three pairs of weeks): same weekday median {np.median(dsame):.4f}, "
      f"weekday changed median {np.median(dother):.4f}; links where the same weekday is closer: {pct(np.mean(dsame < dother))}")
    busy = act >= np.median(act)
    N(f"[links] links with mean share at or above the median ({busy.sum()}): same weekday closer in {pct(np.mean((dsame < dother)[busy]))}; "
      f"below the median: {pct(np.mean((dsame < dother)[~busy]))}")
    for a, b in PAIRS:
        diff = (B[a] - B[b]).reshape(-1)
        diff = diff[np.isfinite(diff)]
        x, y = B[a].reshape(-1), B[b].reshape(-1)
        m = np.isfinite(x) & np.isfinite(y)
        N(f"[slots] {WK[a]} vs {WK[b]}, link x slot: |diff| <= 0.05 {pct(np.mean(np.abs(diff) <= 0.05))}, |diff| > 0.20 "
          f"{pct(np.mean(np.abs(diff) > 0.2))}; Pearson r {np.corrcoef(x[m], y[m])[0, 1]:.3f}")
    for p in range(6):
        rs = []
        for a, b in PAIRS:
            x, y = B[a][:, p].reshape(-1), B[b][:, p].reshape(-1)
            m = np.isfinite(x) & np.isfinite(y)
            rs.append(np.corrcoef(x[m], y[m])[0, 1])
        N(f"[slots]   {p + 1}限: r between weeks (1-2, 1-3, 2-3) " + ", ".join(f"{r:.3f}" for r in rs) +
          f"; mean share week 1 {pct(np.nanmean(B[0][:, p]))}, week 2 {pct(np.nanmean(B[1][:, p]))}, week 3 {pct(np.nanmean(B[2][:, p]))}")
    # 3. rooms
    R = pd.read_csv(os.path.join(W.HERE, "t63_three_weeks_rooms.csv"), dtype={"room": str})
    R = R[(R.period <= 5)]
    R["b"] = R.booked >= 0.5
    R["dow"] = pd.to_datetime(R.day).dt.dayofweek
    R = R[R.dow < 5]
    P = R.pivot_table(index=["room", "dow", "period"], columns="week", values=["reaction_share", "b"], aggfunc="first")
    P.columns = [f"{a}_{b}" for a, b in P.columns]
    P = P.reset_index()
    tot_hi = tot = 0
    for a, b in PAIRS:
        wa, wb = WK[a], WK[b]
        Q = P[np.isfinite(P[f"reaction_share_{wa}"].astype(float)) & np.isfinite(P[f"reaction_share_{wb}"].astype(float))].copy()
        Q["d"] = Q[f"reaction_share_{wa}"] - Q[f"reaction_share_{wb}"]
        alike = Q[Q[f"b_{wa}"] == Q[f"b_{wb}"]]
        differ = Q[Q[f"b_{wa}"] != Q[f"b_{wb}"]].copy()
        differ["signed"] = np.where(differ[f"b_{wa}"].astype(bool), differ.d, -differ.d)
        hi = int((differ.signed > 0).sum())
        tot_hi += hi
        tot += len(differ)
        N(f"[rooms] {wa} vs {wb} (room x weekday x period with data in both, {len(Q)}): booking alike {len(alike)}, |diff| median "
          f"{alike.d.abs().median():.4f}; booking differs {len(differ)}, booked week minus unbooked week median "
          f"{differ.signed.median():.4f}, higher in the booked week {hi} of {len(differ)}")
    N(f"[rooms] all three pairs of weeks: higher in the booked week {tot_hi} of {tot} ({pct(tot_hi / max(tot, 1))})")
    figure(C, B, dsame, dother)
    N.save()


def figure(C, B, dsame, dother):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig = plt.figure(figsize=(19, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.28)
    ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    nd = len(W.CLASS_DAYS)
    lab = [W.label_day(x) for x in W.CLASS_DAYS]
    Cd = C.copy()
    np.fill_diagonal(Cd, np.nan)
    lo, hi = np.floor(np.nanmin(Cd) * 20) / 20, np.ceil(np.nanmax(Cd) * 20) / 20
    im = ax[0].imshow(Cd, cmap="Blues", vmin=lo, vmax=hi)
    for i in range(nd):
        for j in range(nd):
            ax[0].text(j, i, "—" if i == j else f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                       color="white" if i != j and C[i, j] > lo + 0.7 * (hi - lo) else "#222222")
    for i in range(nd):
        for j in range(nd):
            if i // 5 != j // 5 and i % 5 == j % 5:
                ax[0].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#c2410c", lw=1.8))
    for k in (5, 10):
        ax[0].axhline(k - 0.5, color="#333333", lw=0.8)
        ax[0].axvline(k - 0.5, color="#333333", lw=0.8)
    ax[0].set_xticks(range(nd))
    ax[0].set_xticklabels(lab, rotation=70, fontsize=7.5)
    ax[0].set_yticks(range(nd))
    ax[0].set_yticklabels(lab, fontsize=7.5)
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.02, label="相関係数")
    for a, b in PAIRS:
        x, y = B[a].reshape(-1) * 100, B[b].reshape(-1) * 100
        m = np.isfinite(x) & np.isfinite(y)
        ax[1].scatter(x[m], y[m], s=3, alpha=0.22, color=COL[(a, b)], lw=0, label=f"{JA[a]}と{JA[b]}")
    ax[1].plot([0, 100], [0, 100], color="#555555", lw=0.8, ls="--")
    ax[1].set_xlabel("前の週の「反応あり」の割合（%）")
    ax[1].set_ylabel("あとの週の同じ曜日・時限（%）")
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(0, 100)
    leg = ax[1].legend(frameon=False, fontsize=9, markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax[2].scatter(dother * 100, dsame * 100, s=14, color="#7a3b9c", alpha=0.8, lw=0)
    mx = max(np.nanmax(dother), np.nanmax(dsame)) * 100 * 1.05
    ax[2].plot([0, mx], [0, mx], color="#555555", lw=0.8, ls="--")
    ax[2].set_xlabel("曜日を変えたときの差の平均（%）")
    ax[2].set_ylabel("同じ曜日の差の平均（%）")
    for a_ in ax[1:]:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abc"):
        a_.text(-0.12, 1.03, f"({s})", transform=a_.transAxes, fontsize=12)
    save(fig, "fig_week_shift")


if __name__ == "__main__":
    main()

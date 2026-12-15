"""
t57: one week shifted. Assumption: the same weekday and the same period give the same situation (the timetable repeats
every week). Week 1 (11/23-27) is compared with week 2 (11/30-12/04), link by link. RSSI sheet only, judgement of t53,
the 152 links usable in both weeks.

Value of a link in a slot (day, period 1-6): share of "reaction" among its windows lying wholly inside the period.
  1. Day-to-day likeness: for each pair of class days, the Pearson correlation of the 152 x 6 values. If the assumption
     holds, a day is most like the same weekday of the other week.
  2. Per link: mean |week 1 - week 2| over the 30 slots of the same weekday, against the same with the weekday changed
     (week-1 day k against week-2 day k', k' != k).
  3. Rooms (t53 table, 13 rooms, links over the room): the slots whose booking differs between the weeks (booked >= half
     the period in one week only) against the slots booked alike.

Output fig_week_shift (.png/.pdf), t57_week_shift_numbers.txt, t57_link_slots.csv
"""
import os

import numpy as np
import pandas as pd

import two_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t57_week_shift_numbers.txt"))
D1, D2 = W.W1[2:], W.W2[2:]


def pct(x):
    return f"{100 * x:.2f} %"


def slots(J):
    use = np.where(J["both"])[0]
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
    # 1. day-to-day likeness
    F = V.reshape(len(W.CLASS_DAYS), -1)
    ok = np.all(np.isfinite(F), 0)
    C = np.corrcoef(F[:, ok])
    N(f"[days] values per day: {ok.sum()} (152 links x 6 periods, slots with data on every day)")
    best = 0
    for i, day in enumerate(D1):
        r = C[i, 5:]
        k = int(np.argmax(r))
        best += k == i
        N(f"[days] {W.label_day(day)}: correlation with week-2 days " + ", ".join(f"{W.label_day(x)} {v:.3f}" for x, v in zip(D2, r)) +
          f" -> most alike {W.label_day(D2[k])}")
    N(f"[days] week-1 days whose most alike week-2 day is the same weekday: {best} of 5")
    same = [C[i, i + 5] for i in range(5)]
    other = [C[i, 5 + k] for i in range(5) for k in range(5) if k != i]
    within = [C[i, k] for i in range(5) for k in range(5) if k != i] + [C[5 + i, 5 + k] for i in range(5) for k in range(5) if k != i]
    N(f"[days] mean correlation: same weekday across weeks {np.mean(same):.3f}, other weekday across weeks {np.mean(other):.3f}, "
      f"other weekday within a week {np.mean(within):.3f}")
    # 2. per link
    A, B = V[:5], V[5:]
    dsame = np.nanmean(np.abs(A - B), axis=(0, 1))
    dother = np.nanmean([np.abs(A[i] - B[k]) for i in range(5) for k in range(5) if k != i], axis=(0, 1))
    act = np.nanmean(V, axis=(0, 1))
    N(f"[links] mean |week 1 - week 2| per link: same weekday median {np.median(dsame):.4f}, weekday changed median {np.median(dother):.4f}; "
      f"links where the same weekday is closer: {pct(np.mean(dsame < dother))}")
    busy = act >= np.median(act)
    N(f"[links] links with mean share at or above the median ({busy.sum()}): same weekday closer in {pct(np.mean((dsame < dother)[busy]))}; "
      f"below the median: {pct(np.mean((dsame < dother)[~busy]))}")
    diff = (A - B).reshape(-1)
    diff = diff[np.isfinite(diff)]
    N(f"[slots] link x slot, week 1 - week 2: median {np.median(diff):.4f}, |diff| <= 0.05 {pct(np.mean(np.abs(diff) <= 0.05))}, "
      f"|diff| > 0.20 {pct(np.mean(np.abs(diff) > 0.2))}")
    a, b = A.reshape(-1), B.reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    N(f"[slots] Pearson r between week 1 and week 2 over all link x slot values: {np.corrcoef(a[m], b[m])[0, 1]:.3f}")
    for p in range(6):
        x, y = A[:, p].reshape(-1), B[:, p].reshape(-1)
        m = np.isfinite(x) & np.isfinite(y)
        N(f"[slots]   {p + 1}限: r {np.corrcoef(x[m], y[m])[0, 1]:.3f}, mean week 1 {pct(np.mean(x[m]))}, week 2 {pct(np.mean(y[m]))}")
    # 3. rooms
    R = pd.read_csv(os.path.join(W.HERE, "t53_two_weeks_rooms.csv"), dtype={"room": str})
    R = R[R.period <= 5]
    R["b"] = R.booked >= 0.5
    R["dow"] = pd.to_datetime(R.day).dt.dayofweek
    R = R[R.dow < 5]
    P = R.pivot_table(index=["room", "dow", "period"], columns="week", values=["reaction_share", "b"], aggfunc="first")
    P.columns = [f"{a}_{b}" for a, b in P.columns]
    P = P.reset_index()
    P["d"] = P.reaction_share_w1 - P.reaction_share_w2
    alike = P[P.b_w1 == P.b_w2]
    differ = P[P.b_w1 != P.b_w2].copy()
    differ["signed"] = np.where(differ.b_w1, differ.d, -differ.d)       # booked week minus unbooked week
    N(f"[rooms] room x weekday x period (1-5限): {len(P)}; booking alike {len(alike)}, differs {len(differ)}")
    N(f"[rooms] booking alike: |week 1 - week 2| median {alike.d.abs().median():.4f}, mean {alike.d.abs().mean():.4f}")
    N(f"[rooms] booking differs: booked week minus unbooked week, median {differ.signed.median():.4f}, mean {differ.signed.mean():.4f}; "
      f"higher in the booked week {int((differ.signed > 0).sum())} of {len(differ)}")
    for r in differ.sort_values(["room", "dow", "period"]).itertuples():
        N(f"[rooms]   {r.room} {'月火水木金'[r.dow]} {r.period}限: booked in {'week 1' if r.b_w1 else 'week 2'}; "
          f"share week 1 {pct(r.reaction_share_w1)}, week 2 {pct(r.reaction_share_w2)}")
    figure(C, A, B, dsame, dother)
    N.save()


def figure(C, A, B, dsame, dother):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    lab = [W.label_day(x) for x in W.CLASS_DAYS]
    Cd = C.copy()
    np.fill_diagonal(Cd, np.nan)
    lo, hi = np.floor(np.nanmin(Cd) * 20) / 20, np.ceil(np.nanmax(Cd) * 20) / 20
    im = ax[0].imshow(Cd, cmap="Blues", vmin=lo, vmax=hi)
    for i in range(10):
        for j in range(10):
            ax[0].text(j, i, "—" if i == j else f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="white" if i != j and C[i, j] > lo + 0.7 * (hi - lo) else "#222222")
    for i in range(5):
        ax[0].add_patch(plt.Rectangle((i + 5 - 0.5, i - 0.5), 1, 1, fill=False, ec="#c2410c", lw=2))
        ax[0].add_patch(plt.Rectangle((i - 0.5, i + 5 - 0.5), 1, 1, fill=False, ec="#c2410c", lw=2))
    ax[0].set_xticks(range(10))
    ax[0].set_xticklabels(lab, rotation=60, fontsize=8.5)
    ax[0].set_yticks(range(10))
    ax[0].set_yticklabels(lab, fontsize=8.5)
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03, label="相関係数")
    a, b = A.reshape(-1) * 100, B.reshape(-1) * 100
    m = np.isfinite(a) & np.isfinite(b)
    ax[1].scatter(a[m], b[m], s=4, alpha=0.25, color="#2a6fb0", lw=0)
    ax[1].plot([0, 100], [0, 100], color="#555555", lw=0.8, ls="--")
    ax[1].set_xlabel("第 1 週の「反応あり」の割合（%）")
    ax[1].set_ylabel("第 2 週の同じ曜日・時限（%）")
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(0, 100)
    ax[2].scatter(dother * 100, dsame * 100, s=14, color="#7a3b9c", alpha=0.8, lw=0)
    mx = max(dother.max(), dsame.max()) * 100 * 1.05
    ax[2].plot([0, mx], [0, mx], color="#555555", lw=0.8, ls="--")
    ax[2].set_xlabel("曜日を変えたときの差の平均（%）")
    ax[2].set_ylabel("同じ曜日の差の平均（%）")
    for a_ in ax[1:]:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abc"):
        a_.text(-0.14, 1.03, f"({s})", transform=a_.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_week_shift")


if __name__ == "__main__":
    main()

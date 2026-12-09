# -*- coding: utf-8 -*-
"""
Task 8: does the RSSI fluctuation follow the class timetable?  (RSSI only; no environment data)

Timetable (given by the user):
  period 1  9:00-10:40 | period 2 10:50-12:30 | lunch 12:30-13:20 | period 3 13:20-15:00 | period 4 15:10-16:50 | period 5 17:00-18:40

Activity at 36-s resolution: SD (n-1) of each of the 123 links over 5 consecutive samples (3 min, centred; >= 4 valid samples),
then the median over the links (the activity index of t1, on a 3-min instead of a 10-min window). Minute profile = mean of the
samples that start in that minute, per day.

Times compared (all fixed by the timetable, nothing fitted):
  transition = the 10 min in which people change rooms: 8:50-9:00 (before period 1), 10:40-10:50, 12:30-12:40 (start of lunch),
               13:10-13:20 (end of lunch), 15:00-15:10, 16:50-17:00, 18:40-18:50 (after period 5)
  class core = each period without its first and last 10 min: 9:10-10:30, 11:00-12:20, 13:30-14:50, 15:20-16:40, 17:10-18:30
  lunch middle = 12:40-13:10;  night = 0:00-6:00
Offset test: the 7 transition windows are shifted together by -60 ... +60 min; score = mean activity inside the shifted windows
minus the mean over 8:00-19:30 of the same day(s). If the fluctuation follows the timetable, the score is highest near 0.
Per node: for every link, mean SD in the transitions / mean SD in the class cores (weekdays) = "movement ratio", and
mean SD in the weekday class cores / mean SD at the same hours at the weekend = "occupancy ratio"; per node the median over its
links (as sender or receiver). Means are used here because a 5-sample SD of integer RSSI takes only a few values.

Outputs: t8_days.csv, t8_transitions.csv, t8_offset.csv, t8_nodes.csv, fig_timetable_profile.(pdf|png), fig_timetable_offset.(pdf|png)
"""
from common import *

PERIODS = [("1", "09:00", "10:40"), ("2", "10:50", "12:30"), ("3", "13:20", "15:00"), ("4", "15:10", "16:50"), ("5", "17:00", "18:40")]
TRANS = [("before 1", "08:50"), ("1-2", "10:40"), ("lunch start", "12:30"), ("lunch end", "13:10"), ("3-4", "15:00"),
         ("4-5", "16:50"), ("after 5", "18:40")]
CORE = [("09:10", "10:30"), ("11:00", "12:20"), ("13:30", "14:50"), ("15:20", "16:40"), ("17:10", "18:30")]
DAYS = WEEKEND + HOLIDAY + WEEKDAY
OFFSETS = range(-60, 61)


def hm(s):
    return int(s[:2]) * 60 + int(s[3:])


def mask(spans):
    m = np.zeros(1440, bool)
    for a, b in spans:
        m[hm(a):hm(b)] = True
    return m


TR_MASK = mask([(s, f"{(hm(s) + 10) // 60:02d}:{(hm(s) + 10) % 60:02d}") for _, s in TRANS])
CORE_MASK = mask(CORE)


def offset_score(p, d):
    m = np.zeros(1440, bool)
    for _, s in TRANS:
        m[hm(s) + d:hm(s) + d + 10] = True
    return p[m].mean() - p[hm("08:00"):hm("19:30")].mean()


def main():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    tt = pd.DatetimeIndex(t)
    sd = X.rolling(5, center=True, min_periods=4).std()
    day = np.asarray(tt.strftime("%Y-%m-%d")); minute = np.asarray(tt.hour * 60 + tt.minute)
    act = sd.median(axis=1).values
    prof = pd.DataFrame({"a": act, "d": day, "m": minute}).groupby(["d", "m"]).a.mean().unstack(0).reindex(range(1440))[DAYS]
    wk = prof[WEEKDAY].mean(axis=1).values
    we = prof[WEEKEND].mean(axis=1).values

    # ---------- per day ----------
    drows = []
    for d in DAYS:
        p = prof[d].values
        r = {"day": d, "type": "weekend" if d in WEEKEND else ("holiday 11/23" if d in HOLIDAY else "weekday"),
             "transition": p[TR_MASK].mean(), "class_core": p[CORE_MASK].mean(),
             "ratio_transition_to_core": p[TR_MASK].mean() / p[CORE_MASK].mean(),
             "lunch_middle": p[hm("12:40"):hm("13:10")].mean(), "night_0_6": p[:hm("06:00")].mean()}
        for (k, a, b), (c0, c1) in zip(PERIODS, CORE):
            r[f"core_period_{k}"] = p[hm(c0):hm(c1)].mean()
        for name, s in TRANS:
            r[f"tr_{name}"] = p[hm(s):hm(s) + 10].mean() / p[CORE_MASK].mean()
        sc = np.array([offset_score(p, o) for o in OFFSETS])
        r.update({"best_offset_min": int(list(OFFSETS)[sc.argmax()]), "score_at_0": sc[60],
                  "max_score_offset_ge_15min": np.max(np.r_[sc[:46], sc[76:]])})
        drows.append(r)
    Dd = pd.DataFrame(drows)
    Dd.round(4).to_csv(os.path.join(HERE, "t8_days.csv"), index=False)

    # ---------- transitions in the weekday mean profile: when is the maximum (from 15 min before to 20 min after) ----------
    trows = []
    core_wk = wk[CORE_MASK].mean()
    for name, s in TRANS:
        i = hm(s); seg = wk[i - 15:i + 21]; j = i - 15 + int(np.nanargmax(seg))
        trows.append({"transition": name, "window": f"{s}-{(i + 10) // 60:02d}:{(i + 10) % 60:02d}",
                      "weekday_mean": wk[i:i + 10].mean(), "ratio_to_class_core": wk[i:i + 10].mean() / core_wk,
                      "peak_time": f"{j // 60:02d}:{j % 60:02d}", "peak_value": wk[j],
                      "weekend_ratio": we[i:i + 10].mean() / we[CORE_MASK].mean(),
                      "days_above_core_x1.1": int(sum(prof[d].values[i:i + 10].mean() > 1.1 * prof[d].values[CORE_MASK].mean() for d in WEEKDAY))})
    Tt = pd.DataFrame(trows)
    Tt.round(4).to_csv(os.path.join(HERE, "t8_transitions.csv"), index=False)

    # ---------- offset scan ----------
    orows = []
    for name, p in [("weekday mean", wk), ("weekend mean", we)] + [(d, prof[d].values) for d in DAYS]:
        for o in OFFSETS:
            orows.append({"series": name, "offset_min": o, "score_dB": offset_score(p, o)})
    O = pd.DataFrame(orows)
    O.round(5).to_csv(os.path.join(HERE, "t8_offset.csv"), index=False)

    # ---------- per node ----------
    wkd, wke = np.isin(day, WEEKDAY), np.isin(day, WEEKEND)
    T = wkd & TR_MASK[minute]; C = wkd & CORE_MASK[minute]; CE = wke & CORE_MASK[minute]
    S = sd.values
    lk = pd.DataFrame({"link": X.columns, "tr": np.nanmean(S[T], axis=0), "core": np.nanmean(S[C], axis=0),
                       "core_weekend": np.nanmean(S[CE], axis=0)})
    lk["movement_ratio"] = lk.tr / lk.core; lk["occupancy_ratio"] = lk.core / lk.core_weekend
    nrows = []
    for n in sorted({x for L in X.columns for x in node_pair(L)}):
        sub = lk[[n in node_pair(L) for L in lk.link]]
        nrows.append({"node": n, "stack": stack_of(n), "links": len(sub), "movement_ratio": sub.movement_ratio.median(),
                      "occupancy_ratio": sub.occupancy_ratio.median()})
    N = pd.DataFrame(nrows).sort_values("movement_ratio", ascending=False)
    N.round(3).to_csv(os.path.join(HERE, "t8_nodes.csv"), index=False)

    pd.set_option("display.width", 250)
    print(Dd.round(3).to_string(index=False)); print(); print(Tt.round(3).to_string(index=False)); print()
    print(N.round(2).to_string(index=False))
    print("\nlinks: movement ratio median", round(lk.movement_ratio.median(), 3), "occupancy ratio median", round(lk.occupancy_ratio.median(), 3))
    plot_profile(prof, wk, we)
    plot_offset(O)


def shade(ax, ymax):
    for k, a, b in PERIODS:
        ax.axvspan(hm(a) / 60, hm(b) / 60, color="#eef3f9", lw=0, zorder=0)
        ax.text((hm(a) + hm(b)) / 120, ymax, f"P{k}", ha="center", va="top", fontsize=8, color=INK2)
    ax.text((hm("12:30") + hm("13:20")) / 120, ymax, "lunch", ha="center", va="top", fontsize=8, color=INK2)


def plot_profile(prof, wk, we):
    """Lines are smoothed with a centred 5-min moving average for display only (the tables use the unsmoothed profile)."""
    x = np.arange(1440) / 60
    sm = lambda a: pd.Series(a).rolling(5, center=True, min_periods=3).mean().values
    sl = slice(hm("08:00"), hm("19:30"))
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ymax = 1.0
    shade(ax, ymax)
    for d in WEEKDAY:
        ax.plot(x[sl], sm(prof[d].values)[sl], color=C2, lw=0.6, alpha=0.4)
    ax.plot(x[sl], sm(we)[sl], color=C1, lw=1.4, label="Weekend mean (11/21-22)")
    ax.plot(x[sl], sm(prof[HOLIDAY[0]].values)[sl], color=C3, lw=1.1, label="11/23 (holiday)")
    ax.plot(x[sl], sm(wk)[sl], color=C2, lw=2.0, label="Weekday mean (11/24-27); thin: each weekday")
    ax.set_xlim(8, 19.5); ax.set_ylim(0.38, ymax)
    ax.set_xticks(range(8, 20)); ax.set_xticklabels([f"{h}:00" for h in range(8, 20)])
    ax.set_ylabel("Activity [dB]\n(median SD over 3 min)")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(0.0, 0.93))
    fig.text(0.5, -0.03, "Shaded: class periods (P1 9:00-10:40, P2 10:50-12:30, P3 13:20-15:00, P4 15:10-16:50, P5 17:00-18:40). "
             "Lines: 5-min moving average.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_timetable_profile")


def plot_offset(O):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for d in WEEKDAY:
        s = O[O.series == d]
        ax.plot(s.offset_min, s.score_dB, color=C2, lw=0.6, alpha=0.4)
    for name, c, lw, lab in [("weekday mean", C2, 2.0, "Weekday mean (thin: each weekday)"), (HOLIDAY[0], C3, 1.2, "11/23"),
                             ("weekend mean", C1, 1.4, "Weekend mean")]:
        s = O[O.series == name]
        ax.plot(s.offset_min, s.score_dB, color=c, lw=lw, label=lab)
    ax.axvline(0, color=AXIS, lw=0.8, ls=":"); ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xlabel("Shift of the timetable [min]")
    ax.set_ylabel("Activity in the 7 transition windows\nminus mean 8:00-19:30 [dB]")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xticks(range(-60, 61, 20))
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_timetable_offset")


if __name__ == "__main__":
    main()

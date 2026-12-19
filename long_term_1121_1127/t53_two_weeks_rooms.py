"""
t53: the 13-room figure of t46 (per period 1-6限 and day: share of "reaction" among the windows of the links that pass
over the room, booked periods boxed), made for BOTH weeks with ONE threshold made from BOTH weekends. RSSI sheet only.

Data   week 1 2026-11-21 .. 11-27 (common.load_rssi) and week 2 11-28 .. 12-04 (t51_week2_overview.load_week2), put
       end to end (the step across the two files is 36 s, checked below), 33,600 samples.
Links  usable per week with the rule of t23 (window SD valid in at least half of the weekend-daytime windows and of the
       weekday 9-18 h windows of THAT week). Each week's figure uses the links usable in that week.
Steps  as t37: window of 17 samples moved by one sample, stamped at its first sample, at least 5 valid, SD in dB
       floored at 0.3 dB. T per link = 99th percentile of the SDs of the reference windows: windows lying wholly inside
       9:00-18:40 of the four weekend days 11/21, 11/22, 11/28, 11/29. A weekend day is judged with T made from the other
       three weekend days (as t37 left the judged day out). none <= T < unsure <= 1.1 T < reaction.
Rooms  as t46 (the links whose ellipse of t30 covers a cell of the room); 5271 is in the numbers but not in the figure.
Boxes  booked >= half the period. Solid box: mostly a class (授業: 水色・橙・黄, or a confirmed booking for a class).
       Dashed box: mostly another booking (ゼミ・研究・実験, 部活・サークル, 会議, 試験, その他).

Output fig_sched_rooms_all_w1, fig_sched_rooms_all_w2 (.png/.pdf), t53_two_weeks_rooms.csv, t53_two_weeks_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlfeat                          # noqa: E402
mlfeat.ALIGN = "start"
import common                          # noqa: E402
import t29_map as M                    # noqa: E402
import t30_heat as H                   # noqa: E402
import t34_judge_db as J4              # noqa: E402
import t46_rooms_all as R46            # noqa: E402
from t51_week2_overview import load_week2   # noqa: E402

OUT = os.path.join(HERE, "t53_two_weeks_numbers.txt")
LINES = []
L, MIN_VALID, FLOOR_DB, Q, MARGIN = J4.L, J4.MIN_VALID, J4.FLOOR_DB, J4.Q, J4.MARGIN
WEEKS = {
    "w1": dict(days=["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"],
               names=["土", "日", "月・祝", "火", "水", "木", "金"], sched="t45_room_schedule.csv"),
    "w2": dict(days=["2026-11-28", "2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
               names=["土", "日", "月", "火", "水", "木", "金"], sched="t52_room_schedule_w2.csv")}
WE = WEEKS["w1"]["days"][:2] + WEEKS["w2"]["days"][:2]
PERIODS = {1: ("09:00", "10:40"), 2: ("10:50", "12:30"), 3: ("13:20", "15:00"), 4: ("15:10", "16:50"),
           5: ("17:00", "18:40"), 6: ("18:50", "20:30")}
WIN = (L - 1) * 36
REACT = R46.REACT


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:5]) * 60


def load_two_weeks():
    t1, X1 = common.load_rssi()
    t2, X2 = load_week2()
    gap = (t2.iloc[0] - t1.iloc[-1]).total_seconds()
    assert gap == 36, gap
    cols = sorted(set(X1.columns) | set(X2.columns), key=lambda s: tuple(map(int, s.split("-"))))
    X = pd.concat([X1.reindex(columns=cols), X2.reindex(columns=cols)], ignore_index=True)
    t = pd.DatetimeIndex(pd.concat([pd.Series(t1.values), pd.Series(t2.values)], ignore_index=True))
    note(f"[data] {len(t)} samples, {t[0]} .. {t[-1]}, step 36 s everywhere: {bool((np.diff(t.values).astype('timedelta64[s]').astype(int) == 36).all())}; "
         f"links in either file {len(cols)}")
    return t, X


def usable(S, d, hour, days):
    """t23 rule inside one week: valid SD in >= half of the weekend 9-18 h windows and of the weekday 9-18 h windows"""
    day_h = (hour >= 9) & (hour < 18)
    ref = np.isin(d, days[:2]) & day_h
    wkd = np.isin(d, days[2:]) & day_h
    ok = (S[ref].notna().mean() >= 0.5) & (S[wkd].notna().mean() >= 0.5)
    return [c for c in S.columns if ok[c]]


def judge(t, X):
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second, dtype=np.int32)
    S = mlfeat.roll(X, L, MIN_VALID).std().clip(lower=FLOOR_DB)
    use = {w: usable(S, d, t.hour, WEEKS[w]["days"]) for w in WEEKS}
    links = [c for c in X.columns if c in set(use["w1"]) | set(use["w2"])]
    note(f"[links] usable week 1 {len(use['w1'])}, week 2 {len(use['w2'])}, both {len(set(use['w1']) & set(use['w2']))}, "
         f"either {len(links)}")
    old = set(J4.usable_links())
    note(f"[check] week-1 usable links equal to t24/t37 (165): {set(use['w1']) == old} ({len(old)})")
    V = S[links].values
    lo, hi = mlfeat.covered(sec, L)
    ref = {day: (d == day) & (lo >= hm("09:00")) & (hi < hm("18:40")) for day in WE}
    p = lambda m: np.nanpercentile(V[m], Q, axis=0)
    T = p(np.any([ref[k] for k in WE], axis=0))
    lab = J4.label(V, T[None, :])
    Tu = {}
    for day in WE:
        Tu[day] = p(np.any([ref[k] for k in WE if k != day], axis=0))
        m = d == day
        lab[m] = J4.label(V[m], Tu[day][None, :])
    lab[~np.isfinite(V)] = -1
    note("[T] reference windows per weekend day: " + ", ".join(f"{k[5:]} {ref[k].sum()}" for k in WE))
    # compare with t37 (T from the week-1 weekend only) on the links of t37
    J7 = H.judgement()
    idx = [links.index(k) for k in J7["links"]]
    r = T[idx] / J7["T"].astype(float)
    note(f"[T] T(both weekends) / T(t37, week-1 weekend only), {len(idx)} links: median {np.median(r):.3f}, "
         f"quartiles {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}; higher by > 10 %: {np.mean(r > 1.1):.0%}, "
         f"lower by > 10 %: {np.mean(r < 0.9):.0%}")
    P = np.vstack([p(ref[k]) for k in WE])
    top = np.nanargmax(np.where(np.isfinite(P), P, -1), axis=0)
    note("[T] 99th percentile of each weekend day alone / T(both), median over links: " +
         ", ".join(f"{k[5:]} {np.nanmedian(P[i] / T):.3f}" for i, k in enumerate(WE)) +
         "; links whose largest day is: " + ", ".join(f"{k[5:]} {(top == i).sum()}" for i, k in enumerate(WE)))
    for w in WEEKS:
        m = np.isin(d, WEEKS[w]["days"][:2]) & (lo >= hm("09:00")) & (hi < hm("18:40"))
        note(f"[T] 99th percentile of the weekend-daytime SDs of {w} alone / T(both), median over links: "
             f"{np.nanmedian(np.nanpercentile(V[m], Q, axis=0) / T):.3f}")
    return dict(d=d, sec=sec, links=np.asarray(links), lab=lab, T=T, use=use, v=V.astype(np.float32), Tu=Tu)


def schedule(name):
    S = pd.read_csv(os.path.join(HERE, name), dtype=str)
    S["a"], S["b"] = S.start.map(hm), S.end.map(hm)
    S["cls"] = S.use == "授業"
    return S


def booked(S, day, room, a, b):
    """share of [a, b] covered by class bookings and by other bookings of the room on that day"""
    m = S[(S.date == day) & (S.room == room)]
    ov = lambda X: sum(max(0, min(b, r.b) - max(a, r.a)) for r in X.itertuples()) / (b - a)
    return ov(m[m.cls]), ov(m[~m.cls])


def table(J, w):
    days = WEEKS[w]["days"]
    Sc = schedule(WEEKS[w]["sched"])
    cols_w = np.where(np.isin(J["links"], J["use"][w]))[0]
    Jw = dict(links=J["links"][cols_w])
    rows, info = [], {}
    for f, rooms in R46.ROOMS.items():
        for room, sid in rooms:
            c, ncell = R46.links_over(Jw, sid)
            cols = cols_w[c]
            info[room] = (cols, ncell)
            q = J["lab"][:, cols]
            re, ok = (q == 2).sum(1), (q >= 0).sum(1)
            for day in days:
                for p, (a, b) in PERIODS.items():
                    wm = (J["d"] == day) & (J["sec"] >= hm(a)) & (J["sec"] + WIN <= hm(b))
                    bc, bo = booked(Sc, day, room, hm(a), hm(b))
                    rows.append(dict(week=w, floor=f, room=room, day=day, period=p, links=len(cols),
                                     booked=round(bc + bo, 3), booked_class=round(bc, 3), booked_other=round(bo, 3),
                                     reaction_share=re[wm].sum() / ok[wm].sum() if ok[wm].sum() else np.nan))
    return pd.DataFrame(rows), info


def kind(r):
    if r.booked < 0.5:
        return "なし"
    return "授業" if r.booked_class >= r.booked_other else "授業以外"


def summary(R, w, info):
    days = WEEKS[w]["days"]
    note(f"[{w}] links over each room: " + ", ".join(f"{k} {len(v[0])}" for k, v in info.items()))
    R = R.assign(kind=R.apply(kind, axis=1), hit=R.reaction_share >= REACT)
    we = R[R.day.isin(days[:2]) & (R.period <= 5)]
    note(f"[{w}] weekend 1-5限: mean reaction share {we.reaction_share.mean():.3f}; room-periods >= {REACT:.0%}: "
         f"{we.hit.sum()} of {len(we)}; booked room-periods {int((we.kind != 'なし').sum())}")
    for day in days[:2]:
        g = we[we.day == day]
        note(f"[{w}]   {day}: mean {g.reaction_share.mean():.3f}, booked {int((g.kind != 'なし').sum())} of {len(g)}")
    cls = R[R.day.isin(days[2:]) & (R.period <= 5) & (R.room != "5271")]
    g = cls.groupby("kind").reaction_share.agg(["count", "mean", "median"])
    note(f"[{w}] weekdays 1-5限, 12 rooms: " + "; ".join(f"{k} {int(r['count'])} periods, mean {r['mean']:.3f}, "
                                                        f"median {r['median']:.3f}" for k, r in g.iterrows()))
    for room in R.room.unique():
        g = R[R.day.isin(days[2:]) & (R.period <= 5) & (R.room == room)]
        note(f"[{w}]   {room}: " + "; ".join(f"{k} {len(x)} mean {x.reaction_share.mean():.3f}"
                                             for k, x in g.groupby("kind")))
    return R


def figure(R, info, w, name=None, dashed=True):
    """dashed=False: every booked period (class or other) gets the same solid box, as fig_sched_rooms_all (t46)"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    M._font()
    days, names = WEEKS[w]["days"], dict(zip(WEEKS[w]["days"], WEEKS[w]["names"]))
    cm = H.heat_cmap(vmax=0.6)
    shown = {f: [(room, sid) for room, sid in rooms if room not in R46.NO_TRUTH] for f, rooms in R46.ROOMS.items()}
    pos = {}
    for f, rooms in shown.items():
        for i, (room, sid) in enumerate(rooms):
            pos[room] = ({2: 0, 3: 2, 4: 3}[f] + (i // 4 if f == 2 else 0), i % 4)
    fig = plt.figure(figsize=(18.5, 18.6))
    gs = fig.add_gridspec(4, 4, left=0.105, right=0.995, top=0.975, bottom=0.03, wspace=0.12, hspace=0.32)
    for f, rooms in shown.items():
        for room, sid in rooms:
            r, c = pos[room]
            ax = fig.add_subplot(gs[r, c])
            g = R[R.room == room]
            Z = g.pivot(index="day", columns="period", values="reaction_share").loc[days]
            K = g.pivot(index="day", columns="period", values="kind").loc[days]
            ax.imshow(Z.values, cmap=cm, vmin=0, vmax=0.6, aspect="auto")
            if not np.isfinite(Z.values.astype(float)).any():       # no usable link over the room in this week
                ax.text(2.5, 3, "この週は上を通る\n使えるリンクがない", ha="center", va="center", fontsize=12, color="#555555",
                        bbox=dict(fc="white", ec="none", alpha=0.85))
            for i in range(len(days)):
                for j in range(6):
                    z = Z.values[i, j]
                    if np.isfinite(z):
                        ax.text(j, i, f"{z * 100:.0f}", ha="center", va="center", fontsize=9.5,
                                color="white" if z > 0.38 else "#222222")
                    k = K.values[i, j]
                    if k == "授業":
                        ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="#111111", lw=2.0))
                    elif k == "授業以外" and not dashed:
                        ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="#111111", lw=2.0))
                    elif k == "授業以外":
                        ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="#111111", lw=1.8,
                                               ls=(0, (2.2, 1.6))))
            ax.set_xticks(range(6))
            ax.set_xticklabels([f"{p}限" for p in PERIODS], fontsize=9)
            ax.set_yticks(range(len(days)))
            if c == 0:
                ax.set_yticklabels([f"{d[5:].replace('-', '/')}（{names[d]}）" for d in days], fontsize=9.5, color="#000000")
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            inside = {"5251": "　中にノード 9", "5351": "　中にノード 13", "5451": "　中にノード 16"}.get(room, "")
            ax.set_title(f"{f}F {room}　上を通るリンク {len(info[room][0])} 本{inside}", fontsize=11, loc="left")
    for f, row in ((2, 0), (3, 2), (4, 3)):
        fig.text(0.004, 0.975 - (row + 0.5) * (0.945 / 4), f"{f} 階", fontsize=17, va="center")
    common.save(fig, name or f"fig_sched_rooms_all_{w}")


def pairs(t, X, d):
    """node pairs per week, groups as t44/t48: used (a direction usable; both / one), weak (received, not usable), never"""
    import itertools
    S = mlfeat.roll(X, L, MIN_VALID).std().clip(lower=FLOOR_DB)
    C = pd.read_csv(os.path.join(HERE, "t44_pairs_comm.csv"))
    nodes = sorted(set(C.a) | set(C.b))
    G = {}
    for w in WEEKS:
        use = set(usable(S, d, t.hour, WEEKS[w]["days"]))
        got = set(X.columns[X[np.isin(d, WEEKS[w]["days"])].notna().any()])
        g = {}
        for a, b in itertools.combinations(nodes, 2):
            ab, ba = f"{a}-{b}", f"{b}-{a}"
            if ab in use or ba in use:
                g[(a, b)] = "both" if ab in use and ba in use else "one"
            else:
                g[(a, b)] = "weak" if ab in got or ba in got else "never"
        G[w] = g
        v = pd.Series(g).value_counts()
        note(f"[pairs] {w}: used {v.get('both', 0) + v.get('one', 0)} (both directions {v.get('both', 0)}, one {v.get('one', 0)}), "
             f"weak {v.get('weak', 0)}, never {v.get('never', 0)} of {len(g)}")
    grp = lambda x: "used" if x in ("both", "one") else x
    note(f"[pairs] week 1 groups equal to t44_pairs_comm.csv: {all(grp(G['w1'][(r.a, r.b)]) == r.group for r in C.itertuples())}")
    same = sum(grp(G["w1"][k]) == grp(G["w2"][k]) for k in G["w1"])
    note(f"[pairs] same group in both weeks: {same} of {len(G['w1'])}")
    for a_, b_ in [("used", "weak"), ("used", "never"), ("weak", "used"), ("never", "used"), ("never", "weak"), ("weak", "never")]:
        ks = [f"{k[0]}-{k[1]}" for k in G["w1"] if grp(G["w1"][k]) == a_ and grp(G["w2"][k]) == b_]
        note(f"[pairs]   {a_} -> {b_} ({len(ks)}): " + ", ".join(ks))
    ks = [f"{k[0]}-{k[1]}" for k in G["w1"] if G["w1"][k] == "one" and G["w2"][k] == "both"]
    note(f"[pairs]   one direction -> both directions ({len(ks)}): " + ", ".join(ks))


def main():
    t, X = load_two_weeks()
    J = judge(t, X)
    pairs(t, X, J["d"])
    out = []
    for w in WEEKS:
        R, info = table(J, w)
        R = summary(R, w, info)
        figure(R, info, w)
        out.append(R)
    pd.concat(out).to_csv(os.path.join(HERE, "t53_two_weeks_rooms.csv"), index=False, float_format="%.4f")
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()

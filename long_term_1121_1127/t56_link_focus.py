"""
t56: a few links looked at one by one, against the use of the rooms (three weeks 11/21-12/11, judgement of three_weeks.py).
RSSI sheet only. The two-week version is in old_versions/two_weeks_analysis/.

Links chosen (an arbitrary choice; the reasons are the interpretation of the author):
  8-9   2F  central corridor (8) <-> inside classroom 5251 (9)
  11-13 3F  central corridor (11) <-> inside classroom 5351 (13)
  15-16 4F  central corridor (15) <-> inside classroom 5451 (16)
        one end is inside a classroom that is in the reservation system, the other end is in the corridor in front of the
        WC/EV on the same floor; the three floors have the same layout; both directions were usable in all three weeks.
  3-4   2F  east end (3) <-> north-east corridor (4), next to the laboratories (not in the reservation system), as a
        contrast: a link with no booked room on its way.
A window of a pair "reacts" when at least one direction is judged reaction (SD > 1.1 T).
Episode = a run of consecutive reacting windows (window starts 36 s apart). A deviating sample at time c makes the windows
that start from c - 576 s to c react, so the centre of the span [first start, last start + 576 s] is taken as the time of
the episode.
Time of an episode on class days (centre c):
  class     inside a period 1-6, more than 10 min from its start and its end
  edge      inside a period, within 10 min of its start or end
  break     a 10-min break (10:40-10:50, 15:00-15:10, 16:50-17:00, 18:40-18:50)
  lunch     12:30-13:20
  outside   before 9:00 or after 20:30 (7:00-9:00 and 20:30-22:00 counted)
Room status at c for the room with the node inside: 授業 / 授業以外 / なし (the screens of t45 and t52).
Rates are episodes per hour of that kind of time, so that kinds with more time do not get more episodes for that reason.

Output fig_link_focus (.png/.pdf), t56_link_episodes.csv, t56_link_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t56_link_numbers.txt"))
PAIRS = [("8-9", "9-8", "5251", "2F 8↔9（中央の廊下↔教室 5251）"),
         ("11-13", "13-11", "5351", "3F 11↔13（中央の廊下↔教室 5351）"),
         ("15-16", "16-15", "5451", "4F 15↔16（中央の廊下↔教室 5451）"),
         ("3-4", "4-3", None, "2F 3↔4（東端↔北東の廊下、研究室側）")]
BREAKS = [("10:40", "10:50"), ("15:00", "15:10"), ("16:50", "17:00"), ("18:40", "18:50")]
KIND_JA = {"class": "授業時間（始め・終わりの 10 分を除く）", "edge": "授業の始め・終わりの 10 分", "break": "休み時間（10 分）",
           "lunch": "昼休み", "outside": "時間外（7〜9 時、20:30〜22 時）"}


def pct(x):
    return f"{100 * x:.2f} %"


def time_kind(c):
    for a, b in BREAKS:
        if W.hm(a) <= c < W.hm(b):
            return "break"
    if W.hm("12:30") <= c < W.hm("13:20"):
        return "lunch"
    for a, b in W.PERIODS.values():
        a, b = W.hm(a), W.hm(b)
        if a <= c < b:
            return "class" if a + 600 <= c < b - 600 else "edge"
    return "outside"


def kind_seconds():
    """seconds of each kind of time in a day, 7:00-22:00"""
    s = np.arange(W.hm("07:00"), W.hm("22:00"))
    k = pd.Series([time_kind(x) for x in s[::60]]).value_counts() * 60
    return k


_ST = {}


def status(S, day, room, c):
    """授業 / 授業以外 / なし for the room at second c of the day (class wins when both)"""
    if room is None:
        return "なし"
    if (day, room) not in _ST:
        a = np.zeros(1440, np.int8)
        for x in S[(S.date == day) & (S.room == room)].itertuples():
            m0, m1 = x.a // 60, min(1440, -(-x.b // 60))
            if x.cls:
                a[m0:m1] = 1
            else:
                a[m0:m1] = np.where(a[m0:m1] == 1, 1, 2)
        _ST[(day, room)] = a
    return ("なし", "授業", "授業以外")[_ST[(day, room)][min(int(c) // 60, 1439)]]


def episodes(J, i_ab, i_ba):
    lab = J["lab"]
    react = (lab[:, i_ab] == 2) | (lab[:, i_ba] == 2)
    d, s = J["d"], J["sec"]
    out = []
    x = np.r_[0, react.astype(int), 0]
    st, en = np.where(np.diff(x) == 1)[0], np.where(np.diff(x) == -1)[0] - 1
    for a, b in zip(st, en):
        if d[a] != d[b]:
            continue
        c = (int(s[a]) + int(s[b]) + W.WIN) // 2
        out.append(dict(day=d[a], start=int(s[a]), end=int(s[b]) + W.WIN, centre=c, windows=b - a + 1))
    return pd.DataFrame(out), react


def main():
    J = W.judgement()
    S = W.schedule()
    links = list(J["links"])
    R = W.rooms_over(links)
    ks = kind_seconds()
    N("[time] seconds per class day of each kind (7:00-22:00): " + ", ".join(f"{k} {int(v)}" for k, v in ks.items()))
    allE, reacts = [], {}
    for ab, ba, room, name in PAIRS:
        i, j = links.index(ab), links.index(ba)
        over = sorted({r for r, c in R.items() if i in c or j in c})
        E, react = episodes(J, i, j)
        reacts[ab] = react
        E["pair"] = ab
        E = E[E.day.isin(W.CLASS_DAYS) & (E.centre >= W.hm("07:00")) & (E.centre < W.hm("22:00"))].copy()
        E["kind"] = [time_kind(c) for c in E.centre]
        E["room_status"] = [status(S, d, room, c) for d, c in zip(E.day, E.centre)]
        E["over_booked"] = [",".join(r for r in over if status(S, d, r, c) != "なし") for d, c in zip(E.day, E.centre)]
        allE.append(E)
        N(f"[pair] {name}: rooms its ellipse covers {over}; episodes on class days 7:00-22:00: {len(E)}; "
          f"single-window episodes {pct((E.windows == 1).mean())}; median length {E.windows.median():.0f} windows")
        days = len(W.CLASS_DAYS)
        dd, ss = J["d"], J["sec"]
        cen = ss + W.WIN // 2
        on = np.isin(dd, W.CLASS_DAYS) & (cen >= W.hm("07:00")) & (cen < W.hm("22:00"))
        okw = ((J["lab"][:, i] >= 0) | (J["lab"][:, j] >= 0)) & on
        wk = np.array([time_kind(c) for c in cen])
        wst = np.array([status(S, x, room, c) for x, c in zip(dd, cen)]) if room else np.full(len(dd), "なし")
        for k in ("class", "edge", "break", "lunch", "outside"):
            m = okw & (wk == k)
            N(f"[share] {ab}: windows centred in {KIND_JA[k]}: reaction {pct(react[m].mean())} of {m.sum()}")
        if room:
            for st in ("授業", "授業以外", "なし"):
                m = okw & np.isin(wk, ["class", "edge"]) & (wst == st)
                N(f"[share] {ab}: windows centred inside periods, {room} {st}: reaction {pct(react[m].mean()) if m.sum() else '-'} of {m.sum()}")
            m = okw & (wk == "class")
            for st in ("授業", "なし"):
                q = m & (wst == st)
                N(f"[share] {ab}: windows centred in class time (no edges), {room} {st}: reaction {pct(react[q].mean()) if q.sum() else '-'} of {q.sum()}")
        for k in ("class", "edge", "break", "lunch", "outside"):
            e = E[E.kind == k]
            N(f"[pair]   {KIND_JA[k]}: {len(e)} episodes, {len(e) / (ks[k] * days / 3600):.2f} per hour")
        if room:
            # inside the periods: by the status of the room with the node
            for st in ("授業", "授業以外", "なし"):
                e = E[E.kind.isin(["class", "edge"]) & (E.room_status == st)]
                sec = 0
                for d in W.CLASS_DAYS:
                    for a, b in W.PERIODS.values():
                        for c in range(W.hm(a), W.hm(b), 60):
                            if status(S, d, room, c) == st:
                                sec += 60
                N(f"[pair]   inside periods, {room} {st}: {len(e)} episodes in {sec / 3600:.1f} h, "
                  f"{len(e) / max(sec / 3600, 1e-9):.2f} per hour")
            # breaks: was the room used in the period before or after the break?
            for used in (True, False):
                n = h = 0
                for d in W.CLASS_DAYS:
                    for a, b in BREAKS:
                        u = status(S, d, room, W.hm(a) - 60) == "授業" or status(S, d, room, W.hm(b)) == "授業"
                        if u == used:
                            h += (W.hm(b) - W.hm(a)) / 3600
                            n += int(((E.day == d) & (E.centre >= W.hm(a)) & (E.centre < W.hm(b))).sum())
                N(f"[pair]   breaks with a class in {room} {'just before or after' if used else 'neither before nor after'}: "
                  f"{n} episodes in {h:.1f} h, {n / max(h, 1e-9):.2f} per hour")
    E = pd.concat(allE, ignore_index=True)
    E.to_csv(os.path.join(W.HERE, "t56_link_episodes.csv"), index=False)
    figure(J, S, reacts)
    N.save()


def figure(J, S, reacts):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import t29_map as M
    M._font()
    fig, axes = plt.subplots(2, 2, figsize=(17, 15.5), sharex=True)
    d, s = J["d"], J["sec"]
    for ax, (ab, ba, room, name) in zip(axes.flat, PAIRS):
        react = reacts[ab]
        for r, day in enumerate(W.CLASS_DAYS):
            y = r + (r // 5) * 0.6
            if room:
                b = S[(S.date == day) & (S.room == room)]
                for x in b.itertuples():
                    ax.add_patch(Rectangle((x.a / 3600, y - 0.42), (x.b - x.a) / 3600, 0.84,
                                           facecolor="#f6d3b3" if x.cls else "#e3e3e3", edgecolor="none",
                                           hatch=None if x.cls else "////", zorder=0))
            m = (d == day) & react
            c = (s[m] + W.WIN / 2) / 3600
            ax.vlines(c, y - 0.3, y + 0.3, color="#b91c1c", lw=0.35, zorder=2)
        for a, b in W.PERIODS.values():
            for v in (W.hm(a), W.hm(b)):
                ax.axvline(v / 3600, color="#bbbbbb", lw=0.5, zorder=1)
        ax.set_yticks([r + (r // 5) * 0.6 for r in range(len(W.CLASS_DAYS))])
        ax.set_yticklabels([W.label_day(x) for x in W.CLASS_DAYS], fontsize=9)
        ax.set_ylim(len(W.CLASS_DAYS) + 0.7, -0.6)
        ax.set_xlim(7, 22)
        ax.set_xticks(range(7, 23))
        ax.set_title(name, fontsize=12, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("時刻（時）")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#b91c1c", lw=2.5, label="反応ありの窓（窓の真ん中の時刻）"),
                        Patch(facecolor="#f6d3b3", label="ノードのある部屋に授業"),
                        Patch(facecolor="#e3e3e3", hatch="////", label="ノードのある部屋に授業以外の予約")],
               loc="lower center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig_link_focus")


if __name__ == "__main__":
    main()

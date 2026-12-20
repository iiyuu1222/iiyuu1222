"""
t103: a link usually passes over several rooms (the t30 ellipse covers cells of 2-4 of the 12 rooms for most links),
so its reaction in the class periods of one room (t102) can come from a class in another room at the same time: the
timetables of the rooms are alike (class indicator correlation 5351-5451 0.87, 5251-5451 0.71, 5251-5351 0.69).
Here the share of each room is separated by a regression over the class periods of all rooms over the link:

  for one link, over the periods 1-6 of the 15 class days in the weeks where the link is counted (usable),
    reaction share = b0 + sum over the rooms r over the link of  b_r x [room r has a class]  + c x [any of those rooms
                     has another booking] + error
  b_r = how much the share rises when room r has a class, the classes of the other rooms being the same ("own effect").

A link is picked for room X when b_X > 2 % (the blue level of the colour scale). Standard errors from the usual OLS
formula (periods taken as independent, which they are not quite, so they are on the small side).

One page per room: left, the building seen from the side with only the picked links (colour and width = b_X); right,
a table of every link counted over the room: one column per room over the link with b_r (the room's own effect on
that link), the column of the room itself framed, and the plain class-time mean of t102 for comparison.

Output fig_room_links_own_<room> (.png/.pdf), fig_room_links_own_all.pdf, t103_room_links_own.csv,
t103_room_links_own_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t29_map as M
import t30_heat as H
import t44_video_lines3d as L4            # noqa: F401
import t47_room_links_check as T47
import t100_room_links_weeks as T100
import t102_room_links_class as T102
from common import save

N = W.Notes(os.path.join(W.HERE, "t103_room_links_own_numbers.txt"))
PICK = H.QUIET
ROOMS12 = ["5241", "5242", "5251", "5261", "5262", "5274", "5341", "5342", "5351", "5374", "5441", "5451"]


def effects(R, B, O):
    over = O[O.week == "w1"].groupby("link").room.apply(set).to_dict()
    kind = B.set_index(["room", "week", "day", "period"]).kind.to_dict()
    V = R[R.day.isin(W.CLASS_DAYS)].drop_duplicates(["week", "link", "day", "period"])     # a link's values do not depend on the room
    rows = []
    for link, g in V.groupby("link"):
        rooms = sorted(over.get(link, set()))
        if not rooms:
            continue
        g = g.dropna(subset=["reaction_share"])
        y = g.reaction_share.values
        Xc = np.array([[kind[(r, w, d, p)] == "授業" for r in rooms] for w, d, p in zip(g.week, g.day, g.period)], float)
        oth = np.array([any(kind[(r, w, d, p)] == "授業以外" for r in rooms) for w, d, p in zip(g.week, g.day, g.period)], float)
        keep = Xc.std(0) > 0                       # a room with a class in all or none of the periods cannot be separated
        cols = [np.ones(len(y))] + [Xc[:, j] for j in np.where(keep)[0]] + ([oth] if oth.std() > 0 else [])
        A = np.c_[tuple(cols)]
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ beta
        dof = max(len(y) - A.shape[1], 1)
        cov = np.linalg.pinv(A.T @ A) * (res @ res) / dof
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        k = 1
        for j, r in enumerate(rooms):
            if keep[j]:
                b, s = beta[k], se[k]
                k += 1
            else:
                b, s = np.nan, np.nan
            rows.append(dict(link=link, room=r, rooms_over=len(rooms), periods=len(y), weeks=g.week.nunique(),
                             own_effect=b, se=s, base=beta[0],
                             alone=int(((Xc[:, j] == 1) & (Xc.sum(1) == 1)).sum())))
    E = pd.DataFrame(rows)
    E["picked"] = E.own_effect > PICK
    return E


def side(ax, f, room, sid, picked, title):
    T102.side(ax, f, room, sid, picked, title)


def page(E, Mn, f, room, sid, counted):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    e = E[(E.room == room) & E.link.isin(counted)].sort_values("own_effect", ascending=False)
    cm_mean = Mn[Mn.room == room].groupby("link").class_mean.mean()
    links = list(e.link)
    picked = dict(zip(e[e.picked].link, e[e.picked].own_effect))
    nr = max(len(links), 1)
    FH = max(8.6, 0.24 * nr + 2.6)
    fig = plt.figure(figsize=(22, FH))
    ax = fig.add_axes([0.0, 1 - 7.6 / FH, 0.33, 7.0 / FH])
    side(ax, f, room, sid, picked, f"この部屋の授業によるぶん（b）が 2 % より大きいリンク {len(picked)} 本（数えた {len(links)} 本のうち）")
    # table
    tx = fig.add_axes([0.42, (FH - 1.0 - 0.24 * nr) / FH, 0.5, 0.24 * nr / FH])
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.4, vmax=0.4)
    Eall = E.set_index(["link", "room"])
    tx.set_xlim(-0.5, len(ROOMS12) + 1.5); tx.set_ylim(nr - 0.5, -0.5)
    for i, l in enumerate(links):
        for j, r in enumerate(ROOMS12):
            if (l, r) in Eall.index:
                b = Eall.loc[(l, r)].own_effect
                fc = cmap(norm(np.clip(b, -0.4, 0.4))) if np.isfinite(b) else (0.9, 0.9, 0.9, 1)
                tx.add_patch(Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fc=fc, ec="none"))
                tx.text(j, i, "−" if not np.isfinite(b) else f"{100 * b:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if np.isfinite(b) and abs(b) > 0.25 else "#222222")
        cmv = cm_mean.get(l, np.nan)
        tx.text(len(ROOMS12) + 0.6, i, "−" if not np.isfinite(cmv) else f"{100 * cmv:.0f}", ha="center", va="center", fontsize=8, color="#333333")
    jx = ROOMS12.index(room)
    tx.add_patch(Rectangle((jx - 0.5, -0.5), 1.0, nr, fill=False, ec="#111111", lw=2.0))
    tx.set_xticks(list(range(len(ROOMS12))) + [len(ROOMS12) + 0.6])
    tx.set_xticklabels(ROOMS12 + ["授業中の\n平均（t102）"], fontsize=8.5)
    tx.xaxis.tick_top()
    tx.set_yticks(range(len(links)))
    fl = lambda n: M.NODES[n]["floor"]
    tx.set_yticklabels([f"{'● ' if l in picked else ''}{l.replace('-', '→')}（{fl(int(l.split('-')[0]))}F→{fl(int(l.split('-')[1]))}F）"
                        for l in links], fontsize=8)
    tx.tick_params(length=0)
    for s in tx.spines.values():
        s.set_visible(False)
    fig.text(0.42, 1 - 0.35 / FH, "表：その部屋で授業があると、そのリンクの「反応あり」の割合が何ポイント上がるか（b、%）。"
                                 "ほかの部屋の授業は同じとしたときの値。空欄＝そのリンクはその部屋の上を通らない。太枠＝この部屋。● ＝選んだリンク。",
             fontsize=9, va="top")
    cax = fig.add_axes([0.04, 1.0 / FH, 0.25, 0.14 / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([-0.4, -0.2, 0, 0.2, 0.4]); cb.set_ticklabels(["−40", "−20", "0", "20", "40"])
    cax.set_title("表の色：b（ポイント）", fontsize=8.5)
    fig.text(0.04, 0.35 / FH, "図の線：この部屋の b（2 % より大きいものだけ、色と太さ＝b）。b は 3 週の授業日の 1〜6 限から、"
                              "そのリンクの上を通る部屋の授業を同時に入れた回帰で求めた。", fontsize=8.5, color="#333333")
    inside = {"5251": "　中にノード 9", "5351": "　中にノード 13", "5451": "　中にノード 16"}.get(room, "")
    fig.text(0.005, 0.995, f"{f}F {room}{inside}：ほかの部屋の授業を分けて、この部屋の授業によるぶんだけで選んだリンク", fontsize=14, va="top")
    return fig


def main():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    M._font()
    R, B, rooms, O = T100.build()
    Mn = T102.means(R, B)
    E = effects(R, B, O)
    E.to_csv(os.path.join(W.HERE, "t103_room_links_own.csv"), index=False, float_format="%.4f")
    t102 = Mn.groupby(["room", "link"]).picked.any()
    for f, room, sid in rooms:
        e = E[(E.room == room)]
        counted = set(R[R.room == room].link)
        e = e[e.link.isin(counted)]
        p = e[e.picked]
        n102 = int(t102[room].sum()) if room in t102.index.get_level_values(0) else 0
        N(f"[{f}F {room}] counted links {len(e)}; picked by own effect > 2 %: {len(p)} (t102, plain class-time mean > 2 % in some week: {n102}); "
          f"rooms over a link: median {e.rooms_over.median():.0f}; periods with a class in this room alone (median over links) {e.alone.median():.0f}")
        top = p.sort_values("own_effect", ascending=False).head(8)
        N("    highest own effect: " + ", ".join(f"{r.link} {100 * r.own_effect:.2f} % (se {100 * r.se:.2f})" for r in top.itertuples()))
        for l in ("16-9", "9-13", "8-13"):
            z = E[E.link == l]
            if room == "5251" and len(z):
                N(f"    {l}: " + ", ".join(f"{r.room} {100 * r.own_effect:.2f} %" for r in z.itertuples()))
    with PdfPages(os.path.join(W.HERE, "fig_room_links_own_all.pdf")) as pdf:
        for f, room, sid in rooms:
            fig = page(E, Mn, f, room, sid, set(R[R.room == room].link))
            pdf.savefig(fig)
            save(fig, f"fig_room_links_own_{room}")
            plt.close(fig)
    N.save()


if __name__ == "__main__":
    main()

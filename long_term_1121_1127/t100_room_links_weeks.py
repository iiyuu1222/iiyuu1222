"""
t100: for each of the 12 rooms of fig_sched_rooms_week1-3 (t99), WHICH links are counted as "passing over the room" and
WHEN, and which links would pass over the room but are left out because the radio does not get through.

A directed link a->b passes over a room when its t30 ellipse (ellipsoid) covers a cell of the room (t46). This is
geometry only and holds for every ordered pair of the 18 nodes (306). In a week such a link is
  counted   usable that week (the t23 rule: SD computable in >= half of the weekend and the weekday 9-18 h windows)
  weak      received in that week (at least one sample), but too little to be usable -> left out
  never     not received once in that week (or no column in the sheet) -> left out
Inside a week a counted link counts in a period only for the windows where it has data (>= 5 of 17 samples).

One page per room:
  top     three pictures (week 1, 2, 3; plan seen from above here, the building seen from the side in t101): node
          pairs counted that week (red = both directions, orange = one direction), left out that week because
          received too little (blue dashed) or not received at all (grey dotted)
  bottom  a table: rows = directed links over the room that were received in at least one week, columns = the days
          and periods 1-6 of the three weeks; colour = the share of "reaction" among that link's windows in the period
          (same colours as fig_sched_rooms); light grey = left out that week, received too little; dark grey = left
          out that week, not received; white = counted but no window with data; right: the share of samples received
          in each week; strip above = the booking of the room (black = class, dashed = other booking).
          The pairs over the room never received in any of the three weeks are listed under the table.
Judgement of three_weeks.py (one T per link from the six weekend days), as t63/t99.
Note: the column 18-7 holds the same values as 8-7 wherever both have one (t97), so the "18-7" counted in weeks 1-2 is
probably 8-7 under another name.

Output fig_room_links_weeks_<room> (.png/.pdf), fig_room_links_weeks_all.pdf (all rooms, one page each),
t100_room_links_weeks.csv (counted links: room, week, link, per period: windows with data, reaction share),
t100_room_links_status.csv (every directed link over each room: week, status, share of samples received),
t100_room_links_weeks_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t29_map as M
import t30_heat as H
import t46_rooms_all as R46
import t47_room_links_check as T47
import t53_two_weeks_rooms as T53
from common import save

N = W.Notes(os.path.join(W.HERE, "t100_room_links_weeks_numbers.txt"))
WEEK_JA = {"w1": "第1週", "w2": "第2週", "w3": "第3週"}
NAMES = ["土", "日", "月", "火", "水", "木", "金"]
C_WEAK = (0.77, 0.79, 0.82, 1.0)          # table: left out, received too little
C_NEVER = (0.29, 0.33, 0.39, 1.0)         # table: left out, not received
STY = {"both": dict(color="#b91c1c", lw=2.1, ls="-", z=14), "one": dict(color="#ea8c2e", lw=1.7, ls="-", z=13),
       "weak": dict(color="#2563eb", lw=1.3, ls=(0, (4, 2.5)), z=11), "never": dict(color="#9ca3af", lw=1.0, ls=(0, (1.2, 2.0)), z=10)}


def build():
    J = W.judgement()
    t, X = W.data()
    d = np.asarray(t.strftime("%Y-%m-%d"))
    T53.WEEKS = {w: dict(days=days, names=NAMES if w != "w1" else ["土", "日", "月・祝", "火", "水", "木", "金"],
                         sched=W.SCHED[w]) for w, days in W.WEEKS.items()}
    links = J["links"]
    nodes = sorted(M.NODES)
    alld = np.array([f"{a}-{b}" for a in nodes for b in nodes if a != b])
    recv = {w: X[np.isin(d, days)].notna().mean() for w, days in W.WEEKS.items()}
    rows, book, stat = [], [], []
    rooms = [(f, room, sid) for f, rs in R46.ROOMS.items() for room, sid in rs if room not in R46.NO_TRUTH]
    over = {room: set(alld[R46.links_over(dict(links=alld), sid)[0]]) for f, room, sid in rooms}
    WM = {(day, p): np.where((J["d"] == day) & (J["sec"] >= W.hm(a)) & (J["sec"] + W.WIN <= W.hm(b)))[0]
          for days in W.WEEKS.values() for day in days for p, (a, b) in W.PERIODS.items()}
    for w, days in W.WEEKS.items():
        Sc = T53.schedule(W.SCHED[w])
        cols_w = np.where(J[f"use_{w}"])[0]
        for f, room, sid in rooms:
            c, _ = R46.links_over(dict(links=links[cols_w]), sid)
            counted = set(cols_w[c])
            names = {str(links[i]) for i in counted}
            assert names <= over[room]
            for l in sorted(over[room]):
                rv = float(recv[w].get(l, 0.0))
                stat.append(dict(floor=f, room=room, week=w, link=l, received=rv,
                                 status="counted" if l in names else "weak" if rv > 0 else "never"))
            for day in days:
                for p, (a, b) in W.PERIODS.items():
                    bc, bo = T53.booked(Sc, day, room, W.hm(a), W.hm(b))
                    book.append(dict(room=room, week=w, day=day, period=p, kind=T53.kind(pd.Series(dict(booked=bc + bo, booked_class=bc, booked_other=bo)))))
            for i in counted:
                q = J["lab"][:, i]
                for day in days:
                    for p, (a, b) in W.PERIODS.items():
                        wm = WM[(day, p)]
                        ok = int((q[wm] >= 0).sum())
                        rows.append(dict(floor=f, room=room, week=w, link=links[i], day=day, period=p, windows=len(wm),
                                         with_data=ok, reaction_share=(q[wm] == 2).sum() / ok if ok else np.nan))
    R = pd.DataFrame(rows)
    B = pd.DataFrame(book)
    O = pd.DataFrame(stat)
    R.to_csv(os.path.join(W.HERE, "t100_room_links_weeks.csv"), index=False, float_format="%.4f")
    O.to_csv(os.path.join(W.HERE, "t100_room_links_status.csv"), index=False, float_format="%.4f")
    return R, B, rooms, O


def notes(R, rooms, O):
    for f, room, sid in rooms:
        g = R[R.room == room]
        sets = {w: set(g[g.week == w].link) for w in W.WEEKS}
        allw = set.intersection(*sets.values())
        anyw = set.union(*sets.values())
        o = O[O.room == room]
        N(f"[{f}F {room}] directed links over the room: {o.link.nunique()}; counted: week 1 {len(sets['w1'])}, "
          f"week 2 {len(sets['w2'])}, week 3 {len(sets['w3'])}; all three weeks {len(allw)}, any week {len(anyw)}")
        for w in W.WEEKS:
            ow = o[o.week == w]
            N(f"    {WEEK_JA[w]}: left out {int((ow.status != 'counted').sum())} (received too little {int((ow.status == 'weak').sum())}, "
              f"not received {int((ow.status == 'never').sum())}); too little: " +
              ", ".join(f"{r.link} {100 * r.received:.2f} %" for r in ow[ow.status == "weak"].sort_values("received", ascending=False).itertuples()))
        nev = o.groupby("link").received.max()
        N(f"    never received in any week: {int((nev == 0).sum())} directed links")
        nd = g[g.with_data == 0]
        if len(nd):
            N(f"    periods with no window with data (link, week): {len(nd)} of {len(g)} "
              f"({100 * len(nd) / len(g):.2f} %); links: " + ", ".join(f"{k} {v}" for k, v in nd.link.value_counts().head(8).items()))


def pair_status(ow):
    """node pair -> both / one / weak / never for one room and week"""
    st = {}
    for r in ow.itertuples():
        a, b = map(int, r.link.split("-"))
        st.setdefault((min(a, b), max(a, b)), []).append(r.status)
    out = {}
    for k, v in st.items():
        nc = v.count("counted")
        out[k] = "both" if nc == 2 else "one" if nc == 1 else "weak" if "weak" in v else "never"
    return out


def plan(ax, f, room, sid, st, title):
    import matplotlib.patches as mp
    r = T47.shape(sid)
    M.draw_plan(ax, f, names=True, fs=5, mute=True)
    ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], facecolor="#ffd54a", alpha=0.75,
                              edgecolor="#a16207", lw=2.0, zorder=6))
    used_nodes = set()
    for (a, b), s in sorted(st.items(), key=lambda kv: STY[kv[1]]["z"]):
        (xa, ya), (xb, yb) = T47.where(a, f), T47.where(b, f)
        y = STY[s]
        ax.plot([xa, xb], [ya, yb], color=y["color"], lw=y["lw"] * 0.9, ls=y["ls"], zorder=y["z"] - 5, solid_capstyle="round", alpha=0.9)
        used_nodes |= {a, b}
    for n in used_nodes:
        d = M.NODES[n]
        x, y = T47.where(n, f)
        if d["floor"] == f:
            ax.scatter([x], [y], s=130, color="white", edgecolor="#1c1c1c", lw=1.1, zorder=14)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=6.5, zorder=15)
        else:
            ax.plot([d["x"], x], [d["y"], y], color=T47.FLOOR_EDGE[d["floor"]], lw=0.8, zorder=13)
            ax.text(x, y, f"{d['floor']}F {n}", ha="center", va="center", fontsize=5.8, zorder=15, color="#1f2937",
                    bbox=dict(boxstyle="round,pad=0.2", fc=T47.FLOOR_TAG[d["floor"]], ec=T47.FLOOR_EDGE[d["floor"]], lw=0.8))
    ax.set_xlim(M.XLIM[0] + 34, M.XLIM[1]); ax.set_ylim(M.YLIM[1] + 8, M.YLIM[0] - 26)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")


def page(R, B, O, f, room, sid, plan_fn=None, top_in=3.7, what="上から見た図"):
    """plan_fn draws one week's picture (default: the plan seen from above); top_in = its height in inches"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    g = R[R.room == room]
    o = O[O.room == room]
    status = {(r.link, r.week): r.status for r in o.itertuples()}
    rec = {(r.link, r.week): r.received for r in o.itertuples()}
    sets = {w: set(g[g.week == w].link) for w in W.WEEKS}
    mx = o.groupby("link").received.max()
    shown = list(mx[mx > 0].index)
    never_all = sorted(mx[mx == 0].index)
    fl = lambda n: M.NODES[n]["floor"]
    order = sorted(shown, key=lambda l: (-sum(l in s for s in sets.values()), -mx[l], int(l.split("-")[0]), int(l.split("-")[1])))
    days = [(w, d) for w, ds in W.WEEKS.items() for d in ds]
    ncol = len(days) * 6 + 2                                     # one empty column between weeks
    colx = {}
    x = 0
    for k, (w, d) in enumerate(days):
        if k and days[k - 1][0] != w:
            x += 1
        for p in range(1, 7):
            colx[(w, d, p)] = x
            x += 1
    cm = H.heat_cmap(vmax=0.6)
    norm = Normalize(0, 0.6)
    img = np.ones((max(len(order), 1), ncol, 4))
    key = {(r.link, r.week, r.day, r.period): r for r in g.itertuples()}
    for i, l in enumerate(order):
        for (w, d, p), cx in colx.items():
            r = key.get((l, w, d, p))
            if r is None:
                img[i, cx] = C_WEAK if status[(l, w)] == "weak" else C_NEVER
            elif np.isfinite(r.reaction_share):
                img[i, cx] = cm(norm(r.reaction_share))
            else:
                img[i, cx] = (1, 1, 1, 1)
    nr = max(len(order), 1)
    pairs_never = sorted({(min(*map(int, l.split("-"))), max(*map(int, l.split("-")))) for l in never_all})
    nlist = int(np.ceil(len(pairs_never) / 16)) if pairs_never else 0
    Hm = 0.19 * nr + 2.2 + 0.2 * nlist
    FH = top_in + 0.4 + Hm
    fig = plt.figure(figsize=(21, FH))
    top_h = top_in / FH
    for k, w in enumerate(W.WEEKS):
        ax = fig.add_axes([0.005 + k * 0.333, 1 - top_h, 0.325, top_h - 0.7 / FH])
        ow = o[o.week == w]
        nw, nn = int((ow.status == "weak").sum()), int((ow.status == "never").sum())
        (plan_fn or plan)(ax, f, room, sid, pair_status(ow),
                          f"{WEEK_JA[w]}（{W.WEEKS[w][0][5:].replace('-', '/')}〜{W.WEEKS[w][-1][5:].replace('-', '/')}）："
                          f"数えた {len(sets[w])} 本、省いた {nw + nn} 本（受信が足りない {nw}・受信なし {nn}）")
    mat_top = 1 - top_h - 0.45 / FH
    mat_h = (0.19 * nr) / FH
    strip_h = 0.32 / FH
    ax = fig.add_axes([0.085, mat_top - strip_h - mat_h, 0.83, mat_h])
    sx = fig.add_axes([0.085, mat_top - strip_h + 0.003, 0.83, strip_h * 0.85], sharex=ax)
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{l.replace('-', '→')}（{fl(int(l.split('-')[0]))}F→{fl(int(l.split('-')[1]))}F）" for l in order], fontsize=7.5)
    for i, l in enumerate(order):
        pc = lambda v: "0" if v == 0 else "<1" if v < 0.01 else f"{100 * v:.0f}"
        ax.text(ncol - 0.5 + 1.2, i, "・".join(pc(rec[(l, w)]) for w in W.WEEKS) + " %", va="center", ha="left",
                fontsize=7.2, color="#333333")
    ax.text(ncol - 0.5 + 1.2, -1.2, "受信の割合\n第1・2・3週", va="bottom", ha="left", fontsize=7.5, color="#333333")
    for k, (w, d) in enumerate(days):
        ax.axvline(colx[(w, d, 1)] - 0.5, color="white", lw=1.2)
    ax.set_xticks([colx[(w, d, 1)] + 2.5 for w, d in days])
    nm = {d: n for w in W.WEEKS for d, n in zip(W.WEEKS[w], T53.WEEKS[w]["names"])}
    ax.set_xticklabels([f"{d[5:].replace('-', '/')}\n{nm[d]}" for w, d in days], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # booking strip
    sx.set_xlim(-0.5, ncol - 0.5); sx.set_ylim(-0.5, 0.5)
    bk = {(r.week, r.day, r.period): r.kind for r in B[B.room == room].itertuples()}
    for (w, d, p), cx in colx.items():
        k = bk.get((w, d, p), "なし")
        if k == "授業":
            sx.add_patch(Rectangle((cx - 0.45, -0.4), 0.9, 0.8, fc="#111111", ec="#111111", lw=0.8))
        elif k == "授業以外":
            sx.add_patch(Rectangle((cx - 0.45, -0.4), 0.9, 0.8, fc="white", ec="#111111", lw=0.9, ls=(0, (1.5, 1.2))))
    sx.set_yticks([0]); sx.set_yticklabels(["予約"], fontsize=8)
    sx.tick_params(length=0, labelbottom=False)
    for s in sx.spines.values():
        s.set_visible(False)
    for w in W.WEEKS:
        xs = [cx for (ww, d, p), cx in colx.items() if ww == w]
        sx.text((min(xs) + max(xs)) / 2, 0.95, WEEK_JA[w], ha="center", va="bottom", fontsize=10.5, transform=sx.transData)
    # pairs over the room never received in any week
    y0 = mat_top - strip_h - mat_h - 0.62 / FH
    if pairs_never:
        txt = "上を通るが、3 週とも 1 回も受信がない組（表に入れない、図の灰色の点線）："
        chunks = [pairs_never[i:i + 16] for i in range(0, len(pairs_never), 16)]
        fig.text(0.085, y0, txt + f"{len(pairs_never)} 組", fontsize=8.5, va="top")
        for j, ch in enumerate(chunks):
            fig.text(0.085, y0 - (0.2 + 0.2 * j) / FH, "、".join(f"{a}–{b}" for a, b in ch), fontsize=8.2, va="top", color="#333333")
    handles = [Line2D([], [], color=STY["both"]["color"], lw=2.0, label="図：数えた組（両方向）"),
               Line2D([], [], color=STY["one"]["color"], lw=1.6, label="図：数えた組（片方向だけ）"),
               Line2D([], [], color=STY["weak"]["color"], lw=1.3, ls=STY["weak"]["ls"], label="図：省いた組（受信が足りない：揺れを計算できる窓が 50 % 未満）"),
               Line2D([], [], color=STY["never"]["color"], lw=1.2, ls=STY["never"]["ls"], label="図：省いた組（受信なし）"),
               Patch(fc=C_WEAK, label="表：この週は省いた（受信が足りない）"),
               Patch(fc=C_NEVER, label="表：この週は省いた（受信なし）"),
               Patch(fc="white", ec="#9ca3af", label="表：数えるが、この時限にデータのある窓がない"),
               Patch(fc="#111111", label="予約：授業"),
               Patch(fc="white", ec="#111111", ls=(0, (1.5, 1.2)), label="予約：授業以外")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.085, 0.05 / FH), ncol=5, frameon=False, fontsize=8.5)
    cax = fig.add_axes([0.80, 0.62 / FH, 0.16, 0.12 / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]); cb.set_ticklabels(["0", "10", "20", "30", "40", "50", "60 %"])
    cb.ax.tick_params(labelsize=7.5)
    cax.set_title("表の色：その時限の「反応あり」の割合（そのリンクの窓のうち）", fontsize=8)
    inside = {"5251": "　中にノード 9", "5351": "　中にノード 13", "5451": "　中にノード 16"}.get(room, "")
    fig.text(0.005, 0.995, f"{f}F {room}{inside}：上を通るリンク（数えたもの・通信できず省いたもの、週ごと、時限ごと、{what}）",
             fontsize=14, va="top")
    return fig


def main():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    M._font()
    R, B, rooms, O = build()
    notes(R, rooms, O)
    with PdfPages(os.path.join(W.HERE, "fig_room_links_weeks_all.pdf")) as pdf:
        for f, room, sid in rooms:
            fig = page(R, B, O, f, room, sid)
            pdf.savefig(fig)
            save(fig, f"fig_room_links_weeks_{room}")
            plt.close(fig)
    N.save()


if __name__ == "__main__":
    main()

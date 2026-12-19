"""
t102: the other way round from t100/t101: for each room, ONLY the links over the room that react while the room has a
class. A link counted over the room in a week (t100) is picked in that week when the mean, over the class periods of
the room in that week (weekdays, periods 1-6, booked as class for at least half of the period, as fig_sched_rooms), of
its share of "reaction" windows is above 2 % (H.QUIET: the colour is not blue; at or below 2 % is drawn blue, the
usual level of the times without people). The first version (dd586cf) picked at least 20 % (REACT of t46).
For comparison the same mean over the periods of that room with no booking on the class days.

One page per room, the building seen from the side as t101:
  top     three 3-D pictures (week 1, 2, 3): only the picked links, coloured and widened by their class-time mean
          (both directions picked: the larger of the two)
  bottom  a table: rows = links picked in at least one week; colour = the share of reaction of the link in each
          period (as t100; dark grey = not counted that week); right: the class-time mean and the no-booking mean per
          week; strip above = the booking of the room
Judgement of three_weeks.py (one T per link from the six weekend days), as t63/t99/t100.

Output fig_room_links_class_<room> (.png/.pdf), fig_room_links_class_all.pdf, t102_room_links_class.csv,
t102_room_links_class_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t29_map as M
import t30_heat as H
import t44_video_lines3d as L4            # noqa: F401  (sets the floor distance of the 3-D drawing, as t48)
import t47_room_links_check as T47
import t53_two_weeks_rooms as T53
import t100_room_links_weeks as T100
from common import save

N = W.Notes(os.path.join(W.HERE, "t102_room_links_class_numbers.txt"))
REACT = H.QUIET          # 2 %: picked when the class-time mean is above it (not blue)
WEEK_JA = T100.WEEK_JA


def means(R, B):
    """per room, week, link: mean share of reaction over the class periods and over the no-booking periods (class days)"""
    k = B.set_index(["room", "week", "day", "period"]).kind
    R = R.copy()
    R["kind"] = [k.get((r.room, r.week, r.day, r.period), "なし") for r in R.itertuples()]
    R = R[R.day.isin(W.CLASS_DAYS)]
    g = R.groupby(["room", "week", "link"])
    out = pd.DataFrame({
        "class_mean": R[R.kind == "授業"].groupby(["room", "week", "link"]).reaction_share.mean(),
        "class_periods": R[R.kind == "授業"].groupby(["room", "week", "link"]).reaction_share.count(),
        "none_mean": R[R.kind == "なし"].groupby(["room", "week", "link"]).reaction_share.mean(),
        "none_periods": R[R.kind == "なし"].groupby(["room", "week", "link"]).reaction_share.count(),
    }).reindex(g.size().index).reset_index()
    out["picked"] = out.class_mean > REACT
    return out


def side(ax, f, room, sid, picked, title):
    """picked: link -> class-time mean, for the links picked in this week"""
    import matplotlib.patches as mp
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=6, mute=True, nodes=False, floor_labels=True, floor_fs=15, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    r = T47.shape(sid)
    u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
    ax.add_patch(mp.Polygon(np.c_[u, v], closed=True, facecolor="#ffd54a", edgecolor="#a16207", lw=2.0, alpha=0.9, zorder=9))
    pairs = {}
    for l, m in picked.items():
        a, b = map(int, l.split("-"))
        k = (min(a, b), max(a, b))
        pairs[k] = max(pairs.get(k, 0), m)
    cm = H.heat_cmap(vmax=0.6)
    for (a, b), m in sorted(pairs.items(), key=lambda kv: kv[1]):
        pth, _ = L4.path(a, b)
        ax.plot(pth[:, 0], pth[:, 1], color=cm(min(m, 0.6) / 0.6), lw=1.6 + 3.4 * min(m / 0.6, 1), zorder=14,
                solid_capstyle="round", alpha=0.95)
    M.draw_nodes_3d(ax, size=150, fs=7.5, zorder=30)
    if not pairs:
        ax.text(25, M.proj(0, 0, 3)[1], "授業中に反応したリンクはない", ha="center", va="center", fontsize=12, color="#444444",
                bbox=dict(fc="white", ec="none", alpha=0.9), zorder=40)
    u_lo, u_hi = -262, 312
    v_lo = M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10
    v_hi = M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(v_lo, v_hi)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=10.5, loc="left")


def page(R, B, Mn, f, room, sid, top_in=7.2):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle
    g = R[R.room == room]
    mm = Mn[Mn.room == room]
    sets = {w: set(g[g.week == w].link) for w in W.WEEKS}
    pk = {w: dict(zip(mm[(mm.week == w) & mm.picked].link, mm[(mm.week == w) & mm.picked].class_mean)) for w in W.WEEKS}
    anyp = set().union(*[set(v) for v in pk.values()])
    cmean = {(r.link, r.week): r.class_mean for r in mm.itertuples()}
    nmean = {(r.link, r.week): r.none_mean for r in mm.itertuples()}
    fl = lambda n: M.NODES[n]["floor"]
    order = sorted(anyp, key=lambda l: (-sum(l in v for v in pk.values()),
                                        -np.nanmean([cmean.get((l, w), np.nan) for w in W.WEEKS]), l))
    days = [(w, d) for w, ds in W.WEEKS.items() for d in ds]
    ncol = len(days) * 6 + 2
    colx, x = {}, 0
    for k, (w, d) in enumerate(days):
        if k and days[k - 1][0] != w:
            x += 1
        for p in range(1, 7):
            colx[(w, d, p)] = x
            x += 1
    cm = H.heat_cmap(vmax=0.6)
    norm = Normalize(0, 0.6)
    nr = max(len(order), 1)
    img = np.ones((nr, ncol, 4))
    key = {(r.link, r.week, r.day, r.period): r for r in g.itertuples()}
    for i, l in enumerate(order):
        for (w, d, p), cx in colx.items():
            r = key.get((l, w, d, p))
            if r is None:
                img[i, cx] = T100.C_NEVER
            elif np.isfinite(r.reaction_share):
                img[i, cx] = cm(norm(r.reaction_share))
    Hm = 0.21 * nr + 2.0
    FH = top_in + 0.4 + Hm
    fig = plt.figure(figsize=(21, FH))
    top_h = top_in / FH
    for k, w in enumerate(W.WEEKS):
        ax = fig.add_axes([0.005 + k * 0.333, 1 - top_h, 0.325, top_h - 0.7 / FH])
        side(ax, f, room, sid, pk[w], f"{WEEK_JA[w]}（{W.WEEKS[w][0][5:].replace('-', '/')}〜{W.WEEKS[w][-1][5:].replace('-', '/')}）："
                                      f"授業中に反応したリンク {len(pk[w])} 本（数えた {len(sets[w])} 本のうち）")
    mat_top = 1 - top_h - 0.45 / FH
    mat_h = (0.21 * nr) / FH
    strip_h = 0.32 / FH
    ax = fig.add_axes([0.085, mat_top - strip_h - mat_h, 0.74, mat_h])
    sx = fig.add_axes([0.085, mat_top - strip_h + 0.003, 0.74, strip_h * 0.85], sharex=ax)
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{l.replace('-', '→')}（{fl(int(l.split('-')[0]))}F→{fl(int(l.split('-')[1]))}F）" for l in order], fontsize=8)
    pc = lambda v: "−" if not np.isfinite(v) else f"{100 * v:.0f}"
    for i, l in enumerate(order):
        ax.text(ncol - 0.5 + 1.2, i, "・".join(pc(cmean.get((l, w), np.nan)) for w in W.WEEKS), va="center", ha="left", fontsize=7.6)
        ax.text(ncol - 0.5 + 13.5, i, "・".join(pc(nmean.get((l, w), np.nan)) for w in W.WEEKS), va="center", ha="left", fontsize=7.6, color="#555555")
    ax.text(ncol - 0.5 + 1.2, -1.0, "授業中の平均 %\n第1・2・3週", va="bottom", ha="left", fontsize=7.8)
    ax.text(ncol - 0.5 + 13.5, -1.0, "予約なしの平均 %\n第1・2・3週", va="bottom", ha="left", fontsize=7.8, color="#555555")
    if not order:
        ax.text(ncol / 2, 0, "3 週とも、授業中に反応したリンクはない", ha="center", va="center", fontsize=11)
    for k, (w, d) in enumerate(days):
        ax.axvline(colx[(w, d, 1)] - 0.5, color="white", lw=1.2)
    ax.set_xticks([colx[(w, d, 1)] + 2.5 for w, d in days])
    nm = {d: n for w in W.WEEKS for d, n in zip(W.WEEKS[w], T53.WEEKS[w]["names"])}
    ax.set_xticklabels([f"{d[5:].replace('-', '/')}\n{nm[d]}" for w, d in days], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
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
    handles = [Patch(fc=T100.C_NEVER, label="表：この週は数えない（使えない・省いた）"),
               Patch(fc="white", ec="#9ca3af", label="表：数えるが、この時限にデータのある窓がない"),
               Patch(fc="#111111", label="予約：授業"),
               Patch(fc="white", ec="#111111", ls=(0, (1.5, 1.2)), label="予約：授業以外")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.085, 0.05 / FH), ncol=4, frameon=False, fontsize=8.5)
    fig.text(0.085, 0.42 / FH, f"選び方：その週に数えたリンクのうち、その部屋の授業の時限（平日 1〜6 限、時限の半分以上が授業の予約）で"
                               f"「反応あり」の割合の平均が {REACT:.0%} より高い（色が青でない）もの。図の線の色と太さ＝その平均（両方向とも選ばれた組は大きいほう）。",
             fontsize=8.5, color="#333333")
    cax = fig.add_axes([0.80, 0.62 / FH, 0.16, 0.12 / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]); cb.set_ticklabels(["0", "10", "20", "30", "40", "50", "60 %"])
    cb.ax.tick_params(labelsize=7.5)
    cax.set_title("色：「反応あり」の割合（図＝授業中の平均、表＝その時限）", fontsize=8)
    inside = {"5251": "　中にノード 9", "5351": "　中にノード 13", "5451": "　中にノード 16"}.get(room, "")
    fig.text(0.005, 0.995, f"{f}F {room}{inside}：上を通るリンクのうち、授業中に反応したものだけ（週ごと、横から見た図）",
             fontsize=14, va="top")
    return fig


def main():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    M._font()
    R, B, rooms, O = T100.build()
    Mn = means(R, B)
    Mn.to_csv(os.path.join(W.HERE, "t102_room_links_class.csv"), index=False, float_format="%.4f")
    for f, room, sid in rooms:
        mm = Mn[Mn.room == room]
        parts = []
        for w in W.WEEKS:
            z = mm[mm.week == w]
            p = z[z.picked]
            parts.append(f"{WEEK_JA[w]} {len(p)} of {len(z)}" + (f" (class mean {100 * p.class_mean.mean():.2f} %, no booking {100 * p.none_mean.mean():.2f} %)" if len(p) else ""))
        N(f"[{f}F {room}] picked: " + "; ".join(parts))
        allp = set.intersection(*[set(mm[(mm.week == w) & mm.picked].link) for w in W.WEEKS])
        top = mm[mm.picked].groupby("link").class_mean.mean().sort_values(ascending=False).head(8)
        N(f"    picked in all three weeks {len(allp)}; highest class mean: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in top.items()))
    with PdfPages(os.path.join(W.HERE, "fig_room_links_class_all.pdf")) as pdf:
        for f, room, sid in rooms:
            fig = page(R, B, Mn, f, room, sid)
            pdf.savefig(fig)
            save(fig, f"fig_room_links_class_{room}")
            plt.close(fig)
    N.save()


if __name__ == "__main__":
    main()

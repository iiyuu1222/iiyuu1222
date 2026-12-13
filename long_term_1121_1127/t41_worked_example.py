# -*- coding: utf-8 -*-
"""
Task 41: one worked example of the map colour, with real numbers, for the report to the professor. RSSI sheet only.

The example: the break at 10:40 on 11/24 (Tue), the window that starts at 10:38:02, and one cell inside classroom 5351
(3F). Every number of the four steps is printed:
  (1) link 11->13 (3F central corridor -> inside classroom 5351): the 17 RSSI values of the window and their SD
      (ddof 1, floored at 0.3 dB), and the same for a quiet window at night (03:00) for comparison;
  (2) T of that link = 99th percentile of the SDs of the weekend-daytime windows (11/21 and 11/22, 9:00-18:40),
      and the decision SD > 1.1 T;
  (3) the ellipse test |c - a| + |c - b| <= |a - b| + LAMBDA for the example cell and for a cell outside;
  (4) all links through the example cell with their SD, 1.1 T and result, and the cell value = reactions / links with data.
The judgement, the cells and the ellipses are exactly those of t30 (t37 judgement, weekend-daytime T).

Output: t41_worked_example_numbers.txt, fig_ex1_sd.png/pdf (steps 1-2), fig_ex2_map.png/pdf (steps 3-4)
Run: python t41_worked_example.py
"""
import os
import numpy as np
import pandas as pd

import t29_map as M
import t30_heat as H
import t31_patterns as P
from common import load_rssi, save, HERE

OUT = os.path.join(HERE, "t41_worked_example_numbers.txt")
UNIT_M = 0.16                     # one map unit is about 0.16 m (read off the installation map, not surveyed)
LINK = "11-13"                    # 3F central corridor (11) -> inside classroom 5351 (13)
T_BREAK = "2026-11-24 10:38"      # window around the start of the 10:40 break
T_NIGHT = "2026-11-24 03:00"      # a quiet window of the same day
CELL_XY = (-114.0, 10.0)          # a cell inside classroom 5351 (3F)
OUT_XY = (-114.0, -30.0)          # a cell north of the room, outside the ellipse of 11->13
FLOOR = 3
LINES = []
RED, GREY, INK, QUIET = "#c2410c", "#6b7280", "#1f2937", "#4b5563"


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def window_of(J, when):
    ts = pd.DatetimeIndex(J["t"])
    return int(np.argmin(np.abs((ts - pd.Timestamp(when)).values)))


def cell_index(G, xy, f):
    m = (G["floor"] == f) & (G["x"] == xy[0]) & (G["y"] == xy[1])
    assert m.sum() == 1, xy
    return int(np.where(m)[0][0])


def step12(J, X):
    links = [str(x) for x in J["links"]]
    i = links.index(LINK)
    out = {}
    note(f"[1] link {LINK.replace('-', '->')}: RSSI of the 17 samples of a window (dBm), mean, SD (ddof 1)")
    for name, when in (("break", T_BREAK), ("night", T_NIGHT)):
        k = window_of(J, when)
        r = X[LINK].iloc[k:k + H_L()].to_numpy(float)
        ok = np.isfinite(r)
        mu = np.nanmean(r)
        dev2 = np.nansum((r - mu) ** 2)
        n = int(ok.sum())
        s_raw = np.sqrt(dev2 / (n - 1))
        s = max(s_raw, 0.3)
        assert abs(s - J["v"][k, i]) < 1e-3, (s, J["v"][k, i])
        t0 = pd.Timestamp(J["t"][k]); t1 = t0 + pd.Timedelta(seconds=36 * (H_L() - 1))
        note(f"  {name}: window {t0:%m/%d %H:%M:%S}-{t1:%H:%M:%S}, n = {n}")
        note("    values: " + ", ".join("—" if not np.isfinite(x) else f"{x:.0f}" for x in r))
        note(f"    mean {mu:.2f} dBm, sum of squared deviations {dev2:.2f}, SD = sqrt({dev2:.2f} / {n - 1}) = {s_raw:.2f} dB"
             + (f" -> floored at 0.3 dB" if s_raw < 0.3 else ""))
        out[name] = dict(k=k, r=r, mu=mu, s=s, s_raw=s_raw, n=n, dev2=dev2, t0=t0, t1=t1)
    ref = J["ref_2026-11-21"] | J["ref_2026-11-22"]
    sref = J["v"][ref, i]
    sref = sref[np.isfinite(sref)]
    T = float(J["T"][i])
    assert abs(np.percentile(sref, 99) - T) < 1e-3
    note(f"[2] T of {LINK.replace('-', '->')} = 99th percentile of {len(sref)} weekend-daytime windows = {T:.2f} dB; "
         f"1.1 T = {1.1 * T:.2f} dB; windows above T {np.mean(sref > T):.1%}, above 1.1 T {np.mean(sref > 1.1 * T):.1%}; "
         f"median of these windows {np.median(sref):.2f} dB")
    for name in ("break", "night"):
        s = out[name]["s"]
        lab = int(J["lab"][out[name]["k"], i])
        note(f"  {name}: SD {s:.2f} vs 1.1 T {1.1 * T:.2f} -> {'reaction (1)' if s > 1.1 * T else 'none (0)'} (lab {lab})")
    day = J["d"] == "2026-11-24"
    note(f"  on 11/24 the link is a reaction in {np.mean(J['lab'][day, i] == 2):.1%} of the windows "
         f"(08:00-19:00: {np.mean(J['lab'][day & (J['sec'] >= 8 * 3600) & (J['sec'] < 19 * 3600), i] == 2):.1%}, "
         f"00:00-06:00: {np.mean(J['lab'][day & (J['sec'] < 6 * 3600), i] == 2):.1%})")
    return out, sref, T, i


def H_L():
    return 17


def step34(J, G, W, i_link):
    links = [str(x) for x in J["links"]]
    a, b = map(int, LINK.split("-"))
    A, B = H.node_xyz(a), H.node_xyz(b)
    dab = np.linalg.norm(A - B)
    res = {}
    note(f"[3] ellipse of {LINK.replace('-', '->')}: node {a} at ({A[0]:.0f}, {A[1]:.0f}), node {b} at ({B[0]:.0f}, {B[1]:.0f}) "
         f"(map units, 1 unit ~ {UNIT_M} m), |a-b| = {dab:.1f} units = {dab * UNIT_M:.2f} m, "
         f"limit |a-b| + LAMBDA = {dab + H.LAMBDA:.1f} units = {(dab + H.LAMBDA) * UNIT_M:.2f} m; "
         f"cells inside on 3F {int(W[i_link][G['floor'] == 3].sum())}")
    for name, xy in (("example", CELL_XY), ("outside", OUT_XY)):
        c = cell_index(G, xy, FLOOR)
        Pc = np.array([G["x"][c], G["y"][c], (FLOOR - 2) * H.FLOOR_H])
        da, db = np.linalg.norm(Pc - A), np.linalg.norm(Pc - B)
        inside = da + db <= dab + H.LAMBDA
        assert inside == bool(W[i_link, c])
        note(f"  {name} cell ({xy[0]:.0f}, {xy[1]:.0f}) 3F: to {a} {da:.1f} u = {da * UNIT_M:.2f} m, to {b} {db:.1f} u = "
             f"{db * UNIT_M:.2f} m, sum {da + db:.1f} u = {(da + db) * UNIT_M:.2f} m -> {'inside' if inside else 'outside'}")
        res[name] = dict(c=c, da=da, db=db, inside=inside)
    k = window_of(J, T_BREAK)
    c = res["example"]["c"]
    lab, v, T = J["lab"][k], J["v"][k], J["T"]
    li = np.where(W[:, c])[0]
    note(f"[4] links through the example cell: {len(li)}")
    rows = []
    for j in li:
        p, q = map(int, links[j].split("-"))
        word = {2: "reaction", 1: "unsure (counted 0)", 0: "none", -1: "no data (left out)"}[int(lab[j])]
        note(f"  {links[j].replace('-', '->'):7s} {M.NODES[p]['floor']}F->{M.NODES[q]['floor']}F  SD "
             f"{'—' if not np.isfinite(v[j]) else f'{v[j]:.2f}':>5s}  T {T[j]:.2f}  1.1T {1.1 * T[j]:.2f}  {word}")
        rows.append((links[j], M.NODES[p]["floor"], M.NODES[q]["floor"], v[j], T[j], int(lab[j])))
    ok = lab[li] >= 0
    n_react, n_ok = int((lab[li] == 2).sum()), int(ok.sum())
    h = H.heat(W, lab == 2, lab >= 0)
    assert abs(h[c] - n_react / n_ok) < 1e-6
    note(f"  cell value = {n_react} / {n_ok} = {n_react / n_ok:.1%} (t30 heat {h[c]:.3f}); "
         f"colour scale: <= 2 % blue, 40 % and above the darkest red")
    m = P.mask_of(J, "breaks", H.CLS)
    r, val = H.band_rates(J, m)
    hb = H.heat(W, r, val)
    note(f"  in the band map of the breaks (all class days, {m.sum()} windows) this cell is {hb[c]:.1%}; "
         f"at night 20:30-24:00 of class days {H.heat(W, *H.band_rates(J, P.mask_of(J, [('20:30', '23:59')], H.CLS)))[c]:.1%}")
    return res, rows, h, n_react, n_ok


def fig1(J, ex, sref, T, i):
    import matplotlib.pyplot as plt
    M._font()
    fig = plt.figure(figsize=(16, 5.6))
    # (a) the 17 values of the two windows, same y span
    for row, (name, col, title) in enumerate((("break", RED, "休み時間 11/24 10:38〜10:48"), ("night", GREY, "夜 11/24 03:00〜03:10"))):
        e = ex[name]
        ax = fig.add_axes([0.04, 0.56 - row * 0.42, 0.27, 0.3])
        x = np.arange(1, 18)
        ax.axhspan(e["mu"] - e["s"], e["mu"] + e["s"], color=col, alpha=0.12, lw=0)
        ax.axhline(e["mu"], color=col, lw=1, ls="--")
        ax.plot(x, e["r"], color=col, lw=1.5, marker="o", ms=5)
        ax.set_ylim(e["mu"] - 9, e["mu"] + 9)
        ax.set_xlim(0.5, 17.5); ax.set_xticks([1, 5, 9, 13, 17])
        sv = f"s ＝ {e['s']:.2f} dB" if e["s_raw"] >= 0.3 else f"s ＝ {e['s_raw']:.2f} → 下限の 0.30 dB"
        ax.text(0.01, 0.97, f"{title}：{sv}", transform=ax.transAxes, va="top", fontsize=11, color=INK)
        ax.set_ylabel("RSSI（dBm）", fontsize=9.5, color=QUIET)
        if row == 1:
            ax.set_xlabel("窓の中の番号（36 秒ごと、17 個）", fontsize=9.5, color=QUIET)
        style(ax)
    fig.text(0.04, 0.93, "① 1 つの窓の 17 個の RSSI と標準偏差 s（帯＝平均 ± s）", fontsize=12.5, color=INK)
    # (b) how T is made
    ax = fig.add_axes([0.37, 0.14, 0.27, 0.72])
    bins = np.arange(0.3, max(sref.max(), 1.2 * T) + 0.05, 0.05)
    ax.hist(sref, bins=bins, color="#9ca3af", lw=0)
    ax.axvline(T, color=INK, lw=1.2, ls="--")
    ax.axvline(1.1 * T, color=INK, lw=1.6)
    ax.text(T, ax.get_ylim()[1] * 0.97, f" T ＝ {T:.2f} dB\n（上から 1 %）", ha="right", va="top", fontsize=10, color=INK)
    ax.text(1.1 * T, ax.get_ylim()[1] * 0.75, f" 1.1T ＝ {1.1 * T:.2f} dB", ha="left", va="top", fontsize=10, color=INK)
    ax.set_xlabel("窓の標準偏差 s（dB）", fontsize=9.5, color=QUIET)
    ax.set_ylabel("窓の数", fontsize=9.5, color=QUIET)
    style(ax)
    fig.text(0.37, 0.93, f"② T のつくり方：人の少ない土日の昼の {len(sref):,} 窓の s", fontsize=12.5, color=INK)
    # (c) the day 11/24
    ax = fig.add_axes([0.70, 0.14, 0.28, 0.72])
    day = J["d"] == "2026-11-24"
    hrs = J["sec"][day] / 3600
    s = J["v"][day, i]
    ax.plot(hrs, s, color="#9ca3af", lw=0.8)
    ax.axhline(T, color=INK, lw=1.2, ls="--"); ax.axhline(1.1 * T, color=INK, lw=1.6)
    ax.text(24.2, 1.1 * T, "1.1T", va="bottom", fontsize=10, color=INK)
    ax.text(24.2, T, "T", va="top", fontsize=10, color=INK)
    for name, col, lab in (("break", RED, "10:38 → 反応あり"), ("night", GREY, "03:00 → 反応なし")):
        e = ex[name]
        h0 = (e["t0"].hour * 3600 + e["t0"].minute * 60 + e["t0"].second) / 3600
        ax.plot([h0], [e["s"]], "o", ms=9, color=col, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{lab}（s ＝ {e['s']:.2f}）", (h0, e["s"]), xytext=(8, 8), textcoords="offset points", fontsize=10, color=INK)
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(0, max(np.nanmax(s) * 1.05, 1.3 * T))
    ax.set_xlabel("時刻（11/24 火）", fontsize=9.5, color=QUIET)
    ax.set_ylabel("窓の標準偏差 s（dB）", fontsize=9.5, color=QUIET)
    style(ax)
    fig.text(0.70, 0.93, "③ 1.1T を超えた窓が「反応あり」", fontsize=12.5, color=INK)
    fig.text(0.04, 1.0, f"手順 1・2 の計算例：リンク 11→13（3F の中央の廊下 → 教室 5351 の中）", fontsize=15, color=INK, va="top")
    save(fig, "fig_ex1_sd")


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9ca3af")
    ax.tick_params(colors=QUIET, labelsize=9)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def fig2(J, G, W, i_link, res, h, n_react, n_ok):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    M._font()
    PX, PY = (-336, 286), (76, -114)
    a, b = map(int, LINK.split("-"))
    fig = plt.figure(figsize=(16, 4.9))

    def panel(rect, title):
        ax = fig.add_axes(rect)
        M.draw_plan(ax, FLOOR, names=False, mute=True, fs=6)
        ax.set_xlim(*PX); ax.set_ylim(*PY); ax.set_aspect("equal"); ax.axis("off")
        ax.text(PX[0] + 2, PY[1] + 4, f"{FLOOR}F", fontsize=12, va="top")
        ax.set_title(title, fontsize=12.5, loc="left", color=INK)
        return ax

    ex, out = res["example"], res["outside"]
    ax = panel([0.01, 0.2, 0.48, 0.6], "④ リンク 11→13 が通るマス（だ円の中）")
    w = W[i_link].astype(float); w[w == 0] = np.nan
    ax.imshow(H.to_image(G, w, FLOOR), extent=H.extent(G), cmap=ListedColormap(["#60a5fa"]), alpha=0.45, zorder=6,
              interpolation="nearest")
    ax.plot([M.NODES[a]["x"], M.NODES[b]["x"]], [M.NODES[a]["y"], M.NODES[b]["y"]], color="#1d4e89", lw=1.5, zorder=15)
    M.draw_nodes_plan(ax, FLOOR, size=220, fs=9)
    cx, cy = G["x"][ex["c"]], G["y"][ex["c"]]
    ox, oy = G["x"][out["c"]], G["y"][out["c"]]
    ax.plot([cx], [cy], marker="*", ms=20, color=RED, mec="white", mew=1.2, zorder=20)
    ax.plot([ox], [oy], marker="X", ms=13, color=GREY, mec="white", mew=1.2, zorder=20)
    lim = (np.linalg.norm(H.node_xyz(a) - H.node_xyz(b)) + H.LAMBDA) * UNIT_M
    for nd, dist in ((b, ex["db"]), (a, ex["da"])):          # the two distances of the example cell
        nx, ny = M.NODES[nd]["x"], M.NODES[nd]["y"]
        ax.plot([cx, nx], [cy, ny], color=RED, lw=1.1, ls=(0, (3, 2)), zorder=16)
        ax.text((cx + nx) / 2, (cy + ny) / 2 - 5, f"{dist * UNIT_M:.1f} m", fontsize=9.5, color=RED, ha="center", va="bottom",
                zorder=26, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    fig.text(0.02, 0.15, f"★ 例のマス：13 まで {ex['db'] * UNIT_M:.1f} m ＋ 11 まで {ex['da'] * UNIT_M:.1f} m ＝ "
                         f"{(ex['da'] + ex['db']) * UNIT_M:.1f} m ≦ 2 台の間 {lim - H.LAMBDA * UNIT_M:.1f} m ＋ λ 1.9 m ＝ {lim:.1f} m → 通る",
             fontsize=10.5, color=INK, va="top")
    fig.text(0.02, 0.08, f"× 外のマス：13 まで {out['db'] * UNIT_M:.1f} m ＋ 11 まで {out['da'] * UNIT_M:.1f} m ＝ "
                         f"{(out['da'] + out['db']) * UNIT_M:.1f} m ＞ {lim:.1f} m → 通らない",
             fontsize=10.5, color=INK, va="top")
    ax = panel([0.51, 0.2, 0.48, 0.6], f"⑤ 11/24 10:38 の窓の地図（3F）：例のマスは {n_react} ／ {n_ok} ＝ {n_react / n_ok:.0%}")
    im = H.draw_heat(ax, G, h, FLOOR)
    M.draw_nodes_plan(ax, FLOOR, size=160, fs=8)
    ax.plot([cx], [cy], marker="*", ms=20, color="white", mec=INK, mew=1.2, zorder=20)
    cxa = fig.add_axes([0.62, 0.13, 0.26, 0.025])
    cb = fig.colorbar(im, cax=cxa, orientation="horizontal")
    cb.set_ticks([0, 0.02, 0.1, 0.2, 0.3, 0.4]); cb.set_ticklabels(["0", "2 %", "10 %", "20 %", "30 %", "40 % 以上"])
    cb.ax.tick_params(labelsize=9)
    H.key(fig, 0.62, 0.03, fs=9.5, row=True, short=True, dx=0.15)
    fig.text(0.01, 0.98, "手順 3・4 の計算例：3F の教室 5351 の中のマス（★）", fontsize=15, color=INK, va="top")
    fig.text(0.01, 0.915, "だ円＝2 台までの距離の和が「2 台の間の距離 ＋ 1.92 m」以下のマス。"
                         "マスの値＝そのマスを通るリンクのうち反応ありの割合（データのないリンクは数えない）。",
             fontsize=10.5, color=QUIET, va="top")
    save(fig, "fig_ex2_map")


def main():
    J, G, W = H.setup()
    _, X = load_rssi()
    X = X[[str(x) for x in J["links"]]]
    ex, sref, T, i = step12(J, X)
    res, rows, h, n_react, n_ok = step34(J, G, W, i)
    fig1(J, ex, sref, T, i)
    fig2(J, G, W, i, res, h, n_react, n_ok)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()

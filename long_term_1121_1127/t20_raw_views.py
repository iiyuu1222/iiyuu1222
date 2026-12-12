# -*- coding: utf-8 -*-
"""
Task 20: the raw data drawn so that every panel uses the same axes (RSSI sheet only).

  fig_raw_grid        18 x 18 small plots, sender (row) -> receiver (column). Every panel has the same axes:
                      x = the week 11/21 0:00 - 11/28 0:00 (thin vertical lines at 0:00 of each day),
                      y = -105 .. -45 dBm (thin horizontal lines every 10 dB). Replaces the version of t18_raw_table.py,
                      where each panel had its own y range.
  fig_raw_heat_2F/3F/4F   "table" view: one row per link (sent from that floor), one column per 10-min window of the week,
                      left = 10-min mean RSSI, right = 10-min SD (the fluctuation used in the report). Same colour scale
                      for every row, so rows can be compared directly.

Usage: python t20_raw_views.py  (output next to this script)
"""
from t14_locations import NODE_INFO
from t18_raw_table import ORDER, node_label
from common import *
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

YLO, YHI = -105, -45
DAYS7 = ["土", "日", "月", "火", "水", "木", "金"]
FLOOR_COL = {2: C2, 3: C3, 4: C1}
WEEKEND_BG = "#eef3f9"


def plot_grid(t, X, av):
    n = len(ORDER)
    fig = plt.figure(figsize=(19.5, 20.2))
    gs = GridSpec(n + 2, n + 2, figure=fig, left=0.095, right=0.995, bottom=0.045, top=0.885,
                  width_ratios=[1] * 6 + [0.12] + [1] * 6 + [0.12] + [1] * 6, height_ratios=[1] * 6 + [0.12] + [1] * 6 + [0.12] + [1] * 6,
                  wspace=0.06, hspace=0.06)
    pos = lambda i: i + i // 6
    tt = pd.DatetimeIndex(t)
    xh = (tt - tt[0]).total_seconds().values / 3600
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            ax = fig.add_subplot(gs[pos(i), pos(j)])
            ax.set_xlim(0, 168); ax.set_ylim(YLO, YHI)
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_color("#d0d0d0"); s_.set_linewidth(0.5)
            if j == 0:      # y ticks on the first column only (same for every panel)
                ax.set_yticks([-100, -80, -60]); ax.tick_params(axis="y", labelsize=6, length=2, pad=1, colors=INK2)
            if i == n - 1:  # day letters under the last row
                ax.set_xticks(np.arange(12, 168, 24)); ax.set_xticklabels(DAYS7, fontsize=6.3, color=INK2)
                ax.tick_params(axis="x", length=0, pad=1.5)
            L = f"{a}-{b}"
            if a == b:
                ax.set_facecolor("#ececec")
                ax.text(0.5, 0.5, str(a), ha="center", va="center", fontsize=13, color=INK, transform=ax.transAxes)
                continue
            if L not in X.columns:
                ax.set_facecolor("#fafafa")
                ax.text(0.5, 0.5, "届かない", ha="center", va="center", fontsize=6, color="#b0b0b0", transform=ax.transAxes)
                continue
            ax.axvspan(0, 48, color=WEEKEND_BG, lw=0, zorder=0)
            for h in range(24, 168, 24):
                ax.axvline(h, color="#dcdcdc", lw=0.35, zorder=0.5)
            for yv in range(-100, -45, 10):
                ax.axhline(yv, color="#e6e6e6", lw=0.3, zorder=0.5)
            same = NODE_INFO[a][0] == NODE_INFO[b][0]
            ax.plot(xh, X[L].values, color=FLOOR_COL[NODE_INFO[a][0]] if same else "#6f6f6f", lw=0.25, rasterized=True, zorder=2)
            if av[L] < 0.9:
                ax.text(0.97, 0.05, f"{av[L]:.0%}", fontsize=5.4, color=C2, transform=ax.transAxes, va="bottom", ha="right")
    for i, a in enumerate(ORDER):
        ax = fig.add_subplot(gs[pos(i), 0]); bb = ax.get_position(); ax.remove()
        fig.text(bb.x0 - 0.017, (bb.y0 + bb.y1) / 2, node_label(a, short=True), ha="right", va="center", fontsize=8.5)
        ax = fig.add_subplot(gs[0, pos(i)]); bb = ax.get_position(); ax.remove()
        fig.text((bb.x0 + bb.x1) / 2, bb.y1 + 0.004, node_label(a, short=True), ha="left", va="bottom", fontsize=8.5, rotation=40)
    fig.text(0.006, 0.99, "生データ：18 台のすべての組の RSSI（36 秒ごと、11/21〜27 の 1 週間）", fontsize=17, va="top")
    fig.text(0.006, 0.968, "行＝送るノード、列＝受け取るノード。どのマスも軸は同じ：横軸＝1 週間（土〜金、縦の細線＝毎日 0 時、薄い青＝土日）、"
             "縦軸＝−105〜−45 dBm（横の細線＝10 dB ごと。目盛りは左の列）。\n色つきの線＝同じ階の組（橙 2 階、緑 3 階、青 4 階）、灰色＝階をまたぐ組。"
             "右下の橙の数字＝受信率（90 % 未満のとき）。「届かない」＝1 週間に一度も受け取らなかった組。太い区切りは階の境目（上・左から 2 階、3 階、4 階）。",
             fontsize=10, va="top", color=INK2)
    save(fig, "fig_raw_grid")


def plot_heat(mu, sd, floor):
    links = [L for L in mu.columns if NODE_INFO[node_pair(L)[0]][0] == floor]
    nr = len(links)
    M = mu[links].T.values; S = sd[links].T.values
    fig = plt.figure(figsize=(16, 1.75 + 0.118 * nr))
    top = 1 - 1.25 / fig.get_figheight(); bottom = 0.45 / fig.get_figheight()
    gs = GridSpec(1, 5, figure=fig, left=0.075, right=0.975, top=top, bottom=bottom, width_ratios=[1, 0.02, 0.085, 1, 0.02], wspace=0.03)
    cm_rssi = LinearSegmentedColormap.from_list("r", ["#ffffd9", "#c7e9b4", "#41b6c4", "#225ea8", "#081d58"])
    cm_sd = LinearSegmentedColormap.from_list("s", ["#fff8f2", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"])
    cm_rssi.set_bad("#cfcfcf"); cm_sd.set_bad("#cfcfcf")
    nw = M.shape[1]
    for k, (A, cmap, norm, title, unit) in enumerate([(M, cm_rssi, Normalize(-102, -50), "10 分ごとの平均 RSSI（濃いほど強い）", "dBm"),
                                                      (S, cm_sd, Normalize(0, 4), "10 分ごとの標準偏差（揺らぎ。濃いほど人が動いている）", "dB（4 以上は同じ色）")]):
        ax = fig.add_subplot(gs[0, 3 * k])
        ax.imshow(np.ma.masked_invalid(A), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest", extent=(0, nw, nr, 0))
        for dd in range(1, 7):
            ax.axvline(dd * 144, color="white", lw=1.2)
        prev = None
        for r, L in enumerate(links):
            a = node_pair(L)[0]
            if prev is not None and a != prev:
                ax.axhline(r, color=INK, lw=0.8)
            prev = a
        ax.set_xticks(np.arange(72, nw, 144)); ax.set_xticklabels([f"11/{21 + i}（{DAYS7[i]}）" for i in range(7)], fontsize=8.5)
        ax.xaxis.set_ticks_position("top"); ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xticks(np.arange(0, nw + 1, 144), minor=True)
        ax.set_yticks(np.arange(nr) + 0.5)
        ax.set_yticklabels([f"{a}→{b}（{NODE_INFO[b][0]}F）" for a, b in map(node_pair, links)] if k == 0 else [], fontsize=5.6)
        ax.tick_params(axis="y", length=0, pad=1.5)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title(title, loc="left", fontsize=11.5, pad=20)
        ax.set_ylim(nr, 0)
        cax = fig.add_subplot(gs[0, 3 * k + 1])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8); cb.set_label(unit, fontsize=9)
    fig.text(0.006, 1 - 0.18 / fig.get_figheight(), f"生データの表（{floor} 階のノードが送ったリンク {nr} 本）：1 行＝1 本のリンク、1 列＝10 分（1 日 144 列、1 週間 1,008 列）",
             fontsize=13, va="top")
    fig.text(0.006, 1 - 0.5 / fig.get_figheight(), "どの行も同じ時間軸・同じ色の目盛り。白い縦線＝毎日 0 時。黒い横線＝送るノードの区切り。灰色＝届かなかった、または 10 分に 5 個未満。"
             "（　）内は受け取ったノードの階。", fontsize=9, va="top", color=INK2)
    save(fig, f"fig_raw_heat_{floor}F")


def main():
    t, X = load_rssi()
    links = [f"{a}-{b}" for a in ORDER for b in ORDER if f"{a}-{b}" in X.columns]
    X = X[links]
    av = X.notna().mean()
    plot_grid(t, X, av)
    mu, va, sd, cnt, _ = window_stats(t, X)
    assert len(mu) == 1008
    for f in (2, 3, 4):
        plot_heat(mu, sd, f)


if __name__ == "__main__":
    main()

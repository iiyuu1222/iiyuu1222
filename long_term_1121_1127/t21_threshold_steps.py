# -*- coding: utf-8 -*-
"""
Task 21: the threshold of t15 (class / unsure / no class), step by step for classroom 5251 (node 9). RSSI sheet only.

  fig_threshold_ruler  the same on one ruler: weekend daytime, weekday evenings and the 25 periods, with the three zones
  fig_threshold_steps
    (1) the value that is compared: node 9's term on 11/24, every 10 min (times the weekend daytime), with the period cores
        and the evening reference time marked
    (2) the evening reference of one day (11/26): the 9 windows of 19:00-20:30 and the two 80-min means
    (3) the 10 evening means of 11/23-27; the highest is the threshold T, the band up to 1.1 T is "unsure"
    (4) the five periods of 11/24 against T and 1.1 T

Usage: python t21_threshold_steps.py
"""
import warnings
from t15_rooms import *

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

ROOM, NODE = "5251", 9
DAY_EX, EVE_EX = "2026-11-24", "2026-11-26"
DOW = {"2026-11-23": "11/23（月）", "2026-11-24": "11/24（火）", "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）",
       "2026-11-27": "11/27（金）"}
COL = {"class": C2, "unsure": "#f7b58a", "none": "#9a9a9a"}
NAME = {"class": "授業あり", "unsure": "判定できない", "none": "授業なし"}
BAND = "#fde6d8"
YLIM = (0.6, 3.25)


def rule(ax, T, xr, label=True, fs=8.5):
    ax.axhspan(T, T * 1.10, color=BAND, lw=0, zorder=0)
    ax.axhline(T, color=INK, lw=1.0, zorder=1)
    if label:
        ax.text(xr, T * 0.985, f"しきい値 T＝{T:.3f}", ha="right", va="top", fontsize=fs)
        ax.text(xr, T * 1.10 * 1.01, f"1.1 T＝{T * 1.1:.3f}", ha="right", va="bottom", fontsize=fs, color=C2)


def style(ax):
    ax.set_ylim(*YLIM)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def plot_ruler(U, d, m, P):
    """One ruler: weekend daytime, weekday evenings and the 25 periods of 5251 on the same scale, with the three zones."""
    u = U[NODE]
    T = 2 ** ref_blocks(U, d, m, NODE, CLASS_DAYS, 19 * 60, 20 * 60 + 30).max()
    we = 2 ** ref_blocks(U, d, m, NODE, WEEKEND, 9 * 60, 18 * 60 + 40)
    ev = 2 ** ref_blocks(U, d, m, NODE, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
    q = P[P.room == ROOM]
    x0, x1 = 0.75, 2.7
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    ax.axvspan(x0, T, color="#f4f4f4", lw=0, zorder=0)
    ax.axvspan(T, T * 1.1, color=BAND, lw=0, zorder=0)
    ax.axvspan(T * 1.1, x1, color="#fff4ec", lw=0, zorder=0)
    ax.axvline(T, color=INK, lw=1.2, zorder=1)
    ax.axvline(T * 1.1, color=C2, lw=0.9, ls=(0, (3, 2)), zorder=1)
    for xa, xb, lab, c in [(x0, T, "授業なし", INK2), (T, T * 1.1, "判定\nできない", C2), (T * 1.1, x1, "授業あり", C2)]:
        ax.text((xa + xb) / 2, 3.62, lab, ha="center", va="center", fontsize=11 if "\n" not in lab else 8.5, color=c)
    rng = np.random.default_rng(1)
    jit = lambda n: rng.uniform(-0.17, 0.17, n)
    ax.scatter(we, 3 + jit(len(we)), s=12, color=C1, alpha=0.45, lw=0)
    ax.scatter(ev, 2 + jit(len(ev)), s=34, color=INK2, lw=0)
    ax.scatter([ev.max()], [2], s=0)
    for lab, c in COL.items():
        r = q[q.label == lab]
        ax.scatter(2 ** r.score, 1 + jit(len(r)), s=46, color=c, edgecolor="white", lw=0.5, label=f"{NAME[lab]} {len(r)}")
    ax.set_yticks([3, 2, 1])
    ax.set_yticklabels(["土日の昼\n（人がほとんどいない）", "平日の夜 19:00〜20:30\n（人はいるが、授業はない）", "授業の時限\n（11/23〜27 の 25 時限）"], fontsize=9.5)
    ax.set_ylim(0.45, 3.85); ax.set_xlim(x0, x1)
    ax.set_xlabel(f"教室 {ROOM} のノード {NODE} の揺れ：土日の昼の何倍か（80 分の平均）", fontsize=10)
    ax.annotate(f"夜のいちばん大きい値\n＝しきい値 T（{T:.2f} 倍）", xy=(ev.max(), 2.05), xytext=(1.6, 2.45), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), va="center")
    ax.text(T * 1.1 + 0.02, 0.55, f"1.1 T＝{T * 1.1:.2f}", color=C2, fontsize=9, va="bottom")
    ax.legend(loc="lower right", fontsize=8.8, frameon=False, ncol=3, bbox_to_anchor=(1.0, -0.01))
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.01, 0.975, "しきい値を 1 本のものさしで見る（教室 5251）", fontsize=14, va="top")
    fig.text(0.01, 0.905, "授業がない平日の夜に出た揺れのうち、いちばん大きい値に線を引く。線より右（大きい）は授業のせい、と考える。"
             "線のすぐ右（10 % まで）は、たまたまかもしれないので判定しない。", fontsize=9.5, va="top", color=INK2)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.8, bottom=0.14)
    save(fig, "fig_threshold_ruler")


def main():
    Y, d, m, ref = window_ratios("cover")
    U, R = decompose(Y, 1.0)
    P, info = label_rooms(U, d, m)
    u = U[NODE]
    ev = ref_blocks(U, d, m, NODE, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
    T = 2 ** ev.max()

    fig = plt.figure(figsize=(14, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1, 1.15, 1], hspace=0.38, wspace=0.26,
                          left=0.06, right=0.985, top=0.885, bottom=0.135)

    # (1) the value that is compared
    ax = fig.add_subplot(gs[0, :])
    msk = (d == DAY_EX) & (m >= 6 * 60) & (m < 22 * 60)
    x = (m[msk] + 5) / 60
    for k, (a, b) in enumerate(TT_CORE, 1):
        ax.axvspan(hm(a) / 60, hm(b) / 60, color="#fff1e6", lw=0, zorder=0)
        ax.text((hm(a) + hm(b)) / 120, YLIM[1] - 0.05, f"{k} 限の中ほど\n{a}〜{b}", ha="center", va="top", fontsize=8.3, color=C2)
    ax.axvspan(19, 20.5, color="#ececec", lw=0, zorder=0)
    ax.text(19.75, YLIM[1] - 0.05, "夜の基準\n19:00〜20:30", ha="center", va="top", fontsize=8.3, color=INK2)
    ax.axhline(1, color=C1, lw=0.9, ls=(0, (4, 3)))
    ax.text(6.1, 1.0, "1＝土日の昼と同じ", color=C1, fontsize=8.3, va="bottom")
    ax.plot(x, 2 ** u[msk].values, color=INK, lw=1.0, marker="o", ms=3)
    ax.set_xlim(6, 22); ax.set_xticks(range(6, 23, 2)); ax.set_xticklabels([f"{h}:00" for h in range(6, 23, 2)])
    ax.set_ylabel("土日の昼の何倍か")
    style(ax)
    ax.set_title(f"① 比べる値：教室 {ROOM} のノード {NODE} の揺れ（10 分ごと、{DOW[DAY_EX]}）", loc="left", fontsize=11.5, pad=8)

    # (2) the evening reference of one day
    ax = fig.add_subplot(gs[1, 0])
    msk = (d == EVE_EX) & (m >= 19 * 60) & (m < 20 * 60 + 30)
    v = 2 ** u[msk].values; st = m[msk]
    ax.bar((st + 5) / 60, v, width=8 / 60, color="#cfcfcf", edgecolor="white", zorder=2)
    blocks = u[msk].rolling(8).mean().dropna().values
    for j, (b, lab) in enumerate(zip(blocks, ["19:00〜20:20", "19:10〜20:30"])):
        x0 = 19 + j / 6; x1 = x0 + 80 / 60
        c = INK if j == 0 else C1
        ax.plot([x0, x1], [2 ** b] * 2, color=c, lw=2.4, zorder=3)
        ax.text(0.03, 0.80 - 0.075 * j, f"{'黒' if j == 0 else '青'}の線：{lab} の平均 {2 ** b:.3f}", transform=ax.transAxes,
                fontsize=8.8, color=c, va="top")
    ax.set_xlim(18.95, 20.55); ax.set_xticks([19, 19.5, 20, 20.5]); ax.set_xticklabels(["19:00", "19:30", "20:00", "20:30"])
    ax.set_ylabel("土日の昼の何倍か")
    style(ax)
    ax.set_title(f"② 夜の基準を作る（例：{DOW[EVE_EX]}）", loc="left", fontsize=11, pad=8)
    ax.text(0.03, 0.97, "棒＝10 分ごとの値（9 個）。続いた 8 個（80 分）の\n平均を、10 分ずらして 2 つとる。", transform=ax.transAxes,
            fontsize=8.5, va="top", color=INK2)

    # (3) the 10 evening means -> T
    ax = fig.add_subplot(gs[1, 1])
    rule(ax, T, 6.45)
    vals = []
    for i, day in enumerate(CLASS_DAYS):
        s = u[(d == day) & (m >= 19 * 60) & (m < 20 * 60 + 30)].rolling(8).mean().dropna().values
        for j, b in enumerate(s):
            vals.append((i + (j - 0.5) * 0.22, 2 ** b))
    mx = max(vals, key=lambda p: p[1])
    for xx, yy in vals:
        top = (xx, yy) == mx
        ax.scatter(xx, yy, s=60 if top else 30, color=INK if top else INK2, zorder=3, edgecolor="white", lw=0.5)
    ax.annotate("10 個の最大＝しきい値 T", xy=mx, xytext=(mx[0] - 1.6, mx[1] + 0.55), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.text(6.45, YLIM[1] - 0.05, "授業あり", ha="right", va="top", fontsize=9, color=C2)
    ax.text(6.45, T * 1.05, "判定できない", ha="right", va="center", fontsize=8.5, color=C2)
    ax.text(6.45, 0.68, "授業なし", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(5)); ax.set_xticklabels([DOW[x_].replace("（", "\n（") for x_ in CLASS_DAYS], fontsize=8.5)
    ax.set_xlim(-0.5, 6.5)
    style(ax)
    ax.set_title("③ 5 日 × 2 ＝ 10 個の最大をしきい値 T にする", loc="left", fontsize=11, pad=8)
    ax.text(0.03, 0.97, "点＝各日の夜の 80 分の平均（1 日 2 つ）。\n帯＝T からその 10 % 上まで（判定できない）。", transform=ax.transAxes,
            fontsize=8.5, va="top", color=INK2)

    # (4) the periods of one day
    ax = fig.add_subplot(gs[1, 2])
    rule(ax, T, 5.45, label=False)
    q = P[(P.room == ROOM) & (P.day == DAY_EX)].sort_values("period")
    for _, r in q.iterrows():
        val = 2 ** r.score
        ax.scatter(r.period, val, s=70, color=COL[r.label], edgecolor="white", lw=0.6, zorder=3)
        below = r.label == "none"
        ax.text(r.period, val - 0.09 if below else val + 0.12, f"{val:.2f}\n{NAME[r.label]}", ha="center", va="top" if below else "bottom",
                fontsize=8.3, color=C2 if not below else INK2)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([f"{k} 限\n{a}〜\n{b}" for k, (a, b) in enumerate(TT_CORE, 1)], fontsize=7.8)
    ax.set_xlim(0.5, 5.5)
    style(ax)
    ax.set_title(f"④ 時限の値と比べる（{DOW[DAY_EX]}）", loc="left", fontsize=11, pad=8)
    ax.text(0.03, 0.97, "時限の値＝中ほど 80 分（10 分 × 8 個）の平均。\n黒線と帯は③と同じ。", transform=ax.transAxes, fontsize=8.5,
            va="top", color=INK2)

    fig.text(0.01, 0.985, f"しきい値の決め方を順に（教室 {ROOM}、ノード {NODE}）", fontsize=15, va="top")
    fig.text(0.01, 0.95, "値はすべて「教室のノードの揺れが土日の昼の何倍か」（10 分ごとの標準偏差を土日の昼の中央値で割り、"
             "2 台のノードに分けたもの）。平均は対数のままとった（比の幾何平均）。", fontsize=9.5, va="top", color=INK2)
    fig.text(0.01, 0.025, f"判定：時限の値 ≦ T → 授業なし　／　T ＜ 値 ≦ 1.1 T → 判定できない　／　1.1 T ＜ 値 → 授業あり"
             f"（5251 は T＝{T:.3f}、5351 は 1.125、5451 は 1.164）", fontsize=10.5, va="bottom")
    save(fig, "fig_threshold_steps")
    print("T", T, "blocks", np.round(2 ** ev, 3))
    print(q[["period", "score", "label"]].assign(x=lambda z: 2 ** z.score))
    plot_ruler(U, d, m, P)


if __name__ == "__main__":
    main()

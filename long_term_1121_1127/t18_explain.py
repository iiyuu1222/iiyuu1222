# -*- coding: utf-8 -*-
"""
Task 18c: figures that explain the methods in plain words (Japanese labels).  RSSI only.

  fig_explain_sd         what "the SD of a 10-min window" means: one link (9->8, classroom 5251 -> central corridor), the same
                         hour (10:00-11:00) on a weekday (11/25) and on Sunday (11/22), the 16-17 samples of each window
  fig_explain_shift      how "the peaks line up with the breaks to the minute" is judged: the 7 room-change windows of the
                         timetable are shifted together by -60...+60 min and the fluctuation inside them is scored (t8)
  fig_explain_threshold  how the class / no class threshold of t15 is set: the weekday-evening blocks (no class), their
                         maximum, the 10 % "unsure" band, the weekend blocks and the 25 class periods of each room
  fig_explain_hmm        what the hidden Markov model of t16 does: its 3 states and the chances of staying / moving per
                         10 min (classroom 5251), and the states it picks on one day
Also printed (logs/t18_explain.log): the t15 labels with other widths of the "unsure" band (0, 5, 10, 20, 30 %).
"""
import warnings
from t15_rooms import *
from t16_rooms_unsup import fit_hmm
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
TRANS = ["08:50", "10:40", "12:30", "13:10", "15:00", "16:50", "18:40"]
PERIODS = [("1", "09:00", "10:40"), ("2", "10:50", "12:30"), ("3", "13:20", "15:00"), ("4", "15:10", "16:50"), ("5", "17:00", "18:40")]


# ---------------------------------------------------------------- 1. SD of a 10-min window
def plot_sd():
    t, X = load_rssi()
    tt = pd.DatetimeIndex(t)
    L = "9-8"
    cases = [("2026-11-25", "平日 11/25（水）10:00〜11:00", C2), ("2026-11-22", "日曜 11/22 10:00〜11:00", C1)]
    fig = plt.figure(figsize=(13.5, 6.4))
    axes = [fig.add_axes([0.06, 0.56, 0.56, 0.32]), fig.add_axes([0.06, 0.12, 0.56, 0.32])]
    zooms = [fig.add_axes([0.70, 0.56, 0.28, 0.32]), fig.add_axes([0.70, 0.12, 0.28, 0.32])]
    ylo, yhi = -92, -70
    for ax, az, (day, title, col) in zip(axes, zooms, cases):
        t0 = pd.Timestamp(f"{day} 10:00")
        k = (tt >= t0) & (tt < t0 + pd.Timedelta("60min"))
        x = (tt[k] - t0).total_seconds().values / 60
        y = X[L].values[k]
        ax.plot(x, y, color=col, lw=0.8, alpha=0.6)
        ax.scatter(x, y, s=12, color=col, zorder=3)
        for w in range(6):
            sel = (x >= 10 * w) & (x < 10 * w + 10)
            mu, sd = np.nanmean(y[sel]), np.nanstd(y[sel], ddof=1)
            ax.add_patch(mpatches.Rectangle((10 * w + 0.3, mu - sd), 9.4, 2 * sd, color=col, alpha=0.12, lw=0))
            ax.plot([10 * w + 0.3, 10 * w + 9.7], [mu, mu], color=INK2, lw=0.8, ls="--")
            ax.text(10 * w + 5, yhi - 0.6, f"SD {sd:.1f} dB\n（{int(np.isfinite(y[sel]).sum())} 個）", ha="center", va="top", fontsize=8.5)
            if w:
                ax.axvline(10 * w, color=INK, lw=0.8)
        ax.axvspan(40, 50, color="#fff1e6", zorder=0, lw=0)
        ax.text(45, ylo + 0.5, "休み時間 10:40〜10:50", ha="center", va="bottom", fontsize=8, color=C2)
        ax.set_xlim(0, 60); ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(0, 61, 10)); ax.set_xticklabels([f"10:{m:02d}" if m < 60 else "11:00" for m in range(0, 61, 10)])
        ax.set_ylabel("RSSI [dBm]")
        ax.set_title(title + "　（リンク 9→8：教室 5251 → 中央の廊下、点＝36 秒ごとの値）", loc="left", fontsize=10.5)
        # zoom: one window 10:30-10:40
        sel = (x >= 30) & (x < 40)
        xs, ys = x[sel], y[sel]
        mu, sd = np.nanmean(ys), np.nanstd(ys, ddof=1)
        az.add_patch(mpatches.Rectangle((30, mu - sd), 10, 2 * sd, color=col, alpha=0.15, lw=0))
        az.axhline(mu, color=INK2, lw=1, ls="--")
        for xi, yi in zip(xs, ys):
            az.plot([xi, xi], [mu, yi], color=INK2, lw=0.7)
        az.scatter(xs, ys, s=22, color=col, zorder=3)
        az.set_xlim(29.5, 40.5); az.set_ylim(ylo, yhi)
        az.set_xticks([30, 35, 40]); az.set_xticklabels(["10:30", "10:35", "10:40"])
        az.set_title(f"10:30〜10:40 の 10 分を拡大", loc="left", fontsize=10)
        az.text(29.8, mu - 0.25, f"平均 {mu:.1f}", ha="left", va="top", fontsize=8.5, color=INK2)
        az.text(29.8, yhi - 0.6, f"標準偏差（SD）＝ {sd:.1f} dB\n縦の細い線（平均からのずれ）の\n大きさの目安。帯は 平均 ± SD。",
                ha="left", va="top", fontsize=8.5)
    fig.text(0.01, 0.985, "「10 分の窓の標準偏差」とは：10 分間に、電波の強さがどれだけ上下したか", fontsize=14, va="top")
    fig.text(0.01, 0.025, "人がいないと値はほとんど同じ（日曜は −79 dBm 前後で SD 0〜0.6 dB）。人が動くと電波が遮られたり反射したりして、"
             "値が上下し、SD が大きくなる（平日は 1.1〜3.8 dB）。\n36 秒ごとに測るので、10 分の窓には 16〜17 個の値が入る。この SD を、リンクごと・窓ごとに計算して使った。",
             fontsize=9.5, color=INK2)
    save(fig, "fig_explain_sd")


# ---------------------------------------------------------------- 2. lining up with the breaks
def minute_profile():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    tt = pd.DatetimeIndex(t)
    sd = X.rolling(5, center=True, min_periods=4).std()
    act = sd.median(axis=1).values
    day = np.asarray(tt.strftime("%Y-%m-%d")); minute = np.asarray(tt.hour * 60 + tt.minute)
    return pd.DataFrame({"a": act, "d": day, "m": minute}).groupby(["d", "m"]).a.mean().unstack(0).reindex(range(1440))


def score(p, off):
    msk = np.zeros(1440, bool)
    for s in TRANS:
        msk[hm(s) + off:hm(s) + off + 10] = True
    return p[msk].mean() - p[hm("08:00"):hm("19:30")].mean()


def plot_shift():
    prof = minute_profile()
    wk = prof[WEEKDAY].mean(axis=1).values; we = prof[WEEKEND].mean(axis=1).values
    sm = lambda a: pd.Series(a).rolling(5, center=True, min_periods=3).mean().values
    offs = np.arange(-60, 61)
    fig = plt.figure(figsize=(13.5, 7.4))
    ax = fig.add_axes([0.06, 0.53, 0.92, 0.34])
    x = np.arange(1440) / 60
    sl = slice(hm("08:00"), hm("19:30"))
    for k, a, b in PERIODS:
        ax.axvspan(hm(a) / 60, hm(b) / 60, color="#f3f3f3", lw=0, zorder=0)
        ax.text((hm(a) + hm(b)) / 120, 0.985, f"{k} 限", ha="center", va="top", fontsize=8.5, color=INK2, transform=ax.get_xaxis_transform())
    for s in TRANS:
        ax.axvspan(hm(s) / 60, (hm(s) + 10) / 60, color=C2, alpha=0.28, lw=0, zorder=1)
        ax.add_patch(mpatches.Rectangle(((hm(s) + 20) / 60, 0.02), 10 / 60, 0.96, transform=ax.get_xaxis_transform(), fill=False,
                                        edgecolor=INK2, lw=0.9, ls=(0, (2, 1.5)), zorder=2))
    ax.plot(x[sl], sm(we)[sl], color=C1, lw=1.3, label="土日の平均")
    ax.plot(x[sl], sm(wk)[sl], color=C2, lw=2, label="平日 4 日の平均")
    ax.set_xlim(8, 19.5); ax.set_ylim(0.4, 0.95)
    ax.set_xticks(range(8, 20)); ax.set_xticklabels([f"{h}時" for h in range(8, 20)])
    ax.set_ylabel("揺らぎ [dB]\n（123 本の中央値）")
    ax.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9), fontsize=8.5)
    ax.set_title("① 時間割で決まる「教室を移る 10 分」7 か所（橙の帯）の揺らぎを、その日の 8:00〜19:30 の平均と比べる"
                 "　（点線の枠＝20 分ずらしたとき）", loc="left", fontsize=10.5)
    ax2 = fig.add_axes([0.06, 0.09, 0.55, 0.32])
    for d in WEEKDAY:
        ax2.plot(offs, [score(prof[d].values, o) for o in offs], color=C2, lw=0.6, alpha=0.45)
    sw = np.array([score(wk, o) for o in offs])
    ax2.plot(offs, sw, color=C2, lw=2.2, label="平日 4 日の平均（細線＝各平日）")
    ax2.plot(offs, [score(prof[HOLIDAY[0]].values, o) for o in offs], color=C3, lw=1.2, label="11/23")
    ax2.plot(offs, [score(we, o) for o in offs], color=C1, lw=1.4, label="土日の平均")
    ax2.axvline(0, color=INK, lw=0.8, ls=":"); ax2.axhline(0, color=AXIS, lw=0.6)
    b = offs[sw.argmax()]
    ax2.annotate(f"いちばん大きいのは {b:+d} 分\n＝時間割どおりの時刻", xy=(b, sw.max()), xytext=(22, sw.max() * 0.95), fontsize=9,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax2.annotate("20 分ずらすと\nほぼ 0", xy=(20, score(wk, 20)), xytext=(36, 0.06), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax2.set_xlabel("時間割をずらした分 [分]（＋＝遅らせる）")
    ax2.set_ylabel("7 か所の揺らぎ − 1 日の平均 [dB]")
    ax2.set_xticks(range(-60, 61, 15)); ax2.legend(loc="upper left", fontsize=8.5)
    ax2.set_title("② 7 か所をまとめて −60〜+60 分、1 分ずつずらして同じ計算をする", loc="left", fontsize=10.5)
    fig.text(0.64, 0.38, "読み方", fontsize=11, va="top")
    fig.text(0.64, 0.34, "・休み時間に人が動くなら、ずらさないとき（0 分）が\n　いちばん大きくなるはず。\n"
             "・結果は、平日 4 日も 11/23 も −3〜+1 分で最大。\n　15 分以上ずらすと、どの日も 0.05 dB 以下に下がる。\n"
             "・土日は、どこにずらしてもほぼ 0（時刻による差がない）。\n"
             "・揺らぎは、123 本のリンク（18 台すべてを含む）それぞれの\n　3 分間（5 個の値）の標準偏差の中央値。1 分ごとに平均した。\n"
             "　→ 特定のノードではなく、建物全体の動きを見ている。", fontsize=9.3, va="top", linespacing=1.5)
    fig.text(0.01, 0.985, "「揺らぎの山が休み時間に分単位でそろう」の確かめ方", fontsize=14, va="top")
    save(fig, "fig_explain_shift")


# ---------------------------------------------------------------- 3. the threshold of t15
def plot_threshold(U, d, m):
    P, info = label_rooms(U, d, m)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.3), sharey=True)
    rng = np.random.default_rng(0)
    colors = {"class": C2, "unsure": "#f7b58a", "none": "#9a9a9a"}
    names = {"class": "授業あり", "unsure": "判定できない", "none": "授業なし"}
    for ax, (room, n) in zip(axes, ROOMS.items()):
        ev = 2 ** ref_blocks(U, d, m, n, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
        we = 2 ** ref_blocks(U, d, m, n, WEEKEND, 9 * 60, 18 * 60 + 40)
        thr = ev.max()
        ax.axhspan(thr, thr * 1.10, color="#fde6d8", lw=0, zorder=0)
        ax.axhline(thr, color=INK, lw=1.0)
        ax.text(-0.45, thr * 1.048, f"黒線：しきい値 {thr:.2f} 倍（平日の夜の最大）", ha="left", va="center", fontsize=8.3)
        ax.text(-0.45, thr * 1.11, "帯：その 10 % 上まで＝判定できない", ha="left", va="bottom", fontsize=8.3, color=C2)
        ax.scatter(rng.uniform(-0.25, 0.25, len(we)), we, s=7, color=C1, alpha=0.5)
        ax.scatter(rng.uniform(0.75, 1.25, len(ev)), ev, s=18, color=INK2)
        q = P[P.room == room]
        for lab, c in colors.items():
            r = q[q.label == lab]
            ax.scatter(rng.uniform(1.75, 2.25, len(r)), 2 ** r.score, s=26, color=c, edgecolor="white", lw=0.4, label=f"{names[lab]} {len(r)}")
        ax.set_yscale("log"); ax.set_ylim(0.85, 2.8)
        ax.set_yticks([0.9, 1, 1.2, 1.5, 2, 2.5]); ax.set_yticklabels(["0.9", "1", "1.2", "1.5", "2", "2.5"]); ax.minorticks_off()
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["土日の昼\n（80 分ずつ）", "平日の夜\n19:00〜20:30\n（授業なし）", "授業の時限\n（11/23〜27 の 25）"], fontsize=8.5)
        ax.set_xlim(-0.5, 2.6)
        ax.set_title(f"教室 {room}（ノード {n}）", loc="left", fontsize=11)
        ax.legend(loc="upper left", fontsize=8, handletextpad=0.2)
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("教室ノードの揺れ（土日の昼の何倍か）")
    fig.text(0.01, 0.985, "授業あり・なしのしきい値の決め方（発見 8）", fontsize=14, va="top")
    fig.text(0.01, 0.025, "平日の夜 19:00〜20:30 は建物に人がいるが授業はない。その時間の 80 分の平均（各日 2 つ × 5 日＝10 個、灰色）の最大を"
             "「授業がなくても出る大きさ」とし、しきい値にした。\n授業の時限の 80 分（各時限の最初と最後の 10 分を除く）の平均がしきい値以下なら授業なし、"
             "しきい値より 10 % 以内で上なら判定できない、それより上なら授業あり。土日（青）は平日の夜よりも静かなので、基準にすると低すぎる。",
             fontsize=9.3, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.25, wspace=0.08)
    save(fig, "fig_explain_threshold")


def margin_variants(U, d, m):
    import t15_rooms as T
    rows = []
    for pct in (0, 5, 10, 20, 30):
        T.MARGIN = np.log2(1 + pct / 100)
        P, _ = T.label_rooms(U, d, m)
        for room in ROOMS:
            c = P[P.room == room].label.value_counts()
            rows.append({"unsure band": f"{pct} %", "room": room, "class": int(c.get("class", 0)), "unsure": int(c.get("unsure", 0)),
                         "none": int(c.get("none", 0))})
    T.MARGIN = np.log2(1.10)
    V = pd.DataFrame(rows)
    print("t15 labels with other widths of the unsure band (class / unsure / none of 25 periods):")
    print(V.pivot(index="room", columns="unsure band", values=["class", "unsure", "none"]).to_string()); print()
    # other ways to set the threshold from the same evening blocks
    for room, n in ROOMS.items():
        ev = ref_blocks(U, d, m, n, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
        Pm = period_means(U, d, m, CLASS_DAYS); s = Pm[Pm.room == room].score
        for nm, thr in (("max (used)", ev.max()), ("2nd highest", np.sort(ev)[-2]), ("mean + 2 SD", ev.mean() + 2 * ev.std(ddof=1))):
            print(f"  {room} threshold = evening {nm}: {2 ** thr:.3f} x -> class (more than 10 % above) {int((s > thr + np.log2(1.1)).sum())}, "
                  f"none {int((s <= thr).sum())}")
    print()


# ---------------------------------------------------------------- 4. hidden Markov model
def plot_hmm(U, d, m):
    room, n = "5251", 9
    x = U[n].values.reshape(-1, 1)
    h, ll, bic = fit_hmm(x, 3)
    order = np.argsort(h.means_.ravel())
    A = h.transmat_[np.ix_(order, order)]
    mean_x = 2 ** h.means_.ravel()[order]
    sd_x = np.sqrt(h.covars_.ravel()[order])
    states = np.argsort(order)[h.predict(x)]
    print("HMM k=3, room 5251: state means x weekend", np.round(mean_x, 2), "SD (log2)", np.round(sd_x, 3))
    print("transition matrix per 10 min (rows = now, cols = next; empty / a few people / class):")
    print(pd.DataFrame(A, index=["empty", "few", "class"], columns=["empty", "few", "class"]).round(3).to_string())
    print("expected stay [min]:", {k: round(10 / (1 - A[i, i]), 0) for i, k in enumerate(["empty", "few", "class"])}); print()

    fig = plt.figure(figsize=(13.5, 6.6))
    ax = fig.add_axes([0.0, 0.33, 0.42, 0.55]); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
    pos = [(1.6, 2.4), (5.0, 2.4), (8.4, 2.4)]
    cols = ["#e9e9e9", "#cfe3fa", C1]
    names = ["空", "少し人がいる", "授業"]
    for i, ((px, py), c) in enumerate(zip(pos, cols)):
        ax.add_patch(mpatches.Circle((px, py), 1.05, facecolor=c, edgecolor=INK2, lw=1))
        ax.text(px, py + 0.2, names[i], ha="center", va="center", fontsize=11.5, color="white" if i == 2 else INK)
        ax.text(px, py - 0.35, f"揺れ {mean_x[i]:.2f} 倍", ha="center", va="center", fontsize=9, color="white" if i == 2 else INK)
        ax.add_patch(FancyArrowPatch((px - 0.45, py + 0.95), (px + 0.45, py + 0.95), connectionstyle="arc3,rad=-1.6",
                                     arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1))
        ax.text(px, py + 2.0, f"そのまま {A[i, i]:.0%}", ha="center", va="bottom", fontsize=9.5)
    for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        (x0, y0), (x1, y1) = pos[i], pos[j]
        fwd = j > i
        yy = y0 + (0.3 if fwd else -0.3)
        p0, p1 = (x0 + (1.05 if fwd else -1.05), yy), (x1 + (-1.05 if fwd else 1.05), yy)
        ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle="arc3,rad=-0.3", arrowstyle="-|>", mutation_scale=11, color=INK2, lw=0.9))
        ax.text((x0 + x1) / 2, yy + (0.62 if fwd else -0.62), f"{A[i, j]:.0%}", ha="center", va="center", fontsize=9.5)
    ax.text(5.0, 0.55, f"空 → 授業、授業 → 空 と直接移ることはほとんどない（{A[0, 2]:.1%}、{A[2, 0]:.1%}）", ha="center", fontsize=8.8, color=INK2)
    ax.text(0.2, 6.1, "① モデルが自分で見つけた 3 つの状態と、10 分ごとに移る確率（教室 5251）", fontsize=10.5, va="top")
    # one day
    ax2 = fig.add_axes([0.47, 0.42, 0.51, 0.42])
    day = "2026-11-24"
    k = d == day
    xh = m[k] / 60 + 5 / 60
    for kk, a, b in PERIODS:
        ax2.axvspan(hm(a) / 60, hm(b) / 60, color="#f3f3f3", lw=0, zorder=0)
        ax2.text((hm(a) + hm(b)) / 120, 2.75, f"{kk} 限", ha="center", va="top", fontsize=8.5, color=INK2)
    ax2.plot(xh, 2 ** U[n].values[k], color=INK, lw=1.1)
    ax2.set_xlim(6, 22); ax2.set_ylim(0.7, 2.8); ax2.set_yscale("log")
    ax2.set_yticks([0.8, 1, 1.5, 2, 2.5]); ax2.set_yticklabels(["0.8", "1", "1.5", "2", "2.5"]); ax2.minorticks_off()
    ax2.set_xticks(range(6, 23, 2)); ax2.set_xticklabels([])
    ax2.set_ylabel("教室ノードの揺れ\n（土日の昼の何倍か）")
    ax2.set_title("② 11/24（火）の教室 5251：見えるのは揺れ（線）だけ", loc="left", fontsize=10.5)
    ax3 = fig.add_axes([0.47, 0.32, 0.51, 0.07])
    st = states[k]
    for xi, s in zip(m[k], st):
        ax3.add_patch(mpatches.Rectangle((xi / 60, 0), 10 / 60, 1, color=cols[s], lw=0))
    ax3.set_xlim(6, 22); ax3.set_ylim(0, 1); ax3.set_yticks([])
    ax3.set_xticks(range(6, 23, 2)); ax3.set_xticklabels([f"{h}時" for h in range(6, 23, 2)])
    for s_ in ax3.spines.values():
        s_.set_visible(False)
    ax3.set_title("モデルが選んだ状態（隠れた状態）", loc="left", fontsize=9.5)
    fig.text(0.47, 0.205, "4 限の終わり（16:40）ごろに「授業」から外れ、5 限は「空」になる（11/24 の 5 限は授業なし）。時間割はモデルに入れていない。",
             fontsize=9.2, color=INK2)
    fig.text(0.01, 0.985, "隠れマルコフモデル（HMM）とは：見えない「部屋の状態」を、見える「揺れ」から推定する方法", fontsize=14, va="top")
    fig.text(0.01, 0.135, "・部屋には、外から直接は見えない状態（空・少し人がいる・授業）があり、状態ごとに出やすい揺れの大きさが決まっている、と考える。\n"
             "・状態は急には変わらず、10 分ごとに決まった確率でだけ移る（マルコフ性）。授業の状態にいると、10 分後も授業の確率は "
             f"{A[2, 2]:.0%}。\n"
             "・1 週間すべて（10 分ごとに 1,008 個）の揺れから、状態ごとの揺れの大きさと移る確率を、データだけで決める（教師なし学習）。"
             "そのあと、各時刻にどの状態だったかを推定する。\n"
             "・1 回だけ大きく揺れた窓があっても、前後が「空」なら「空」のままと判断できる。時間の順番を使わない GMM より、授業のように続くものに強い。",
             fontsize=9.3, va="top", linespacing=1.55)
    save(fig, "fig_explain_hmm")


def main():
    pd.set_option("display.width", 220)
    plot_sd()
    plot_shift()
    Y, d, m, _ = window_ratios("cover")
    U, _ = decompose(Y, 1.0)
    margin_variants(U, d, m)
    plot_threshold(U, d, m)
    plot_hmm(U, d, m)


if __name__ == "__main__":
    main()

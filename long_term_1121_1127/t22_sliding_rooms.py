# -*- coding: utf-8 -*-
"""
Task 22: the classroom judgement of t15 again with OVERLAPPING windows (RSSI sheet only).

Up to t21 the 10-min SD was taken in clock-aligned windows that do not overlap (0:00-0:10, 0:10-0:20, ...).
Here the window is moved by one sample (36 s): at every sample, the SD of the 17 samples centred on it
(8 before, itself, 8 after; 576 s from the first to the last sample, i.e. the same ~10 min). At least 5 valid values.

Everything else as in t15:
  y = log2(SD floored at 0.3 dB / the link's median SD on weekend daytime 9-18 h), the same 164 links;
  per sample, y_link = u_a + u_b + r (ridge, lambda = 1) -> node term u of the classroom node (5251: 9, 5351: 13, 5451: 16).
  Period value = mean of u over the windows that lie completely inside the period core (1st period 9:10-10:30, ...).
  Evening reference = the same mean over every 80-min span inside 19:00-20:30 on 11/23-27; the span now starts every 36 s
  (19:00:00, 19:00:36, ..., 19:09:36: 17 spans a day, 85 in all) instead of every 10 min (2 a day, 10 in all).
  Threshold T from the evening spans: the highest ("max", as in t15), the mean, and mean + 2 SD.
  Label: <= T no class; up to 10 % above T unsure; more than 10 % above class.
Check with windows not used for the labels: break windows (centres inside the 10-min breaks), class before/after vs none.

Outputs: t22_sliding_rooms.csv (per room, day, period: value and label for each variant), logs via run_all.sh,
         fig_sliding_rooms.(pdf|png)
"""
import warnings
import mlfeat
from t15_rooms import *
from scipy.stats import mannwhitneyu
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

HALF = 8                      # 17-sample window: 8 before, the sample, 8 after
SPAN = HALF * 36              # seconds from the centre to the first / last sample
DOW = {"2026-11-23": "11/23（月）", "2026-11-24": "11/24（火）", "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）",
       "2026-11-27": "11/27（金）"}
COL = {"class": C2, "unsure": "#fde0cf", "none": "#e4e4e4"}
NAME = {"class": "授業あり", "unsure": "判定できない", "none": "授業なし"}


def sliding_terms(links):
    t, Xall = load_rssi()
    tt = pd.DatetimeIndex(t)
    S = mlfeat.roll(Xall[links], 2 * HALF + 1, 5).std().clip(lower=0.3)
    S.index = tt
    ref = category(tt) == "weekend_day"
    Y = np.log2(S / S[ref].median())
    U, _ = decompose(Y, 1.0)
    d = np.asarray(tt.strftime("%Y-%m-%d")); sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second)
    return U, d, sec


def inside(d, sec, day, a, b):
    """windows whose first and last sample lie in [a, b) (seconds of the day); stamp as set by mlfeat.ALIGN"""
    lo, hi = mlfeat.covered(sec, 2 * HALF + 1)
    return (d == day) & (lo >= a) & (hi < b)


def period_scores(U, d, sec):
    rows = []
    for day in CLASS_DAYS:
        for k, (a, b) in enumerate(TT_CORE, 1):
            msk = inside(d, sec, day, hm(a) * 60, hm(b) * 60)
            for room, n in ROOMS.items():
                rows.append({"room": room, "day": day, "period": k, "score": U[n][msk].mean(), "n_windows": int(msk.sum())})
    return pd.DataFrame(rows)


def evening_spans(U, d, sec, n):
    out = []
    for day in CLASS_DAYS:
        for s0 in range(19 * 3600, 19 * 3600 + 600, 36):
            out.append(U[n][inside(d, sec, day, s0, s0 + 80 * 60)].mean())
    return np.array(out)


def labels(score, thr):
    return np.where(score <= thr, "none", np.where(score <= thr + MARGIN, "unsure", "class"))


def thresholds(ev):
    return {"max": ev.max(), "mean": ev.mean(), "mean+2SD": ev.mean() + 2 * ev.std(ddof=1)}


def main():
    pd.set_option("display.width", 220)
    # --- non-overlapping (t15) for comparison
    Y, d10, m10, _ = window_ratios("cover")
    U10, _ = decompose(Y, 1.0)
    P10 = period_means(U10, d10, m10, CLASS_DAYS)
    # --- sliding by one sample
    U, d, sec = sliding_terms(list(Y.columns))
    P = period_scores(U, d, sec)
    print(f"links {Y.shape[1]}; sliding windows per period core: {P.n_windows.min()}-{P.n_windows.max()}")

    out = P[["room", "day", "period"]].copy()
    out["score_nonoverlap_x"] = 2 ** P10.score.values
    out["score_sliding_x"] = 2 ** P.score.values
    T = {}
    for room, n in ROOMS.items():
        ev10 = ref_blocks(U10, d10, m10, n, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
        ev = evening_spans(U, d, sec, n)
        s = out.room == room
        for kind, e, sc in (("nonoverlap", ev10, P10.score.values), ("sliding", ev, P.score.values)):
            for tn, thr in thresholds(e).items():
                T[(room, kind, tn)] = (2 ** thr, len(e), int((labels(e, thr) == "class").sum()), int((labels(e, thr) != "none").sum()))
                out.loc[s, f"{kind}|{tn}"] = labels(sc[s.values], thr)
    out.to_csv(os.path.join(HERE, "t22_sliding_rooms.csv"), index=False)

    print("\nthreshold T (times weekend daytime), number of evening spans, evening spans called class (not none) by their own threshold")
    for k, v in T.items():
        print(f"  {k[0]} {k[1]:10s} {k[2]:9s} T={v[0]:.3f}  1.1T={v[0] * 1.1:.3f}  spans={v[1]:3d}  class={v[2]}  not-none={v[3]}")

    print("\nlabels per room: class / unsure / none (25 periods each)")
    variants = [f"{k}|{t}" for t in ("max", "mean", "mean+2SD") for k in ("nonoverlap", "sliding")]
    for room in ROOMS:
        q = out[out.room == room]
        print(f"  {room}: " + "   ".join(f"{v} {(q[v] == 'class').sum()}/{(q[v] == 'unsure').sum()}/{(q[v] == 'none').sum()}" for v in variants))

    print("\nperiod value: sliding vs non-overlapping (times weekend daytime)")
    diff = out.score_sliding_x / out.score_nonoverlap_x - 1
    print(f"  relative difference: median {diff.median():+.3%}, range {diff.min():+.2%} .. {diff.max():+.2%}")

    print("\nperiods whose label differs between non-overlapping and sliding (same kind of threshold)")
    for tn in ("max", "mean"):
        ch = out[out[f"nonoverlap|{tn}"] != out[f"sliding|{tn}"]]
        print(f"  {tn}: {len(ch)} of 75")
        if len(ch):
            print(ch[["room", "day", "period", "score_nonoverlap_x", "score_sliding_x", f"nonoverlap|{tn}", f"sliding|{tn}"]].to_string(index=False))

    print("\nbreak check (windows not used for the labels; centres inside the 10-min break)")
    for v in ("sliding|max", "sliding|mean"):
        lab = out.set_index(["room", "day", "period"])[v]
        for room, n in ROOMS.items():
            a1, a0 = [], []
            for day in CLASS_DAYS:
                for t0, kp, kn in BREAKS:
                    msk = (d == day) & (sec >= hm(t0) * 60) & (sec < hm(t0) * 60 + 600)
                    before = lab[(room, day, kp)] if kp else "none"
                    after = lab[(room, day, kn)] if kn else "none"
                    val = U[n][msk].mean()
                    if "class" in (before, after):
                        a1.append(val)
                    elif before == "none" and after == "none":
                        a0.append(val)
            p = mannwhitneyu(a1, a0, alternative="greater").pvalue if a0 and a1 else float("nan")
            m0 = f"{2 ** np.median(a0):.2f}" if a0 else "-"
            print(f"  {v:13s} {room}: next to class {2 ** np.median(a1):.2f} (n={len(a1)})  no class either side {m0} (n={len(a0)})  p={p:.4f}")

    plot(U, d, sec, U10, d10, m10, out, T)


def plot(U, d, sec, U10, d10, m10, out, T):
    fig = plt.figure(figsize=(13.5, 11.2))
    gs = GridSpec(4, 1, figure=fig, height_ratios=[1.25, 1, 1, 1], hspace=0.62, left=0.13, right=0.985, top=0.865, bottom=0.08)
    # (a) the classroom node term on 11/24: sliding vs non-overlapping
    ax = fig.add_subplot(gs[0])
    day = "2026-11-24"
    ms = (d == day) & (sec >= 6 * 3600) & (sec < 22 * 3600)
    ax.plot(sec[ms] / 3600, 2 ** U[9][ms].values, color=C1, lw=0.6, label="1 個ずつずらした窓（36 秒ごと）")
    m1 = (d10 == day) & (m10 >= 360) & (m10 < 1320)
    ax.plot((m10[m1] + 5) / 60, 2 ** U10[9][m1].values, "o", color=INK, ms=3.2, label="重ねない窓（10 分ごと）")
    for k, (a, b) in enumerate(TT_CORE, 1):
        ax.axvspan(hm(a) / 60, hm(b) / 60, color="#fff1e6", lw=0, zorder=0)
    ax.axvspan(19, 20.5, color="#ececec", lw=0, zorder=0)
    ax.axhline(1, color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.set_xlim(6, 22); ax.set_xticks(range(6, 23, 2)); ax.set_xticklabels([f"{h}:00" for h in range(6, 23, 2)])
    ax.set_ylabel("土日の昼の何倍か")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.16))
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_title("(a) 教室 5251（ノード 9）の揺れ、11/24（火）。橙＝各時限の中ほど 80 分、灰＝夜の基準", loc="left", fontsize=10.5, pad=16)
    # (b)-(d) labels per room
    rows = [("nonoverlap|max", "重ねない・最大"), ("sliding|max", "1 個ずつ・最大"), ("nonoverlap|mean", "重ねない・平均"), ("sliding|mean", "1 個ずつ・平均")]
    for r_i, (room, n) in enumerate(ROOMS.items()):
        ax = fig.add_subplot(gs[r_i + 1])
        q = out[out.room == room]
        for j, (v, vname) in enumerate(rows):
            for i, dd in enumerate(CLASS_DAYS):
                for k in range(1, 6):
                    row = q[(q.day == dd) & (q.period == k)].iloc[0]
                    ax.add_patch(plt.Rectangle((i * 5.6 + k - 1, j), 0.94, 0.88, color=COL[row[v]]))
            cnt = q[v].value_counts()
            kind, tn = v.split("|")
            ax.text(28.1, j + 0.44, f"T＝{T[(room, kind, tn)][0]:.3f}　{cnt.get('class', 0)} / {cnt.get('unsure', 0)} / {cnt.get('none', 0)}",
                    va="center", fontsize=8.5)
        for i, dd in enumerate(CLASS_DAYS):
            ax.text(i * 5.6 + 2.45, -0.15, DOW[dd], ha="center", va="bottom", fontsize=8.5)
            for k in range(1, 6):
                ax.text(i * 5.6 + k - 0.53, 4.0, f"{k}", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.set_xlim(-0.2, 34); ax.set_ylim(4.1, -0.6)
        ax.set_yticks([j + 0.44 for j in range(4)]); ax.set_yticklabels([r[1] for r in rows], fontsize=9)
        ax.set_xticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"({'bcd'[r_i]}) 教室 {room}（ノード {n}）　右の数字：しきい値 T と、授業あり / 判定できない / 授業なし", loc="left", fontsize=10.5, pad=14)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("class", "unsure", "none")],
               labels=[NAME[k] for k in ("class", "unsure", "none")], loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.text(0.01, 0.985, "窓を 1 サンプル（36 秒）ずつずらした場合の、教室の授業の判定", fontsize=14, va="top")
    fig.text(0.01, 0.955, "「重ねない」＝これまでの 10 分の窓（0:00〜0:10、0:10〜0:20、…）。「1 個ずつ」＝各サンプルを中心とする 17 サンプル（約 10 分）の窓を 36 秒ずつずらす。"
             "\n「最大」「平均」＝平日の夜 19:00〜20:30 の 80 分の値（重ねない：10 個、1 個ずつ：85 個）の最大か平均をしきい値 T にした。幅はどれも T の 10 % 上まで。",
             fontsize=9, va="top", color=INK2)
    save(fig, "fig_sliding_rooms")


if __name__ == "__main__":
    main()

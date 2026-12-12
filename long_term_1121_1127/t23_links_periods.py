# -*- coding: utf-8 -*-
"""
Task 23: the threshold judgement for EVERY LINK separately (not only for three classrooms). RSSI sheet only.

For each directed link a->b (212 links):
  1) SD in a window moved by one sample (36 s): the 17 samples centred on each sample (>= 5 valid), floored at 0.3 dB.
  2) Ratio to the link's own weekend daytime (9-18 h) median SD:  y = log2(SD / median).
  3) Period value: mean of y over the windows that lie completely inside the period core (1st 9:10-10:30, 2nd 11:00-12:20,
     3rd 13:30-14:50, 4th 15:20-16:40, 5th 17:10-18:30); at least half of those windows must have a value.
  4) Evening reference of the link: the same mean over every 80-min span inside 19:00-20:30 on 11/23-27, the span starting
     every 36 s (17 a day, 85 in all). Threshold T = the highest of them ("max") or their mean ("mean").
  5) Label per period: value <= T -> no reaction; up to 10 % above T -> unsure; more than 10 % above T -> reaction
     ("the link moved more than on any weekday evening without class": people moving between / near the two nodes).
  Links whose SD exists in less than half of the weekend-daytime or weekday-daytime windows: "not enough data".
Check: the same rule applied to the period times of the weekend (11/21, 11/22), where there are no classes.
Extra variant "max_ev_we": T = the highest of the weekday-evening spans AND the weekend-daytime spans (both without class);
its weekend check is done leaving one weekend day out ("max_ev_we_loo": T from the evenings + the other weekend day).

Outputs: t23_links_periods.csv, t23_links_summary.csv, fig_links_count, fig_links_periods_max, fig_links_periods_mean,
         fig_links_3d_1124 (pdf|png)
"""
import warnings
import mlfeat
from t15_rooms import TT_CORE, MARGIN, hm, CLASS_DAYS
from t18_raw_table import ORDER, node_label
from t14_locations import NODE_INFO
from common import *
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

HALF, SPAN = 8, 8 * 36
DOW = {"2026-11-21": "11/21（土）", "2026-11-22": "11/22（日）", "2026-11-23": "11/23（月）", "2026-11-24": "11/24（火）",
       "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）", "2026-11-27": "11/27（金）"}
LAB = ["reaction", "unsure", "none", "nodata"]
NAME = {"reaction": "反応あり", "unsure": "判定できない", "none": "反応なし", "nodata": "データ不足"}
COL = {"reaction": C2, "unsure": "#fde0cf", "none": "#e4e4e4", "nodata": "#ffffff"}


def span_mean(Yv, d, sec, day, a, b):
    lo, hi = mlfeat.covered(sec, 2 * HALF + 1)
    msk = (d == day) & (lo >= a) & (hi < b)
    blk = Yv[msk]
    ok = np.isfinite(blk).mean(axis=0) >= 0.5
    return np.where(ok, np.nanmean(blk, axis=0), np.nan)


def label(v, thr):
    out = np.where(v <= thr, "none", np.where(v <= thr + MARGIN, "unsure", "reaction")).astype(object)
    out[~np.isfinite(v) | ~np.isfinite(thr)] = "nodata"
    return out


def compute():
    t, X = load_rssi()
    links = [f"{a}-{b}" for a in ORDER for b in ORDER if f"{a}-{b}" in X.columns]
    X = X[links]
    tt = pd.DatetimeIndex(t)
    S = mlfeat.roll(X, 2 * HALF + 1, 5).std().clip(lower=0.3)
    cat = category(tt)
    d = np.asarray(tt.strftime("%Y-%m-%d")); sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second)
    ref = cat == "weekend_day"
    wkd = np.isin(d, CLASS_DAYS) & (tt.hour >= 9) & (tt.hour < 18)
    usable = (S[ref].notna().mean() >= 0.5) & (S[wkd].notna().mean() >= 0.5)
    Y = np.log2(S / S[ref].median())
    Yv = Y.values
    # evening reference spans
    ev = np.array([span_mean(Yv, d, sec, day, s0, s0 + 4800) for day in CLASS_DAYS for s0 in range(19 * 3600, 19 * 3600 + 600, 36)])
    wesp = {day: np.array([span_mean(Yv, d, sec, day, s0, s0 + 4800) for s0 in range(9 * 3600, 18 * 3600 + 40 * 60 - 4800 + 1, 36)])
            for day in ("2026-11-21", "2026-11-22")}
    thr = {"max": np.nanmax(ev, axis=0), "mean": np.nanmean(ev, axis=0),
           "max_ev_we": np.nanmax(np.vstack([ev, wesp["2026-11-21"], wesp["2026-11-22"]]), axis=0)}
    # leave one weekend day out: threshold from the evenings + the other weekend day, tested on this weekend day
    thr_loo = {day: np.nanmax(np.vstack([ev, wesp[o]]), axis=0) for day, o in (("2026-11-21", "2026-11-22"), ("2026-11-22", "2026-11-21"))}
    ev_ok = np.isfinite(ev).sum(axis=0) >= 40
    for k in thr:
        thr[k] = np.where(usable.values & ev_ok, thr[k], np.nan)
    rows = []
    for day in ["2026-11-21", "2026-11-22"] + CLASS_DAYS:
        for k, (a, b) in enumerate(TT_CORE, 1):
            v = span_mean(Yv, d, sec, day, hm(a) * 60, hm(b) * 60)
            lm, la, lw = label(v, thr["max"]), label(v, thr["mean"]), label(v, thr["max_ev_we"])
            lo = label(v, np.where(usable.values & ev_ok, thr_loo[day], np.nan)) if day in thr_loo else lw
            for j, L in enumerate(links):
                rows.append({"link": L, "day": day, "period": k, "value_x": 2 ** v[j], "label_max": lm[j], "label_mean": la[j],
                             "label_max_ev_we": lw[j], "label_max_ev_we_loo": lo[j]})
    R = pd.DataFrame(rows)
    T = pd.DataFrame({"link": links, "usable": usable.values, "T_max_x": 2 ** thr["max"], "T_mean_x": 2 ** thr["mean"],
                      "T_max_ev_we_x": 2 ** thr["max_ev_we"],
                      "availability": X.notna().mean().values})
    # share of evening spans that the link's own threshold calls "reaction" (no class there)
    for k in ("max", "mean"):
        lab_ev = np.array([label(ev[i], thr[k]) for i in range(len(ev))])
        T[f"evening_reaction_share_{k}"] = (lab_ev == "reaction").mean(axis=0)
    return R, T, links


def summary(R, T, links):
    cls = R[R.day.isin(CLASS_DAYS)]; we = R[~R.day.isin(CLASS_DAYS)]
    S = T.copy()
    S["sender"] = [int(L.split("-")[0]) for L in links]; S["receiver"] = [int(L.split("-")[1]) for L in links]
    S["same_floor"] = [NODE_INFO[a][0] == NODE_INFO[b][0] for a, b in zip(S.sender, S.receiver)]
    for k in ("max", "mean", "max_ev_we", "max_ev_we_loo"):
        c = cls.groupby("link")[f"label_{k}"].value_counts().unstack(fill_value=0).reindex(links).fillna(0)
        w = we.groupby("link")[f"label_{k}"].value_counts().unstack(fill_value=0).reindex(links).fillna(0)
        col = lambda D, x: D[x].values.astype(int) if x in D.columns else np.zeros(len(D), int)
        S[f"class_days_reaction_{k}"] = col(c, "reaction")
        S[f"class_days_unsure_{k}"] = col(c, "unsure")
        S[f"weekend_reaction_{k}"] = col(w, "reaction")
    return S


def matrix(S, col):
    M = pd.DataFrame(np.nan, index=ORDER, columns=ORDER)
    for _, r in S.iterrows():
        M.loc[r.sender, r.receiver] = r[col] if r.usable else -1
    return M


def axes_labels(ax, fs=7.5, both=True):
    n = len(ORDER)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels([str(x) for x in ORDER], fontsize=fs)
    ax.set_yticklabels([node_label(x, short=True) for x in ORDER] if both else [str(x) for x in ORDER], fontsize=fs)
    for k in (5.5, 11.5):
        ax.axhline(k, color=INK, lw=1.0); ax.axvline(k, color=INK, lw=1.0)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)


def plot_count(S):
    fig, axes = plt.subplots(1, 3, figsize=(22, 8.4))
    cmap = LinearSegmentedColormap.from_list("c", ["#fff4ec", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"])
    for ax, k, title in zip(axes, ("max", "mean", "max_ev_we"), ("① しきい値＝夜の最大", "② しきい値＝夜の平均", "③ しきい値＝夜と土日の昼の最大")):
        M = matrix(S, f"class_days_reaction_{k}")
        A = M.values.astype(float)
        ax.imshow(np.where(A >= 0, A, np.nan), cmap=cmap, vmin=0, vmax=25, aspect="equal")
        for i in range(len(ORDER)):
            for j in range(len(ORDER)):
                v = A[i, j]
                if i == j:
                    ax.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#d8d8d8"))
                elif np.isnan(v):
                    continue
                elif v < 0:
                    ax.text(j, i, "×", ha="center", va="center", fontsize=6.5, color="#b0b0b0")
                else:
                    ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7, color="white" if v >= 14 else INK)
        axes_labels(ax, both=(k == "max"))
        kk = "max_ev_we_loo" if k == "max_ev_we" else k
        n_we = S[S.usable][f"weekend_reaction_{kk}"].sum(); n_cl = S[S.usable][f"class_days_reaction_{k}"].sum()
        note = "（土日は 1 日ずつ外して確かめ）" if k == "max_ev_we" else ""
        ax.set_title(f"{title}\n反応あり：授業の時限 {n_cl}／{S.usable.sum() * 25}（{n_cl / S.usable.sum() / 25:.0%}）、"
                     f"土日の同じ時刻 {n_we}／{S.usable.sum() * 10}（{n_we / S.usable.sum() / 10:.0%}）{note}", loc="left", fontsize=10.5)
        ax.set_xlabel("受け取るノード", fontsize=9)
    axes[0].set_ylabel("送るノード", fontsize=9)
    fig.text(0.01, 0.99, "リンクごとの判定：授業の時限（11/23〜27 の 25 時限）に、そのリンクが平日の夜より大きく揺れた回数", fontsize=14, va="top")
    fig.text(0.01, 0.945, "各リンクの揺れ（36 秒ずつずらした約 10 分の標準偏差、そのリンクの土日の昼の何倍か）を、時限の中ほど 80 分で平均し、"
             "そのリンクの平日の夜 19:00〜20:30 の値（85 個）の最大か平均（①②）、または夜と土日の昼の値の最大（③）と比べた。\n"
             "数字＝反応あり（しきい値の 10 % より上）の時限の数。× ＝データ不足（受信が少ない）。空白＝一度も受信しなかった組。太線は階の境目（上・左から 2、3、4 階）。",
             fontsize=9, va="top", color=INK2)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.82, bottom=0.06, wspace=0.04)
    save(fig, "fig_links_count")


def plot_periods(R, S, k):
    days = CLASS_DAYS
    fig = plt.figure(figsize=(15, 16))
    gs = GridSpec(5, 5, figure=fig, left=0.06, right=0.99, top=0.9, bottom=0.05, wspace=0.12, hspace=0.25)
    cmap = ListedColormap([COL[x] for x in LAB]); norm = BoundaryNorm(np.arange(5) - 0.5, 4)
    idx = {n: i for i, n in enumerate(ORDER)}
    for r_i, day in enumerate(days):
        for p in range(1, 6):
            ax = fig.add_subplot(gs[r_i, p - 1])
            A = np.full((18, 18), np.nan)
            q = R[(R.day == day) & (R.period == p)]
            for L, lab in zip(q.link, q[f"label_{k}"]):
                a, b = map(int, L.split("-"))
                A[idx[a], idx[b]] = LAB.index(lab)
            ax.imshow(np.ma.masked_invalid(A), cmap=cmap, norm=norm, aspect="equal")
            ax.imshow(np.where(np.eye(18) == 1, 1, np.nan), cmap=ListedColormap(["#bdbdbd"]), aspect="equal")
            for kk in (5.5, 11.5):
                ax.axhline(kk, color=INK, lw=0.6); ax.axvline(kk, color=INK, lw=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_color("#cccccc"); s_.set_linewidth(0.5)
            n_r = (q[f"label_{k}"] == "reaction").sum()
            ax.set_title(f"{p} 限　反応あり {n_r} 本", fontsize=9, loc="left", pad=3)
            if p == 1:
                ax.set_ylabel(DOW[day], fontsize=11)
    fig.legend(handles=[mpatches.Patch(facecolor=COL[x], edgecolor="#bbbbbb", label=NAME[x]) for x in LAB],
               loc="lower center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.005))
    tn = "最大" if k == "max" else "平均"
    fig.text(0.01, 0.985, f"時限ごと・リンクごとの判定（しきい値＝そのリンクの平日の夜の{tn}）", fontsize=15, va="top")
    fig.text(0.01, 0.958, "各マス＝18 × 18 の表（行＝送るノード、列＝受け取るノード。並びは 2 階 6, 9, 8, 4, 7, 3 → 3 階 18, 13, 11, 10, 22, 12 → "
             "4 階 17, 16, 15, 14, 24, 23、各階は西から東）。\n黒線は階の境目。左上の 6 × 6 が 2 階どうし、真ん中が 3 階どうし、右下が 4 階どうしのリンク。白＝データ不足か、受信しなかった組。",
             fontsize=9.5, va="top", color=INK2)
    save(fig, f"fig_links_periods_{k}")


def plot_3d(R, day="2026-11-24"):
    import t17_explain3d as E
    fig = plt.figure(figsize=(16, 4.3))
    panels = [(p, f"{p} 限（{a}〜{b}）") for p, (a, b) in enumerate(TT_CORE, 1)]
    W = 1 / 5
    for i, (p, title) in enumerate(panels):
        ax = fig.add_axes([i * W, 0.0, W, 0.8])
        E.building(ax, label_rooms=False, floor_labels="left" if i == 0 else None)
        q = R[(R.day == day) & (R.period == p)].set_index("link")["label_max"]
        pairs = {}
        for L, lab in q.items():
            a, b = map(int, L.split("-"))
            if NODE_INFO[a][0] != NODE_INFO[b][0]:
                continue
            key = tuple(sorted((a, b)))
            pairs.setdefault(key, []).append(lab)
        for (a, b), labs in pairs.items():
            nr = labs.count("reaction")
            if nr == 0:
                if all(x == "nodata" for x in labs):
                    continue
                E.link(ax, a, b, color="#c8c8c8", lw=0.7, zorder=5)
            else:
                E.link(ax, a, b, color=C2 if nr == 2 or len(labs) == 1 else "#f7a774", lw=3.0 if nr == 2 or len(labs) == 1 else 1.8,
                       zorder=6, solid_capstyle="round")
        for f in (2, 3, 4):
            E.draw_nodes(ax, f, s=55, fs=5.5)
        E.limits(ax, left=60 if i == 0 else 10, right=10)
        ax.set_anchor("N")
        ax.set_title(title, fontsize=11, loc="left")
    fig.text(0.01, 0.985, f"同じ階のノードどうしのリンクで「反応あり」となった線（{DOW[day]}、しきい値＝夜の最大）", fontsize=14, va="top")
    fig.text(0.01, 0.905, "濃い太線＝両方向（a→b と b→a）とも反応あり、または片方向しかないリンクで反応あり。薄い線＝片方向だけ反応あり。灰色の細線＝反応なし・判定できない。"
             "階をまたぐリンクは図に描いていない（表 fig_links_count にある）。", fontsize=9.5, va="top", color=INK2)
    save(fig, "fig_links_3d_1124")


def main():
    pd.set_option("display.width", 220)
    R, T, links = compute()
    S = summary(R, T, links)
    R.to_csv(os.path.join(HERE, "t23_links_periods.csv"), index=False)
    S.to_csv(os.path.join(HERE, "t23_links_summary.csv"), index=False)
    U = S[S.usable]
    print(f"links: {len(S)}; usable {len(U)} (same floor {U.same_floor.sum()}, cross floor {(~U.same_floor).sum()}); not enough data {len(S) - len(U)}")
    for k in ("max", "mean", "max_ev_we", "max_ev_we_loo"):
        c = U[f"class_days_reaction_{k}"]
        print(f"\n[{k}] class days (25 periods): links with >= 1 reaction {int((c > 0).sum())}, >= 13 {int((c >= 13).sum())}, all 25 {int((c == 25).sum())}; "
              f"total reactions {int(c.sum())} of {len(U) * 25}")
        print(f"  weekend (10 period times): reactions {int(U[f'weekend_reaction_{k}'].sum())} of {len(U) * 10}; "
              f"links with any weekend reaction {int((U[f'weekend_reaction_{k}'] > 0).sum())}")
        if k in ("max", "mean"):
            print(f"  evening spans called reaction by the link's own threshold: median share {U[f'evening_reaction_share_{k}'].median():.1%}, "
                  f"mean {U[f'evening_reaction_share_{k}'].mean():.1%}")
        per = R[R.day.isin(CLASS_DAYS) & R.link.isin(U.link)].groupby(["day", "period"])[f"label_{k}"].apply(lambda s: (s == "reaction").sum()).unstack()
        print("  reactions per period (links):\n" + per.to_string())
        print("  same floor: mean reactions per link %.1f; cross floor %.1f" % (U[U.same_floor][f"class_days_reaction_{k}"].mean(), U[~U.same_floor][f"class_days_reaction_{k}"].mean()))
        top = U.sort_values(f"class_days_reaction_{k}", ascending=False).head(15)
        print("  most reacting links:", ", ".join(f"{L}({int(v)})" for L, v in zip(top.link, top[f"class_days_reaction_{k}"])))
    plot_count(S)
    for k in ("max", "mean"):
        plot_periods(R, S, k)
    plot_3d(R)


if __name__ == "__main__":
    main()

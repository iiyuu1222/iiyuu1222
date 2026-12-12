# -*- coding: utf-8 -*-
"""
Task 19: Japanese versions of the result figures for the report (Overleaf), drawn from the saved results (no new analysis).

  fig_r_activity   day x time of the activity index (median 10-min SD over the 123 links)      from t1_windows.csv
  fig_r_presence   probability that people are in the building, per day and hour; arrival / departure (t10)
  fig_r_dbscan     which 10-min windows DBSCAN calls noise (variance features, without IF / with IF)   from t2_labels_knee.csv
  fig_r_rooms      class / unsure / no class per classroom, day and period: threshold rule (t15) and HMM (t16)
"""
from common import *
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
DAYS = WEEKEND + HOLIDAY + WEEKDAY
DAY_JA = {d: pd.Timestamp(d).strftime("%m/%d") + "（" + "月火水木金土日"[pd.Timestamp(d).dayofweek] + "）" for d in DAYS}
DAY_JA["2026-11-23"] = "11/23（月・祝）"
PERIODS = [("1", "09:00", "10:40"), ("2", "10:50", "12:30"), ("3", "13:20", "15:00"), ("4", "15:10", "16:50"), ("5", "17:00", "18:40")]


def hm(s):
    return int(s[:2]) * 60 + int(s[3:])


def period_marks(ax, y, fs=7.5):
    for k, a, b in PERIODS:
        for t in (a, b):
            ax.axvline(hm(t) / 60, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.text((hm(a) + hm(b)) / 120, y, f"{k}限", ha="center", va="bottom", fontsize=fs, color=INK2)


def day_grid(ax, M, cmap, norm):
    """M: DataFrame index = day, columns = minutes of the day (window start), values."""
    x = np.r_[M.columns.values, 1440] / 60
    ax.pcolormesh(x, np.arange(len(M) + 1), np.ma.masked_invalid(M.values), cmap=cmap, norm=norm, shading="flat")
    ax.set_ylim(len(M), 0); ax.set_xlim(0, 24)
    ax.set_yticks(np.arange(len(M)) + 0.5); ax.set_yticklabels([DAY_JA[d] for d in M.index])
    ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{h}時" for h in range(0, 25, 2)])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def plot_activity():
    W = pd.read_csv(os.path.join(HERE, "t1_windows.csv"), parse_dates=["window_start"])
    W["d"] = W.window_start.dt.strftime("%Y-%m-%d"); W["m"] = W.window_start.dt.hour * 60 + W.window_start.dt.minute
    M = W.pivot(index="d", columns="m", values="activity_median_sd_dB").loc[DAYS]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    norm = Normalize(0.42, 0.85)
    day_grid(ax, M, SEQ, norm)
    period_marks(ax, -0.15)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=SEQ), ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("揺らぎ [dB]", fontsize=9); cb.outline.set_visible(False)
    ax.set_title("日 × 時刻の揺らぎ（10 分ごと、123 本のリンクの標準偏差の中央値）", loc="left", fontsize=11, pad=16)
    fig.tight_layout()
    save(fig, "fig_r_activity")


def plot_presence():
    H = pd.read_csv(os.path.join(HERE, "t10_presence_hourly.csv"), index_col=0)
    Dd = pd.read_csv(os.path.join(HERE, "t10_presence_days.csv")).set_index("day")
    M = H.T.loc[DAYS]; M.columns = [int(h) * 60 for h in M.columns]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    cmap = LinearSegmentedColormap.from_list("p", ["#ffffff", "#fde0cf", "#f9b48d", "#f47230", "#c5510f"])
    norm = Normalize(0, 1)
    day_grid(ax, M, cmap, norm)
    period_marks(ax, -0.15)
    for i, d in enumerate(DAYS):
        for col, mk in (("arrival", "来"), ("departure", "帰")):
            v = Dd.loc[d, col]
            if isinstance(v, str):
                h = hm(v) / 60
                ax.plot([h, h], [i + 0.08, i + 0.92], color=INK, lw=1.6)
                ax.text(h + (-0.12 if mk == "来" else 0.12), i + 0.5, f"{mk} {v}", ha="right" if mk == "来" else "left", va="center", fontsize=8)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("人がいる確率", fontsize=9); cb.outline.set_visible(False)
    ax.set_title("建物に人がいる確率（1 時間ごとの平均。機械学習：ロジスティック回帰、その日を学習に使わずに推定）", loc="left", fontsize=11, pad=16)
    fig.tight_layout()
    save(fig, "fig_r_presence")


def plot_dbscan():
    L = pd.read_csv(os.path.join(HERE, "t2_labels_knee.csv"), parse_dates=["window_start"])
    L["d"] = L.window_start.dt.strftime("%Y-%m-%d"); L["m"] = L.window_start.dt.hour * 60 + L.window_start.dt.minute
    cmap = ListedColormap(["#e9eef5", C2]); norm = Normalize(0, 1)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2))
    for ax, (col, title) in zip(axes, [("noIF|var", "IF なし（分散だけの特徴量）"), ("IF_ffill|var", "IF あり（外れ値を前の値で置き換え、分散だけの特徴量）")]):
        M = (L.pivot(index="d", columns="m", values=col) == -1).astype(float).loc[DAYS]
        day_grid(ax, M, cmap, norm)
        period_marks(ax, -0.15)
        share = {c: float((L[L.category == c][col] == -1).mean()) for c in ("weekday_day", "weekend_day", "night")}
        ax.set_title(f"{title}：ノイズの割合 平日昼 {share['weekday_day']:.0%}、土日昼 {share['weekend_day']:.0%}、夜中 {share['night']:.0%}",
                     loc="left", fontsize=10.5, pad=16)
    fig.legend(handles=[mpatches.Patch(color=C2, label="ノイズ（どのクラスタにも入らない窓）"), mpatches.Patch(color="#e9eef5", label="クラスタ（静かな状態）")],
               loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("DBSCAN（10 分の窓、eps はひざ点）：どの窓がノイズになったか", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, "fig_r_dbscan")


def plot_rooms():
    U = pd.read_csv(os.path.join(HERE, "t16_rooms_unsup.csv"))
    days = HOLIDAY + WEEKDAY
    cols = {"class": C2, "unsure": "#fde0cf", "none": "#e4e4e4"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.4))
    for ax, (meth, title) in zip(axes, [("threshold (t15)", "しきい値の方法（平日の夜の最大と比べる）"), ("HMM k=3", "教師なし学習（隠れマルコフモデル、時間割もしきい値も使わない）")]):
        q = U[(U.method == meth) & U.day.isin(days)]
        for r, room in enumerate([5251, 5351, 5451]):
            for i, d in enumerate(days):
                for k in range(1, 6):
                    row = q[(q.room == room) & (q.day == d) & (q.period == k)].iloc[0]
                    x = i * 5.6 + (k - 1)
                    ax.add_patch(mpatches.Rectangle((x, r), 0.94, 0.9, color=cols[row.label]))
                    if meth.startswith("threshold"):
                        ax.text(x + 0.47, r + 0.45, f"{row.ratio:.2f}", ha="center", va="center", fontsize=6.6,
                                color="white" if row.label == "class" else INK)
        for i, d in enumerate(days):
            ax.text(i * 5.6 + 2.45, -0.15, DAY_JA[d], ha="center", va="bottom", fontsize=8.5)
            for k in range(1, 6):
                ax.text(i * 5.6 + k - 0.53, 2.95, f"{k}", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.set_xlim(-0.2, 5 * 5.6); ax.set_ylim(3.05, -0.55)
        ax.set_yticks([0.45, 1.45, 2.45]); ax.set_yticklabels(["5251（2 階）", "5351（3 階）", "5451（4 階）"])
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        c = q.groupby("room").label.value_counts().unstack(fill_value=0)
        ax.set_title(title + "　授業あり：" + "、".join(f"{r} {c.loc[r].get('class', 0)}" for r in (5251, 5351, 5451)) + "（各 25 時限）",
                     loc="left", fontsize=10, pad=14)
    fig.legend(handles=[mpatches.Patch(color=cols[k], label=v) for k, v in (("class", "授業あり"), ("unsure", "判定できない"), ("none", "授業なし"))],
               loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.5, 0.005, "数字：授業の中ほど 80 分の教室ノードの揺れ（土日の昼の何倍か）。下の小さな数字は時限。", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig_r_rooms")


if __name__ == "__main__":
    plot_activity()
    plot_presence()
    plot_dbscan()
    plot_rooms()

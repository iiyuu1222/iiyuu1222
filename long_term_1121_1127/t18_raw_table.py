# -*- coding: utf-8 -*-
"""
Task 18b: the raw RSSI data side by side - every directed link of the 18 nodes in one table, and in one figure.  RSSI sheet only.

  t18_raw_rssi.xlsx   (NOT committed: it holds the raw data; see .gitignore)
      説明              what each sheet holds
      ノード            the 18 nodes: floor, place (installation map), vertical column
      RSSI_36秒         the RSSI sheet as measured: 16,800 rows (36 s) x 212 links, grouped by sender, floors 2F -> 4F, west -> east
      RSSI_10分平均     mean per 10-min window (1,008 rows)
      揺らぎ_10分SD     SD (n-1) of the 16-17 samples in each 10-min window = the "fluctuation" of the report
      平均RSSI_18x18    sender x receiver: mean RSSI over the week (blank = never received)
      受信率_18x18      sender x receiver: share of the 16,800 samples with a value
      揺らぎ比_18x18    sender x receiver: median 10-min SD on weekday daytime / on weekend daytime
      リンク一覧        one row per link: floors, places, reception, mean / min / max RSSI, used in which analysis
  fig_raw_grid        18 x 18 small plots: the raw RSSI of every sender -> receiver over the week

Usage: python t18_raw_table.py [xlsx]  (output next to this script)
"""
from t14_locations import NODE_INFO, PLACES
from common import *
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

ORDER = [6, 9, 8, 4, 7, 3, 18, 13, 11, 10, 22, 12, 17, 16, 15, 14, 24, 23]      # 2F, 3F, 4F; west -> east
PLACE_SHORT = {"W": "西の階段", "CL": "教室", "C": "中央廊下", "NE": "北東廊下", "EV": "東の階段", "E": "東端"}
CL_NAME = {2: "5251", 3: "5351", 4: "5451"}
OUT = os.path.join(HERE, "t18_raw_rssi.xlsx")


def node_label(n, short=False):
    f, p = NODE_INFO[n][:2]
    name = (CL_NAME[f] if p == "CL" else PLACE_SHORT[p]) if short else (f"教室 {CL_NAME[f]} の中" if p == "CL" else PLACES[p][1])
    return f"{n}（{f}F {name}）"


def main():
    t, X = load_rssi()
    links = [f"{a}-{b}" for a in ORDER for b in ORDER if f"{a}-{b}" in X.columns]
    assert len(links) == X.shape[1] == 212
    X = X[links]
    mu, va, sd, cnt, _ = window_stats(t, X)
    cat_w = category(sd.index)
    ratio = sd[cat_w == "weekday_day"].median() / sd[cat_w == "weekend_day"].median()
    av = X.notna().mean()
    used123 = set(select_links(X)[0].columns)
    idx = sd.index; d = np.asarray(idx.strftime("%Y-%m-%d")); m = np.asarray(idx.hour * 60 + idx.minute)
    ref = cat_w == "weekend_day"; wkd = np.isin(d, HOLIDAY + WEEKDAY) & (m >= 540) & (m < 1080)
    used164 = set(sd.columns[((sd[ref].notna().mean() >= 0.5) & (sd[wkd].notna().mean() >= 0.5)).values])

    def head(L):
        a, b = node_pair(L)
        return f"{a}→{b}", f"{NODE_INFO[a][0]}F→{NODE_INFO[b][0]}F"

    def mat(vals):
        M = pd.DataFrame(np.nan, index=ORDER, columns=ORDER)
        for L, v in vals.items():
            a, b = node_pair(L); M.loc[a, b] = v
        return M

    import xlsxwriter
    wb = xlsxwriter.Workbook(OUT, {"nan_inf_to_errors": True, "strings_to_numbers": False})
    fb = wb.add_format({"bold": True}); fh = wb.add_format({"bold": True, "bg_color": "#eef3f9", "align": "center", "border": 1, "border_color": "#c2c2c2"})
    ft = wb.add_format({"num_format": "yyyy-mm-dd hh:mm:ss"}); f1 = wb.add_format({"num_format": "0.0"}); f2 = wb.add_format({"num_format": "0.00"})
    f3 = wb.add_format({"num_format": "0.000"}); fwrap = wb.add_format({"text_wrap": True, "valign": "top"})

    ws = wb.add_worksheet("説明")
    ws.set_column(0, 0, 20); ws.set_column(1, 1, 110)
    rows = [("このファイル", "5 号館の長期測定（2026-11-21〜27、36 秒ごと、18 台）の RSSI シートを、212 本のリンクすべて横に並べた表です。"
             "環境センサーのシートは使っていません。"),
            ("リンクの名前", "「6→9」＝ノード 6 が送り、ノード 9 が受け取った電波の強さ（RSSI、dBm）。"
             "列は送信ノードごとにまとめ、2 階 → 3 階 → 4 階、各階は西 → 東の順です（ノード シートの順）。空欄＝その 36 秒に届かなかった。"),
            ("RSSI_36秒", "測ったままの値（16,800 行 × 212 列）。行は時刻、列はリンク。2 行目は送信側と受信側の階。"),
            ("RSSI_10分平均", "時刻で区切った 10 分（16〜17 サンプル）ごとの平均。有効なサンプルが 5 個未満なら空欄。"),
            ("揺らぎ_10分SD", "同じ 10 分の中の標準偏差（n−1）。レポートの「揺らぎ」はこの値です。人が動くと大きくなります。"),
            ("平均RSSI_18x18", "行＝送信ノード、列＝受信ノード。1 週間の平均 RSSI。空欄＝一度も届かなかった組。"),
            ("受信率_18x18", "16,800 回のうち値があった割合。"),
            ("揺らぎ比_18x18", "10 分の揺らぎの中央値の比：平日の 9〜18 時（11/24〜27） ÷ 土日の 9〜18 時。1 より大きいほど平日に揺れる。"),
            ("リンク一覧", "リンクごとの階・場所・受信率・平均・最小・最大と、どの解析で使ったか（123 本＝値が 90 % 以上ある線、t1〜t13。"
             "164 本＝土日の昼と平日の昼にそれぞれ半分以上の窓がある線、t15〜t18）。")]
    for i, (k, v) in enumerate(rows):
        ws.write(i, 0, k, fb); ws.write(i, 1, v, fwrap)

    ws = wb.add_worksheet("ノード")
    for j, h in enumerate(["ノード", "階", "場所（設置図）", "縦の列（上下に並ぶ 3 台）"]):
        ws.write(0, j, h, fh)
    for i, n in enumerate(ORDER, 1):
        f, p = NODE_INFO[n][:2]
        ws.write_row(i, 0, [n, f, f"教室 {CL_NAME[f]} の中" if p == "CL" else PLACES[p][1], stack_of(n)])
    ws.set_column(0, 1, 8); ws.set_column(2, 2, 28); ws.set_column(3, 3, 22)

    def wide(name, times, D, fmt, tfmt):
        ws = wb.add_worksheet(name)
        ws.write(0, 0, "時刻", fh); ws.write(1, 0, "", fh)
        for j, L in enumerate(links, 1):
            h1, h2 = head(L); ws.write(0, j, h1, fh); ws.write(1, j, h2, fh)
        for i, tm in enumerate(times):
            ws.write_datetime(i + 2, 0, pd.Timestamp(tm).to_pydatetime(), tfmt)
        V = D.values
        for j in range(V.shape[1]):
            col = V[:, j]
            for i in np.flatnonzero(np.isfinite(col)):
                ws.write_number(i + 2, j + 1, float(col[i]), fmt) if fmt else ws.write_number(i + 2, j + 1, float(col[i]))
        ws.freeze_panes(2, 1); ws.set_column(0, 0, 19); ws.set_column(1, len(links), 7.5)

    wide("RSSI_36秒", t.values, X, None, ft)
    wide("RSSI_10分平均", sd.index, mu, f1, ft)
    wide("揺らぎ_10分SD", sd.index, sd, f2, ft)

    for name, M, fmt, colors in [("平均RSSI_18x18", mat(X.mean()), f1, ("#f8696b", "#ffeb84", "#63be7b")),
                                 ("受信率_18x18", mat(av), f3, ("#f8696b", "#ffeb84", "#63be7b")),
                                 ("揺らぎ比_18x18", mat(ratio), f2, ("#ffffff", "#9cc3f0", "#1757ac"))]:
        ws = wb.add_worksheet(name)
        ws.write(0, 0, "送信 ＼ 受信", fh)
        for j, n in enumerate(ORDER, 1):
            ws.write(0, j, node_label(n, short=True), fh)
            ws.write(j, 0, node_label(n, short=True), fh)
            for k, n2 in enumerate(ORDER, 1):
                v = M.loc[n, n2]
                if n == n2:
                    ws.write(j, k, "—")
                elif np.isfinite(v):
                    ws.write_number(j, k, float(v), fmt)
        ws.conditional_format(1, 1, len(ORDER), len(ORDER), {"type": "3_color_scale", "min_color": colors[0], "mid_color": colors[1],
                                                             "max_color": colors[2]})
        ws.freeze_panes(1, 1); ws.set_column(0, 0, 16); ws.set_column(1, len(ORDER), 11.5)

    ws = wb.add_worksheet("リンク一覧")
    hdr = ["リンク", "送信", "受信", "送信の階", "受信の階", "送信の場所", "受信の場所", "受信率", "平均 RSSI", "最小", "最大",
           "揺らぎ比（平日昼÷土日昼）", "123 本に入る", "164 本に入る"]
    for j, h in enumerate(hdr):
        ws.write(0, j, h, fh)
    for i, L in enumerate(links, 1):
        a, b = node_pair(L)
        r = [f"{a}→{b}", a, b, NODE_INFO[a][0], NODE_INFO[b][0], node_label(a), node_label(b), float(av[L])]
        ws.write_row(i, 0, r)
        for j, v in enumerate([X[L].mean(), X[L].min(), X[L].max(), ratio[L]], 8):
            if np.isfinite(v):
                ws.write_number(i, j, float(v), f2 if j == 11 else f1)
        ws.write(i, 12, "○" if L in used123 else ""); ws.write(i, 13, "○" if L in used164 else "")
    ws.freeze_panes(1, 1); ws.set_column(0, 4, 8); ws.set_column(5, 6, 30); ws.set_column(7, 13, 11)
    wb.close()
    print("written", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")
    print("links per floor pair:", pd.Series([head(L)[1] for L in links]).value_counts().to_dict())
    plot_grid(t, X, av)


def plot_grid(t, X, av):
    n = len(ORDER)
    fig = plt.figure(figsize=(19.5, 19.5))
    gs = GridSpec(n + 2, n + 2, figure=fig, left=0.085, right=0.995, bottom=0.03, top=0.895,
                  width_ratios=[1] * 6 + [0.12] + [1] * 6 + [0.12] + [1] * 6, height_ratios=[1] * 6 + [0.12] + [1] * 6 + [0.12] + [1] * 6,
                  wspace=0.06, hspace=0.06)
    pos = lambda i: i + i // 6                                       # skip the gap rows/columns between floors
    tt = pd.DatetimeIndex(t)
    xh = (tt - tt[0]).total_seconds().values / 3600
    wk_shade = [(0, 48)]                                            # 11/21 0:00 - 11/23 0:00 (weekend)
    floor_col = {2: C2, 3: C3, 4: C1}
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            ax = fig.add_subplot(gs[pos(i), pos(j)])
            ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_visible(True); s_.set_color("#d8d8d8"); s_.set_linewidth(0.5)
            L = f"{a}-{b}"
            if a == b:
                ax.set_facecolor("#f1f1f1")
                ax.text(0.5, 0.5, str(a), ha="center", va="center", fontsize=13, color=INK, transform=ax.transAxes)
                continue
            if L not in X.columns:
                ax.set_facecolor("#fafafa")
                ax.text(0.5, 0.5, "届かない", ha="center", va="center", fontsize=6, color="#b0b0b0", transform=ax.transAxes)
                continue
            y = X[L].values
            for s0, s1 in wk_shade:
                ax.axvspan(s0, s1, color="#eef3f9", lw=0, zorder=0)
            same = NODE_INFO[a][0] == NODE_INFO[b][0]
            ax.plot(xh, y, color=floor_col[NODE_INFO[a][0]] if same else "#7a7a7a", lw=0.25, rasterized=True)
            ax.set_xlim(0, 168)
            lo, hi = np.nanpercentile(y, [0.5, 99.5]); pad = max(1.5, 0.15 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)
            ax.text(0.03, 0.04, f"{np.nanmean(y):.0f}", fontsize=5.4, color=INK2, transform=ax.transAxes, va="bottom")
            if av[L] < 0.9:
                ax.text(0.97, 0.04, f"{av[L]:.0%}", fontsize=5.4, color=C2, transform=ax.transAxes, va="bottom", ha="right")
    for i, a in enumerate(ORDER):
        ax = fig.add_subplot(gs[pos(i), 0]); bb = ax.get_position(); ax.remove()
        fig.text(bb.x0 - 0.004, (bb.y0 + bb.y1) / 2, node_label(a, short=True), ha="right", va="center", fontsize=8.5)
        ax = fig.add_subplot(gs[0, pos(i)]); bb = ax.get_position(); ax.remove()
        fig.text((bb.x0 + bb.x1) / 2, bb.y1 + 0.004, node_label(a, short=True), ha="left", va="bottom", fontsize=8.5, rotation=40)
    fig.text(0.006, 0.985, "生データ：18 台のすべての組の RSSI（36 秒ごと、11/21〜27 の 1 週間）", fontsize=17, va="top")
    fig.text(0.006, 0.962, "行＝送るノード、列＝受け取るノード。各マスの横軸は 1 週間（左の薄い青＝土日）、縦軸は RSSI [dBm]（マスごとに範囲が違う）。"
             "左下の数字＝平均 RSSI、右下の橙の数字＝受信率（90 % 未満のとき）。\n色つきの線＝同じ階の組（橙 2 階、緑 3 階、青 4 階）、灰色＝階をまたぐ組。"
             "「届かない」＝1 週間に一度も受け取らなかった組。太い区切りは階の境目（上・左から 2 階、3 階、4 階）。", fontsize=10, va="top", color=INK2)
    save(fig, "fig_raw_grid")


if __name__ == "__main__":
    main()

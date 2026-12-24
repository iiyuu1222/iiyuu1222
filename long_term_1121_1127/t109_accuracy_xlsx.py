"""
t109: the accuracy tables of the answers every 36 s as an Excel workbook, plain tables to copy into slides or papers.
Raw input: t110 (missing = training median of the link), t95 (missing = last value received) and t96 (missing =
-105 dBm, missing left as NaN).
Threshold method: t108 (T from the weekends of the training weeks only), all four missing-value treatments.
Accuracy = correct answers / answers over the test windows (or samples) of the 12 rooms, in %.

Also whether the links between floors are needed (t112, and t74 per period for reference), and pattern ① per room (with the number of test answers and the share of class in the test week).

Output ml_data/正解率_36秒ごと.xlsx
"""
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ml_data", "正解率_36秒ごと.xlsx")
MODELS = [("logistic", "ロジスティック回帰"), ("tree", "決定木"), ("rf", "ランダムフォレスト"), ("xgb", "XGBoost"),
          ("lgbm", "LightGBM"), ("mlp", "全結合ネットワーク")]
PATS = ["①", "②", "③", "④", "⑤"]
FONT = "Arial"
thin = Side(style="thin", color="000000")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)


def read(name):
    return pd.read_csv(os.path.join(HERE, name), keep_default_na=False, na_values=[""])


def tables():
    t95 = read("t95_per_window.csv")
    t96 = read("t96_per_window_missing.csv")
    t108 = read("t108_T_train_weekends.csv")
    t110 = read("t110_raw_median.csv")
    raw = {"中央値で埋める": t110[t110.variant == "raw median"], "直前の値": t95[t95.variant == "raw sample"],
           "−105 dBm": t96[t96.variant == "raw -105"], "NaN": t96[t96.variant == "raw none"]}
    thr = {"受け取れた値だけ": t108[t108.variant == "received"], "直前の値": t108[t108.variant == "previous"],
           "−105 dBm": t108[t108.variant == "-105"], "NaN": t108[t108.variant == "nan"]}
    return raw, thr


NODE_ROOMS = {"5251", "5351", "5451"}


def class_share():
    """pattern ① test week: per room the number of answers (windows / samples whose period is class or no booking) and
    the share with a class, for the sliding windows and the raw samples"""
    import numpy as np
    import mlfeat
    import three_weeks as W
    import t70_room_all_links as T70
    import t95_per_window as T95
    mlfeat.ALIGN = "start"
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    data = T95.build(J, X, links)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    out = {}
    for kind in ("window slide 3", "raw sample"):
        meta = data[kind][0]
        pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
        tem = (meta.week == "w3").values
        out[kind] = {}
        for room in T70.ROOMS:
            y = Yp[room][pidx][tem]
            y = y[y >= 0]
            out[kind][str(room)] = (int(len(y)), round(100 * float((y == 1).mean()), 2) if len(y) else None)
    return out


def acc(z, model, pat):
    a = z[(z.model == model) & (z.pattern == pat)]
    return round(100 * a.right.sum() / a.n.sum(), 2) if len(a) else None


def put_table(ws, r0, c0, title, head, rows):
    ws.cell(r0, c0, title).font = Font(name=FONT, bold=True, size=11)
    for j, h in enumerate(head):
        c = ws.cell(r0 + 1, c0 + j, h)
        c.font, c.border = Font(name=FONT, size=11), BOX
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = ws.cell(r0 + 2 + i, c0 + j, "−" if v is None else v)
            c.font, c.border = Font(name=FONT, size=11), BOX
            if j:
                c.alignment = Alignment(horizontal="center")
                if isinstance(v, float):
                    c.number_format = "0.00"
    return r0 + 2 + len(rows) + 1


def main():
    raw, thr = tables()
    wb = Workbook()
    # sheet 1: pattern 1, as on the slide
    ws = wb.active
    ws.title = "①の表"
    r = put_table(ws, 1, 1, "生データ（148個）　第1・2週で学習 → 第3週でテスト　正解率 [%]", ["モデル"] + list(raw),
                  [[ja] + [acc(z, k, "①") for z in raw.values()] for k, ja in MODELS])
    r = put_table(ws, r + 1, 1, "閾値を用いた方法（3つの値，444個）　第1・2週で学習 → 第3週でテスト　正解率 [%]", ["モデル"] + list(thr),
                  [[ja] + [acc(z, k, "①") for z in thr.values()] for k, ja in MODELS])
    ws.cell(r + 1, 1, "列は欠損値の扱い方．−：NaN のまま扱えるのは木のモデルだけ．閾値 T は学習週の土日だけから決めた値．").font = Font(name=FONT, size=10)
    ws.cell(r + 2, 1, "中央値で埋める：欠けた値を学習データでのその成分の中央値で埋める．閾値を用いた方法の「受け取れた値だけ」も，計算できなかった成分を同じように埋めている．").font = Font(name=FONT, size=10)
    # sheets 2 and 3: all patterns
    for name, group in (("生データ_全パターン", raw), ("閾値_全パターン", thr)):
        ws = wb.create_sheet(name)
        r = 1
        for treat, z in group.items():
            r = put_table(ws, r, 1, f"{'生データ' if group is raw else '閾値を用いた方法'}　欠損値：{treat}　正解率 [%]",
                          ["モデル"] + PATS, [[ja] + [acc(z, k, p) for p in PATS] for k, ja in MODELS]) + 1
        ws.cell(r, 1, "−：その扱い方では使えないモデル．パターンは「学習とテストの組」のシート．").font = Font(name=FONT, size=10)
        if group is raw:
            ws.cell(r + 1, 1, "中央値で埋めるは①だけ計算した（②〜⑤は −）．").font = Font(name=FONT, size=10)
    # sheets: pattern ① per room
    share = class_share()
    for name, group, kind in (("①部屋ごと_生データ", raw, "raw sample"), ("①部屋ごと_閾値", thr, "window slide 3")):
        ws = wb.create_sheet(name)
        r = 1
        for treat, z in group.items():
            z1 = z[z.pattern == "①"]
            rooms = sorted(z1.room.astype(str).unique())
            rows = []
            for room in rooms:
                zr = z1[z1.room.astype(str) == room]
                n_, sh = share[kind][room]
                rows.append([room + ("＊" if room in NODE_ROOMS else ""), n_, sh] +
                            [round(100 * zr[zr.model == k].right.sum() / zr[zr.model == k].n.sum(), 2) if (zr.model == k).any() else None
                             for k, _ in MODELS])
            allz = [round(100 * z1[z1.model == k].right.sum() / z1[z1.model == k].n.sum(), 2) if (z1.model == k).any() else None for k, _ in MODELS]
            rows.append(["12部屋全体", sum(share[kind][x][0] for x in rooms), round(100 * sum(share[kind][x][0] * share[kind][x][1] / 100 for x in rooms) / sum(share[kind][x][0] for x in rooms), 2)] + allz)
            r = put_table(ws, r, 1, f"{'生データ' if group is raw else '閾値を用いた方法'}　欠損値：{treat}　①第1・2週→第3週　部屋ごとの正解率 [%]",
                          ["部屋", "テストの答えの数", "授業ありの割合 [%]"] + [ja for _, ja in MODELS], rows) + 1
        ws.cell(r, 1, "＊：ノードが部屋の中にある教室．授業ありの割合：テスト週の答えのうち授業ありの割合（いつも「なし」と答えたときの正解率は 100 − この値）．").font = Font(name=FONT, size=10)
        ws.column_dimensions["B"].width = 12
        ws.column_dimensions["C"].width = 12
        for col in "DEFGHI":
            ws.column_dimensions[col].width = 14
    # sheet: are the links between floors needed? (t112, pattern ①, threshold method, samples received)
    fl = read("t112_floors_36s.csv")
    fl["room"] = fl.room.astype(str)
    ws = wb.create_sheet("縦リンクの有無")
    SETS = [("all", "全部（148本）"), ("between floors", "階をまたぐリンクだけ（98本）"),
            ("same floor", "同じ階どうしだけ（50本）"), ("room floor", "部屋のある階のリンクだけ（平面）")]
    def a_(z):
        return round(100 * z.right.sum() / z.n.sum(), 2) if len(z) else None
    rows = [[ja] + [a_(fl[(fl.set == k) & (fl.model == m)]) for m in ("logistic", "mlp")] for k, ja in SETS]
    r = put_table(ws, 1, 1, "使うリンクを変えたときの正解率 [%]　閾値を用いた方法・受け取れた値だけ　①第1・2週→第3週",
                  ["使うリンク", "ロジスティック回帰", "全結合ネットワーク"], rows) + 1
    for m, mja in (("logistic", "ロジスティック回帰"), ("mlp", "全結合ネットワーク")):
        sets = [(k, ja) for k, ja in SETS if (fl[(fl.set == k)].model == m).any()]
        rows = []
        for room in sorted(fl.room.unique()):
            rows.append([room + ("＊" if room in NODE_ROOMS else "")] +
                        [a_(fl[(fl.set == k) & (fl.model == m) & (fl.room == room)]) for k, _ in sets])
        rows.append(["12部屋全体"] + [a_(fl[(fl.set == k) & (fl.model == m)]) for k, _ in sets])
        r = put_table(ws, r, 1, f"部屋ごとの正解率 [%]　{mja}", ["部屋"] + [ja for _, ja in sets], rows) + 1
    ref = pd.read_csv(os.path.join(HERE, "ml_data", "パターン別_立体の効果.csv"), encoding="utf-8-sig")
    cols = [c for c in ref.columns if c.endswith("正解率(%)")]
    rows = [[x.lab] + [round(float(getattr(x, "_" + str(i + 2)) if False else ref.loc[x.Index, c]), 2) for i, c in enumerate(cols)] for x in ref.itertuples()]
    r = put_table(ws, r, 1, "参考：時限ごとの判定（時限の開始30分の時点，ロジスティック回帰，12部屋）の正解率 [%]",
                  ["使うリンク"] + [c.replace(" 正解率(%)", "") for c in cols], rows) + 1
    ws.cell(r, 1, "階をまたぐリンク：2つのノードが別の階にあるリンク．＊：ノードが部屋の中にある教室．全結合ネットワークは12部屋を1つで学習するため，部屋ごとに使うリンクが変わる「部屋のある階だけ」は計算していない．").font = Font(name=FONT, size=10)
    ws.cell(r + 1, 1, "出典：t112_floors_36s.csv（36秒ごと），t74_floors_scores.csv（時限ごと）").font = Font(name=FONT, size=10)
    ws.column_dimensions["A"].width = 30
    for col in "BCDEF":
        ws.column_dimensions[col].width = 20
    # sheet 4: patterns
    ws = wb.create_sheet("学習とテストの組")
    put_table(ws, 1, 1, "学習とテストの組", ["パターン", "学習", "テスト", "閾値 T に使った土日"],
              [["①", "第1・2週", "第3週", "11/21, 22, 28, 29"], ["②", "第1・3週", "第2週", "11/21, 22, 12/5, 6"],
               ["③", "第2・3週", "第1週", "11/28, 29, 12/5, 6"], ["④", "第1週", "第2週", "11/21, 22"],
               ["⑤", "第1週", "第3週", "11/21, 22"]])
    ws.cell(9, 1, "36秒ごとに12部屋それぞれの授業の有無を判定．正解率は12部屋のテストの答え全体で計算．").font = Font(name=FONT, size=10)
    ws.cell(10, 1, "出典：t110_raw_median.csv，t95_per_window.csv，t96_per_window_missing.csv（生データ），t108_T_train_weekends.csv（閾値を用いた方法）").font = Font(name=FONT, size=10)
    for w in wb.worksheets:
        w.column_dimensions["A"].width = 22
        for col in "BCDEFG":
            w.column_dimensions[col].width = 14 if w.title != "学習とテストの組" else 18
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()

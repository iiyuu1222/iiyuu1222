"""
t94: every result of the 0/1 room answer shown per training/test pattern, never pooled over patterns.
  ① train weeks 1+2 -> test week 3   ② 1+3 -> 2   ③ 2+3 -> 1   (two weeks to train)
  ④ week 1 -> week 2                 ⑤ 1 -> 3                   (one week to train)
For each pattern: 0/1 accuracy over the scored room-periods of the test week, and the within-period AUC (mean over
the rooms whose test week has both classes). Reads the result tables of t74, t81, t82, t83, t86, t87, t88, t90, t92, t95, t96
and writes LaTeX tables for docs/14_ml_data.tex and one CSV per table (also added to ml_data/ml_dataset.xlsx by t89).

Output docs/14_tables.tex, ml_data/パターン別_*.csv, t94_per_pattern_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70

H = W.HERE
N = W.Notes(os.path.join(H, "t94_per_pattern_numbers.txt"))
PATS = [("w1+w2", "w3"), ("w1+w3", "w2"), ("w2+w3", "w1"), ("w1", "w2"), ("w1", "w3")]
PAT_JA = {("w1+w2", "w3"): "①第1・2週→第3週", ("w1+w3", "w2"): "②第1・3週→第2週", ("w2+w3", "w1"): "③第2・3週→第1週",
          ("w1", "w2"): "④第1週→第2週", ("w1", "w3"): "⑤第1週→第3週"}
MODEL_JA = {"usual": "電波なし", "logistic": "ロジスティック回帰", "tree": "決定木", "rf": "ランダムフォレスト",
            "xgb": "XGBoost", "lgbm": "LightGBM", "svm": "SVM", "mlp": "DL：全結合（MLP）", "cnn": "DL：1次元CNN", "gru": "DL：GRU"}
ORDER = list(MODEL_JA)
NODE = T70.NODE_ROOMS


def cell(z):
    if not len(z) or z.n.sum() == 0:
        return np.nan, np.nan
    return 100 * z.right.sum() / z.n.sum(), z.within_auc.mean()


def per_pattern(D, keys):
    """D has train, test, n, right, within_auc and the key columns; returns rows key..., pattern -> (acc, auc)"""
    out = []
    for kv, g in D.groupby(keys, sort=False):
        kv = kv if isinstance(kv, tuple) else (kv,)
        r = dict(zip(keys, kv))
        for p in PATS:
            a, u = cell(g[(g.train == p[0]) & (g.test == p[1])])
            r[f"{PAT_JA[p]} 正解率(%)"] = None if np.isnan(a) else round(a, 2)
            r[f"{PAT_JA[p]} AUC"] = None if np.isnan(u) else round(u, 3)
        out.append(r)
    return pd.DataFrame(out)


def fmt(a, u, show_auc=True):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return "—"
    s = f"{a:.2f}"
    if show_auc and u is not None and not (isinstance(u, float) and np.isnan(u)) and abs(u - 0.5) > 1e-9:
        s += f"（{u:.3f}）"
    return s


def latex(T, label_cols, caption, label_names=None, bold_best=False, label=None):
    label_names = label_names or label_cols
    head = " & ".join(label_names) + " & " + " & ".join(PAT_JA[p][:1] for p in PATS) + r" \\"
    lines = [r"\begin{table}[H]", r"  \centering", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{" + "l" * len(label_cols) + "r" * len(PATS) + "}", r"    \toprule",
             "    " + head, r"    \midrule"]
    prev = None
    for _, r in T.iterrows():
        labs = [str(r[c]) for c in label_cols]
        if prev is not None and len(label_cols) > 1 and labs[0] != prev:
            lines.append(r"    \midrule")
        shown = labs[:]
        if len(label_cols) > 1 and labs[0] == prev:
            shown[0] = ""
        prev = labs[0]
        vals = [fmt(r[f"{PAT_JA[p]} 正解率(%)"], r[f"{PAT_JA[p]} AUC"]) for p in PATS]
        lines.append("    " + " & ".join(shown) + " & " + " & ".join(vals) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"  \caption{" + caption + "}" + (r"\label{" + label + "}" if label else ""), r"\end{table}"]
    return "\n".join(lines).replace("%", r"\%")


def models_table(D, extra_keys, model_list=None):
    model_list = model_list or ORDER
    D = D[D.model.isin(model_list)].copy()
    D["model_ja"] = D.model.map(MODEL_JA)
    D["_o"] = D.model.map({m: i for i, m in enumerate(ORDER)})
    D = D.sort_values((["_f"] if "_f" in D.columns else extra_keys) + ["_o"])
    return per_pattern(D, extra_keys + ["model_ja"])


def main():
    tabs, tex = {}, [r"% made by t94_per_pattern.py: every result per training/test pattern (not pooled)",
                     r"\newcommand{\PatternLegend}{パターン：①学習 第1・2週→テスト 第3週，②第1・3週→第2週，③第2・3週→第1週（2週で学習），"
                     r"④第1週→第2週，⑤第1週→第3週（1週で学習）．数字は正解率（\%），かっこは同じ時限どうしのAUC．}"]
    # baseline per pattern (no radio), 12 rooms / node rooms / other rooms
    B = pd.read_csv(os.path.join(H, "t86_processed.csv"), dtype={"room": str})
    rows = []
    for grp, m in (("12部屋", B.room.notna()), ("ノードのある3部屋", B.room.isin(NODE)), ("ほかの9部屋", ~B.room.isin(NODE))):
        z = B[m & (B.model == "usual")].assign(grp=grp)
        rows.append(z)
    T = per_pattern(pd.concat(rows), ["grp"])
    tabs["電波なし"] = T
    tex.append(r"\newcommand{\TabBaseline}{" + latex(T, ["grp"], "電波なし（学習の週でその部屋・その時限に授業が多かったかだけで答える）の正解率．", ["部屋"]) + "}")
    # 1. raw, 10 min before + period, three fills (t82)
    Q = pd.read_csv(os.path.join(H, "t82_raw_missing.csv"), dtype={"room": str})
    Q["fill_ja"] = Q.fill.map({"-105": "−105 dBm", "previous": "直前の値", "none": "NaN"})
    Q = Q[Q.model != "usual"]
    Q["_f"] = Q.fill.map({"-105": 0, "previous": 1, "none": 2})
    Q = Q.sort_values("_f")
    T = models_table(Q, ["fill_ja"])
    tabs["生データの欠損（10分前＋時限）"] = T
    tex.append(r"\newcommand{\TabRawMissing}{" + latex(T, ["fill_ja", "model_ja"], "生データ（時限の10分前〜時限の終わり）の欠損の扱い3通り，12部屋．NaNは木のモデルだけ．", ["欠損", "モデル"], label="tab:raw") + "}")
    # 1b. raw, period only (t91 + t92) if complete
    p92 = os.path.join(H, "t92_raw_period_missing.csv")
    if os.path.exists(p92):
        Q2 = pd.read_csv(p92, dtype={"room": str})
        if set(Q2.fill.unique()) >= {"-105", "previous", "none"}:
            Q2 = Q2[Q2.model != "usual"].copy()
            Q2["fill_ja"] = Q2.fill.map({"-105": "−105 dBm", "previous": "直前の値", "none": "NaN"})
            Q2["_f"] = Q2.fill.map({"-105": 0, "previous": 1, "none": 2})
            Q2 = Q2.sort_values("_f")
            T = models_table(Q2, ["fill_ja"])
            tabs["生データの欠損（時限の中だけ）"] = T
            tex.append(r"\newcommand{\TabRawPeriodMissing}{" + latex(T, ["fill_ja", "model_ja"], "生データ（時限の中だけ，10分前なし）の欠損の扱い3通り，12部屋．", ["欠損", "モデル"], label="tab:rawp") + "}")
        else:
            tex.append(r"\newcommand{\TabRawPeriodMissing}{\begin{table}[H]\centering 生データ（時限の中だけ）の欠損の扱い3通りは計算中．\caption{（計算中）}\label{tab:rawp}\end{table}}")
    # 2. processed, four ways (t90)
    E = pd.read_csv(os.path.join(H, "t90_processed_missing.csv"), dtype={"room": str, "fill": str}, keep_default_na=False, na_values=[""])
    E = E[E.model != "usual"].copy()
    E["fill_ja"] = E.fill.map({"current": "①今の形", "previous": "②直前の値", "-105": "③−105 dBm", "nan": "④NaN"})
    E["_f"] = E.fill.map({"current": 0, "previous": 1, "-105": 2, "nan": 3})
    E = E.sort_values("_f")
    T = models_table(E, ["fill_ja"])
    tabs["加工データの欠損"] = T
    tex.append(r"\newcommand{\TabProcMissing}{" + latex(T, ["fill_ja", "model_ja"], "加工したデータの欠損の扱い4通り，12部屋．①今の形＝サンプルを埋めずに揺れを計算し，時限まるごと空は学習週の中央値．②③はサンプルを埋めてから計算（Tも作り直す）．④NaNは木のモデルだけ．", ["欠損", "モデル"], label="tab:proc") + "}")
    # 3. raw vs processed, by room group, main models (t86 + t82 previous)
    P = pd.read_csv(os.path.join(H, "t86_processed.csv"), dtype={"room": str}).assign(kind="加工したデータ")
    Rp = pd.read_csv(os.path.join(H, "t82_raw_missing.csv"), dtype={"room": str})
    Rp = Rp[Rp.fill == "previous"].assign(kind="生データ（直前の値）")
    rows = []
    for D in (Rp, P):
        for grp, m in (("ノードのある3部屋", D.room.isin(NODE)), ("ほかの9部屋", ~D.room.isin(NODE))):
            rows.append(D[m & D.model.isin(["logistic", "rf", "mlp"])].assign(grp=grp))
    D = pd.concat(rows)
    D["label"] = D.kind + "・" + D.model.map(MODEL_JA)
    T = per_pattern(D, ["grp", "label"])
    tabs["生データと加工（部屋の種類別）"] = T
    tex.append(r"\newcommand{\TabRawProcRooms}{" + latex(T, ["grp", "label"], "部屋の種類別：生データ（直前の値）と加工したデータ．", ["部屋", "入力・モデル"]) + "}")
    # 4. three values (t87), logistic, by room group
    A = pd.read_csv(os.path.join(H, "t87_feature_ablation.csv"), dtype={"room": str})
    ja = {"sd": "揺れ", "lev": "強さの変化", "brk": "休み時間の揺れ"}
    A = A[A.model == "logistic"].copy()
    A["sub_ja"] = A.subset.map(lambda s: "＋".join(ja[x] for x in s.split("+")))
    order = ["sd", "lev", "brk", "sd+lev", "sd+brk", "lev+brk", "sd+lev+brk"]
    rows = []
    for grp, m in (("12部屋", A.room.notna()), ("ノードのある3部屋", A.room.isin(NODE)), ("ほかの9部屋", ~A.room.isin(NODE))):
        z = A[m].assign(grp=grp)
        z["_o"] = z.subset.map({s: i for i, s in enumerate(order)})
        rows.append(z.sort_values("_o"))
    T = per_pattern(pd.concat(rows), ["grp", "sub_ja"])
    tabs["3つの値"] = T
    tex.append(r"\newcommand{\TabThree}{" + latex(T, ["grp", "sub_ja"], "加工した3つの値の組み合わせ（ロジスティック回帰）．", ["部屋", "使う値"]) + "}")
    # 5. window length (t88), logistic, all three values
    Bw = pd.read_csv(os.path.join(H, "t88_sd_window.csv"), dtype={"room": str})
    Bw = Bw[(Bw.model == "logistic") & (Bw["values"] == "all three")].copy()
    Bw["win"] = Bw.L.map(lambda L: f"{(L - 1) * 36 / 60:.1f}分（{L}）")
    Bw = Bw.sort_values("L")
    T = per_pattern(Bw, ["win"])
    tabs["揺れの窓の長さ"] = T
    tex.append(r"\newcommand{\TabWindow}{" + latex(T, ["win"], "揺れの窓の長さ（ロジスティック回帰，3つの値，12部屋）．9.6分（17）がこれまで．", ["窓（サンプル）"]) + "}")
    # 6. future and T (t81), logistic
    C = pd.read_csv(os.path.join(H, "t81_no_future.csv"), dtype={"room": str})
    way = {"earlier": "後の休み時間も使う（未来あり）", "past 100 allT": "時限の終わり，Tは3週の土日（いまの形）",
           "past 100 trainT": "時限の終わり，Tは学習の週の土日", "past 100": "時限の終わり，Tは各週の土日",
           "past 30": "開始30分，Tは各週の土日", "past 10": "開始10分，Tは各週の土日"}
    C = C[C.model == "logistic"].copy()
    C["way_ja"] = C.way.map(way)
    C["_o"] = C.way.map({w: i for i, w in enumerate(way)})
    C = C.sort_values("_o")
    T = per_pattern(C, ["way_ja"])
    tabs["未来と閾値"] = T
    tex.append(r"\newcommand{\TabFuture}{" + latex(T, ["way_ja"], "同じ日の未来・閾値Tの作り方（ロジスティック回帰，12部屋）．", ["やり方"]) + "}")
    # 7. inverse (t83)
    I = pd.read_csv(os.path.join(H, "t83_inverse.csv"), dtype={"room": str})
    mja = {"usual": "電波なし", "direct": "部屋ごとのロジスティック回帰", "inverse flat": "逆問題（電波だけ）", "inverse prior": "逆問題＋時限の傾向"}
    rows = []
    for (k, tr, te, room), g in I.groupby(["method", "train", "test", "room"]):
        rows.append(dict(method=k, train=tr, test=te, room=room, n=len(g), right=int(((g.prob >= 0.5).astype(int) == g.truth).sum()),
                         within_auc=T70.within(g.truth.values, g.prob.values, g.period.values) if g.truth.nunique() == 2 else np.nan))
    I2 = pd.DataFrame(rows)
    rows = []
    for grp, m in (("12部屋", I2.room.notna()), ("ノードのある3部屋", I2.room.isin(NODE)), ("ほかの9部屋", ~I2.room.isin(NODE))):
        z = I2[m].assign(grp=grp)
        z["meth"] = z.method.map(mja)
        z["_o"] = z.method.map({w: i for i, w in enumerate(mja)})
        rows.append(z.sort_values("_o"))
    T = per_pattern(pd.concat(rows), ["grp", "meth"])
    tabs["逆問題"] = T
    tex.append(r"\newcommand{\TabInverse}{" + latex(T, ["grp", "meth"], "逆問題（揺れと休み時間の揺れ）．", ["部屋", "方法"]) + "}")
    # 8. floors (t74), 30 min, logistic
    Fl = pd.read_csv(os.path.join(H, "t74_floors_scores.csv"), dtype={"room": str})
    Fl = Fl[Fl.when == "30 min"].copy()
    sja = {"room floor": "部屋の階のリンクだけ", "same floor": "同じ階どうしだけ", "between floors": "階をまたぐリンクだけ", "all": "全部（148本）"}
    rows = []
    for s_, g in Fl.groupby("set"):
        rows.append(g.assign(lab=sja[s_], within_auc=np.nan, _o=list(sja).index(s_)))
    z = Fl[Fl.set == "all"].assign(lab="電波なし", right=lambda d: d.usual, within_auc=np.nan, _o=-1)
    rows.append(z)
    T = per_pattern(pd.concat(rows).sort_values("_o"), ["lab"])
    tabs["立体の効果"] = T
    tex.append(r"\newcommand{\TabFloors}{" + latex(T, ["lab"], "使うリンクの範囲（開始30分の時点，ロジスティック回帰，12部屋，正解率だけ）．", ["リンク"]) + "}")
    # 9. answers per window / per sample, not summarised (t95)
    p95 = os.path.join(H, "t95_per_window.csv")
    if os.path.exists(p95):
        P5 = pd.read_csv(p95, dtype={"room": str})
        vja = {"window slide 3": "窓・3つの値", "window slide 2": "窓・2つの値", "window 10min 3": "重ねない窓・3つの値",
               "window 10min 2": "重ねない窓・2つの値", "raw sample": "生データ"}
        P5["var_ja"] = P5.variant.map(vja)
        P5["_f"] = P5.variant.map({v: i for i, v in enumerate(vja)})
        P5 = P5[P5.model != "tree"]
        T = models_table(P5, ["var_ja"], model_list=["usual", "logistic", "rf", "xgb", "lgbm", "mlp"])
        tabs["36秒ごとの判定"] = T
        tex.append(r"\newcommand{\TabPerWindow}{" + latex(T, ["var_ja", "model_ja"], "まとめずに36秒ごとに1つ答えたときの正解率（12部屋）．窓は10分の窓を36秒ずつずらす．重ねない窓は10分ごとに1つ．生データは36秒の1サンプル（148次元）．", ["入力", "モデル"], label="tab:perwin") + "}")
    # 10. answers every 36 s with the missing-value variants (t95 + t96)
    p96 = os.path.join(H, "t96_per_window_missing.csv")
    if os.path.exists(p95) and os.path.exists(p96):
        P6 = pd.read_csv(p96, dtype={"room": str})
        done = P6.groupby("variant").pattern.nunique()
        want = ["raw -105", "raw none", "window previous", "window -105", "window nan"]
        if all(done.get(v, 0) == 5 for v in want):
            P5 = pd.read_csv(p95, dtype={"room": str})
            P5 = P5[P5.variant.isin(["raw sample", "window slide 3"])].copy()
            P5["variant"] = P5.variant.map({"raw sample": "raw previous", "window slide 3": "window current"})
            A = pd.concat([P5, P6], ignore_index=True)
            A = A[A.model != "usual"]
            for kind, fills, lab, cap in (
                    ("raw", {"raw -105": "−105 dBm", "raw previous": "直前の値", "raw none": "NaN"}, "tab:perwin_raw",
                     "36秒ごとに答えたとき，生データ（1サンプル148次元）の欠損の扱い3通り，12部屋．NaNは木のモデルだけ．"),
                    ("window", {"window current": "①今の形", "window previous": "②直前の値", "window -105": "③−105 dBm",
                                "window nan": "④NaN"}, "tab:perwin_proc",
                     "36秒ごとに答えたとき，加工したデータ（36秒ずつずらした10分の窓，3つの値）の欠損の扱い4通り，12部屋．①サンプルを埋めずに揺れを計算し，求まらない窓は学習週の中央値．②③はサンプルを埋めてから計算（Tも作り直す）．④NaNは木のモデルだけ．")):
                Z = A[A.variant.isin(fills)].copy()
                Z["fill_ja"] = Z.variant.map(fills)
                Z["_f"] = Z.variant.map({v: i for i, v in enumerate(fills)})
                T = models_table(Z, ["fill_ja"], model_list=["logistic", "tree", "rf", "xgb", "lgbm", "mlp"])
                name = "36秒ごと_生データの欠損" if kind == "raw" else "36秒ごと_加工データの欠損"
                tabs[name] = T
                macro = r"\TabPerWindowRawMissing" if kind == "raw" else r"\TabPerWindowProcMissing"
                tex.append(r"\newcommand{" + macro + "}{" + latex(T, ["fill_ja", "model_ja"], cap, ["欠損", "モデル"], label=lab) + "}")
    open(os.path.join(H, "docs", "14_tables.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    os.makedirs(os.path.join(H, "ml_data"), exist_ok=True)
    for name, T in tabs.items():
        T.to_csv(os.path.join(H, "ml_data", f"パターン別_{name}.csv"), index=False, encoding="utf-8-sig")
        N(f"{name}: {len(T)} rows")
    N.save()


if __name__ == "__main__":
    main()

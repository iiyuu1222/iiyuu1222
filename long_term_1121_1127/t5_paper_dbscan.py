# -*- coding: utf-8 -*-
"""
Task 5: DBSCAN with the method of the IEICE paper (Iida et al., "Device-free Crowded Area Estimation in Indoor
Environments Using LPWA-based RSSI and Machine Learning"), applied to the long-term measurement. RSSI only.

Paper definitions used here (Sections 3.2, 3.3, 5.2, 5.3.1):
  Eq. (1)  a missing RSSI takes the value of the preceding time slot of the same link (here: 36-s slots;
           a link that is missing from the very first slot takes its first value).
  Eq. (2)  window = w consecutive time slots {p_t, ..., p_{t+w-1}}, sliding step delta = 1 slot.
  Eq. (3)  d = sum over the window of |p - minimum of the link INSIDE the window|  (= w * (mean - window minimum)).
  Eqs. (4)-(6)  mean, variance (np.var, divided by w) and d, each standardized per column over all windows.
  z(1) = (mean, variance) of every link, z(2) = (mean, variance, d). With the 123 links used here
         (present in >= 90 % of the slots, as in t1-t4) z(1) has 246 and z(2) 369 dimensions (40-D / 60-D in the paper).
  IF       IsolationForest(contamination=0.05, random_state=42) on the 36-s slots (123 RSSI values after Eq. (1)), fitted on
           the whole data set; every outlying slot takes the 123 values of the preceding non-outlying slot (the first slots,
           if outlying, take the next non-outlying one). Same number of slots and windows with and without IF.
  DBSCAN   eps = 4.0, min_samples = 3, one deterministic run; noise windows are left out of ARI/NMI.
Not as in the paper:
  * The paper builds windows inside each measurement condition. This measurement is one continuous week, so the windows slide
    over the whole week; a window is scored only if all its w slots lie in the same proxy period (see below).
  * There is no ground truth. ARI/NMI use a PROXY label on part of the windows (as t4):
        active = weekday daytime (11/24-27, 9:00-18:00); quiet = weekend daytime (11/21-22, 9:00-18:00) + night (0:00-6:00).
    11/23 (holiday) and the other hours are clustered but not scored. If the non-noise scored windows hold only one proxy class,
    ARI/NMI are undefined (NaN).
  * The dimension is 246 / 369, not 40 / 60. Distances between standardized vectors grow about with sqrt(dimension), so a second
    run uses eps scaled from the paper: eps = 4.0 * sqrt(246 / 40) = 4.0 * sqrt(369 / 60) = 9.92 ("scaled").

Window sizes w (slots of 36 s): 2-20 (paper, even values), then 30-400 (larger windows; 400 slots = 4 h).

Other columns: clusters (without noise), noise ratio (all windows), noise rate of the active / quiet windows,
ARI/NMI with noise as one more group, NMI between clusters and the calendar date (non-noise windows inside one day),
share of non-noise windows in clusters that are ONE unbroken run of consecutive windows (temporal chains), median time span
of a cluster.

Outputs: t5_paper_dbscan.csv, t5_table_dbscan_paper_eps.tex, t5_table_dbscan_scaled_eps.tex,
         fig_paper_dbscan_vs_w.(pdf|png), fig_paper_cluster_timeline.(pdf|png)
"""
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

WINDOWS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400]
SLOT_S = 36
EPS_PAPER, MIN_SAMPLES = 4.0, 3
FEATS = [("z1", "mean + variance"), ("z2", "mean + variance + $d$")]
PAPER_DIM = {"z1": 40, "z2": 60}
TIMELINE = [(20, "z1"), (100, "z1"), (400, "z1")]          # settings drawn in fig_paper_cluster_timeline (eps = 4.0)


def prepare():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    P = X.ffill().bfill()                                                   # Eq. (1)
    out = IsolationForest(contamination=0.05, random_state=42).fit_predict(P.values) == -1
    PI = P.copy(); PI[out] = np.nan; PI = PI.ffill().bfill()               # Section 5.2: preceding non-outlying slot
    return t, X, {"noIF": P, "IF": PI}, out


def features(P, w):
    r = P.rolling(w)
    mu = r.mean().iloc[w - 1:].values
    va = r.var(ddof=0).clip(lower=0).iloc[w - 1:].values
    d = w * (mu - r.min().iloc[w - 1:].values)                              # Eq. (3), window minimum
    return {"z1": np.c_[mu, va], "z2": np.c_[mu, va, d]}


def window_labels(t, w):
    """Per window start: proxy truth (1 active, 0 quiet, -9 not scored) and date code (-9 if the window spans two days)."""
    cat = pd.Series(category(t)); code = cat.map({c: i for i, c in enumerate(CATS)}).astype(float)
    same = (code.rolling(w).min() == code.rolling(w).max()).iloc[w - 1:].values
    c0 = cat.iloc[:len(cat) - w + 1].values
    truth = np.full(len(c0), -9)
    truth[same & (c0 == "weekday_day")] = 1
    truth[same & np.isin(c0, ["weekend_day", "night"])] = 0
    day = pd.Series(t.dt.normalize().factorize()[0], dtype=float)
    dsame = (day.rolling(w).min() == day.rolling(w).max()).iloc[w - 1:].values
    date = np.where(dsame, day.iloc[:len(day) - w + 1].values, -9).astype(int)
    return truth, date


def chain_stats(p, w):
    """Share of non-noise windows in clusters that are one unbroken run of consecutive windows; median cluster span [h]."""
    lab = p[p != -1]; pos = np.flatnonzero(p != -1)
    if len(lab) == 0:
        return np.nan, np.nan
    s = pd.DataFrame({"c": lab, "i": pos}).groupby("c").i.agg(["min", "max", "size"])
    one_run = (s["max"] - s["min"] + 1) == s["size"]
    span_h = (s["max"] - s["min"] + w) * SLOT_S / 3600
    return float(s["size"][one_run].sum() / s["size"].sum()), float(span_h.median())


def score(p, truth, date, w):
    sc = truth != -9; ps, ts = p[sc], truth[sc]; keep = ps != -1
    ok = len(set(ts[keep])) > 1
    dk = (date != -9) & (p != -1)
    contig, span = chain_stats(p, w)
    return {"clusters": len(set(p) - {-1}), "noise_ratio": float(np.mean(p == -1)),
            "ARI": ARI(ts[keep], ps[keep]) if ok else np.nan, "NMI": NMI(ts[keep], ps[keep]) if ok else np.nan,
            "ARI_noise_as_group": ARI(ts, ps), "NMI_noise_as_group": NMI(ts, ps),
            "noise_rate_active": float(np.mean(ps[ts == 1] == -1)), "noise_rate_quiet": float(np.mean(ps[ts == 0] == -1)),
            "NMI_date": NMI(date[dk], p[dk]) if dk.sum() > 1 else np.nan,
            "share_in_one_run_clusters": contig, "median_cluster_span_h": span}


def main():
    t, X, versions, out = prepare()
    print(f"links: {X.shape[1]}, slots: {len(X)}, IF outlying slots: {int(out.sum())}")
    rows, keep_labels = [], {}
    for w in WINDOWS:
        truth, date = window_labels(t, w)
        for vname, P in versions.items():
            F = features(P, w)
            for f, _ in FEATS:
                Z = StandardScaler().fit_transform(F[f])
                for rule, eps in (("paper", EPS_PAPER), ("scaled", EPS_PAPER * np.sqrt(Z.shape[1] / PAPER_DIM[f]))):
                    p = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, n_jobs=4).fit_predict(Z)
                    rows.append({"w": w, "minutes": w * SLOT_S / 60, "IF": vname, "features": f, "dim": Z.shape[1],
                                 "eps_rule": rule, "eps": round(eps, 3), "windows": len(p), "scored_windows": int((truth != -9).sum()),
                                 "scored_active": int((truth == 1).sum()), **score(p, truth, date, w)})
                    if rule == "paper" and (w, f) in TIMELINE:
                        keep_labels[(w, f, vname)] = (p, truth)
                    r = rows[-1]
                    print(f"w={w:3d} {vname:4s} {f} eps={rule:6s} clusters={r['clusters']:5d} noise={r['noise_ratio']:.3f} "
                          f"ARI/NMI={r['ARI']:.3f}/{r['NMI']:.3f} one-run={r['share_in_one_run_clusters']:.2f} "
                          f"span={r['median_cluster_span_h']:.2f}h NMI_date={r['NMI_date']:.3f}", flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(HERE, "t5_paper_dbscan.csv"), index=False)
    for rule, fn in (("paper", "t5_table_dbscan_paper_eps.tex"), ("scaled", "t5_table_dbscan_scaled_eps.tex")):
        write_tex(R[R.eps_rule == rule], rule, fn)
    plot_vs_w(R)
    plot_timeline(t, keep_labels)


def write_tex(R, rule, fname):
    g = lambda w, f, v: R[(R.w == w) & (R.features == f) & (R.IF == v)].iloc[0]
    best = {(f, v): R[(R.features == f) & (R.IF == v)].ARI.max() for f, _ in FEATS for v in ("noIF", "IF")}
    dims = {f: int(R[R.features == f].dim.iloc[0]) for f, _ in FEATS}
    eps_txt = {"paper": r"$\epsilon = 4.0$ (as in the paper)",
               "scaled": r"$\epsilon = 4.0\sqrt{D/D_\mathrm{paper}} = 9.92$ (paper value scaled to the dimension $D$)"}[rule]

    def cell(r, f, v):
        an = "--" if np.isnan(r.ARI) else f"{r.ARI:.3f}/{r.NMI:.3f}"
        if not np.isnan(r.ARI) and abs(r.ARI - best[(f, v)]) < 5e-4:
            an = r"\textbf{" + an + "}"
        return f"{an} & {int(r.clusters)} & {r.noise_ratio:.3f}"

    L = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{DBSCAN clustering of the long-term measurement (Building 5, 2026-11-21 to 11-27, time slot 36\,s) with and without IF "
         r"for different window sizes $w$ (sliding step $\delta = 1$), " + eps_txt + r", \texttt{min\_samples} $= 3$. "
         r"ARI/NMI are computed against a proxy label (weekday daytime = active; weekend daytime and night = quiet; other windows not "
         r"scored) without noise windows; -- = only one proxy class left. The number of detected clusters and the noise ratio over all "
         r"windows are reported. Bold: highest ARI in each column.}",
         r"\label{tab:longterm_dbscan_" + rule + "}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\renewcommand{\arraystretch}{1.15}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{c|ccc|ccc||ccc|ccc}", r"\toprule",
         r"\multirow{3}{*}{\textbf{\shortstack{Window $w$\\(min)}}}",
         r"& \multicolumn{6}{c||}{\textbf{" + f"{dims['z1']}-D features" + r"}}",
         r"& \multicolumn{6}{c}{\textbf{" + f"{dims['z2']}-D features" + r"}} \\", r"\cline{2-13}",
         r"& \multicolumn{3}{c|}{\textbf{Without IF}}", r"& \multicolumn{3}{c||}{\textbf{With IF}}",
         r"& \multicolumn{3}{c|}{\textbf{Without IF}}", r"& \multicolumn{3}{c}{\textbf{With IF}} \\", r"\cline{2-13}",
         r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}", r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}",
         r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}", r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio} \\",
         r"\midrule"]
    for w in WINDOWS:
        if w == 30:
            L.append(r"\midrule")
        cells = [cell(g(w, f, v), f, v) for f, _ in FEATS for v in ("noIF", "IF")]
        L.append(f"{w} ({w * SLOT_S / 60:g}) & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{1mm}", r"\end{table*}"]
    open(os.path.join(HERE, fname), "w").write("\n".join(L) + "\n")


def plot_vs_w(R):
    panels = [("ARI", "ARI (noise left out)"), ("NMI", "NMI (noise left out)"), ("clusters", "Clusters"),
              ("noise_ratio", "Noise ratio"), ("share_in_one_run_clusters", "Share in one-run clusters"),
              ("NMI_date", "NMI with the date")]
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 4.6), sharex=True)
    style = {("z1", "noIF"): (C1, "-"), ("z1", "IF"): (C1, "--"), ("z2", "noIF"): (C2, "-"), ("z2", "IF"): (C2, "--")}
    for i, rule in enumerate(("paper", "scaled")):
        S = R[R.eps_rule == rule]
        for j, (col, title) in enumerate(panels):
            ax = axes[i, j]
            for (f, v), (c, ls) in style.items():
                s = S[(S.features == f) & (S.IF == v)].sort_values("w")
                dim = int(s.dim.iloc[0])
                ax.plot(s.w, s[col], color=c, ls=ls, lw=1.4, marker="o", ms=2.5,
                        label=f"{dim}-D, {'with' if v == 'IF' else 'without'} IF")
            ax.set_xscale("log"); ax.set_xticks([2, 5, 20, 100, 400]); ax.set_xticklabels(["2", "5", "20", "100", "400"])
            if col == "clusters":
                ax.set_yscale("log")
            elif col != "NMI_date":
                ax.set_ylim(-0.03, 1.03)
            ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            ax.axvline(20, color=AXIS, lw=0.8, ls=":")
            if i == 0:
                ax.set_title(title, fontsize=9, color=INK)
            if i == 1:
                ax.set_xlabel("Window size w [slots of 36 s]")
        axes[i, 0].set_ylabel({"paper": "eps = 4.0 (paper)", "scaled": "eps = 9.92 (scaled)"}[rule], color=INK)
    axes[0, 0].legend(loc="upper left", fontsize=7, handlelength=2.4)
    fig.text(0.5, -0.02, "Dotted line: w = 20, the largest window in the paper. Missing points: only one proxy class left without noise.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_paper_dbscan_vs_w")


def plot_timeline(t, keep):
    days = pd.date_range("2026-11-21", "2026-11-28", freq="D")
    fig, axes = plt.subplots(len(TIMELINE), 2, figsize=(13, 2.0 * len(TIMELINE)), sharex=True)
    for i, (w, f) in enumerate(TIMELINE):
        for j, v in enumerate(("noIF", "IF")):
            ax = axes[i, j]
            p, truth = keep[(w, f, v)]
            x = t.iloc[:len(p)].values
            for d in days[:-1]:
                for h0, h1, col in ((0, 6, "#eef3f9"), (9, 18, "#fdf0e6" if d.strftime("%Y-%m-%d") in WEEKDAY + HOLIDAY else "#eef3f9")):
                    ax.axvspan(d + pd.Timedelta(hours=h0), d + pd.Timedelta(hours=h1), color=col, lw=0)
            n = p == -1
            ax.scatter(x[~n], p[~n], s=1.2, color=C1, lw=0, rasterized=True)
            ax.scatter(x[n], np.full(n.sum(), -0.03 * max(p.max(), 1)), s=1.2, color=C2, lw=0, rasterized=True)
            k = len(set(p) - {-1})
            ax.set_title(f"w = {w} ({w * SLOT_S / 60:g} min), {'with' if v == 'IF' else 'without'} IF: {k} clusters, "
                         f"noise {np.mean(n):.1%}", fontsize=8.5, color=INK, loc="left")
            ax.set_ylabel("Cluster ID")
            ax.set_xlim(days[0], days[-1])
            ax.set_xticks(days[:-1] + pd.Timedelta(hours=12))
            ax.set_xticklabels([d.strftime("%m/%d %a") for d in days[:-1]], fontsize=7.5)
            ax.tick_params(axis="x", length=0)
    fig.text(0.5, -0.01, "Blue dots: cluster of each window (eps = 4.0, 246-D). Orange dots below 0: noise. "
             "Shading: orange = weekday/holiday daytime 9-18, blue = weekend daytime and night 0-6.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_paper_cluster_timeline")


if __name__ == "__main__":
    main()

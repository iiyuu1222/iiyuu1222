# -*- coding: utf-8 -*-
"""
Task 7: what the paper-method DBSCAN clusters are in time (eps = 4.0, min_samples = 3, delta = 1; same runs as t5).

t5 shows that almost every cluster is one unbroken run of consecutive windows, i.e. DBSCAN cuts the week into time segments.
Here the segments are counted per proxy period: "label changes per hour" = number of window starts t at which the cluster label
of window t+1 differs from that of window t (a change to or from noise counts; noise -> noise does not), divided by the hours of
window starts in that period. Only pairs whose two windows lie entirely in the same period are counted.
If people break the chains, the label should change more often in weekday daytime than at night or at the weekend.

Outputs: t7_cluster_turnover.csv, fig_paper_cluster_turnover.(pdf|png), fig_paper_cluster_timeline.(pdf|png)
"""
from common import *
from matplotlib.ticker import MaxNLocator
from t5_paper_dbscan import WINDOWS, SLOT_S, EPS_PAPER, MIN_SAMPLES, FEATS, prepare, features
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

PERIODS = ["weekday_day", "holiday1123_day", "weekend_day", "night"]
TIMELINE = [(20, "z1"), (100, "z1"), (400, "z1")]


def window_period(t, w):
    cat = pd.Series(category(t)); code = cat.map({c: i for i, c in enumerate(CATS)}).astype(float)
    same = (code.rolling(w).min() == code.rolling(w).max()).iloc[w - 1:].values
    c0 = cat.iloc[:len(cat) - w + 1].values.astype(object)
    c0[~same] = "mixed"
    return c0


def turnover(p, per):
    change = p[1:] != p[:-1]
    both = per[1:] == per[:-1]
    out = {}
    for c in PERIODS:
        m = both & (per[:-1] == c)
        hours = m.sum() * SLOT_S / 3600
        out[c] = change[m].sum() / hours if hours > 0 else np.nan
    return out


def main():
    t, X, versions, out = prepare()
    rows, keep = [], {}
    for w in WINDOWS:
        per = window_period(t, w)
        for vname, P in versions.items():
            F = features(P, w)
            for f, _ in FEATS:
                Z = StandardScaler().fit_transform(F[f])
                p = DBSCAN(eps=EPS_PAPER, min_samples=MIN_SAMPLES, n_jobs=4).fit_predict(Z)
                r = turnover(p, per)
                rows.append({"w": w, "minutes": w * SLOT_S / 60, "IF": vname, "features": f, "dim": Z.shape[1],
                             "clusters": len(set(p) - {-1}), **{f"changes_per_h_{c}": v for c, v in r.items()},
                             "ratio_weekday_to_weekend": r["weekday_day"] / r["weekend_day"] if r["weekend_day"] > 0 else np.nan,
                             "ratio_weekday_to_night": r["weekday_day"] / r["night"] if r["night"] > 0 else np.nan})
                if (w, f) in TIMELINE:
                    keep[(w, f, vname)] = p
                print(f"w={w:3d} {vname:4s} {f}: changes/h weekday {r['weekday_day']:.2f}, 11/23 {r['holiday1123_day']:.2f}, "
                      f"weekend {r['weekend_day']:.2f}, night {r['night']:.2f}", flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(HERE, "t7_cluster_turnover.csv"), index=False)
    plot_turnover(R)
    plot_timeline(t, keep)


def plot_turnover(R):
    col = {"weekday_day": C2, "holiday1123_day": "#f2b48a", "weekend_day": C1, "night": C3}
    name = {"weekday_day": "Weekday daytime", "holiday1123_day": "11/23 daytime", "weekend_day": "Weekend daytime", "night": "Night 0-6"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, (f, v) in zip(axes, [("z1", "noIF"), ("z1", "IF"), ("z2", "noIF"), ("z2", "IF")]):
        s = R[(R.features == f) & (R.IF == v)].sort_values("w")
        for c in PERIODS:
            y = s[f"changes_per_h_{c}"].where(s[f"changes_per_h_{c}"] > 0)
            ax.plot(s.w, y, color=col[c], lw=1.5, marker="o", ms=2.5, label=name[c])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([2, 5, 20, 100, 400]); ax.set_xticklabels(["2", "5", "20", "100", "400"])
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(f"{int(s.dim.iloc[0])}-D, {'with' if v == 'IF' else 'without'} IF", fontsize=9, color=INK)
        ax.set_xlabel("Window size w [slots of 36 s]")
    axes[0].set_ylabel("Cluster label changes per hour")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.text(0.5, -0.04, "eps = 4.0, min_samples = 3, step 1 slot. Zero changes are not drawn (log scale).", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_paper_cluster_turnover")


def plot_timeline(t, keep):
    days = pd.date_range("2026-11-21", "2026-11-28", freq="D")
    fig, axes = plt.subplots(len(TIMELINE), 2, figsize=(13, 2.0 * len(TIMELINE)), sharex=True)
    for i, (w, f) in enumerate(TIMELINE):
        for j, v in enumerate(("noIF", "IF")):
            ax = axes[i, j]
            p = keep[(w, f, v)]
            x = t.iloc[:len(p)].values
            for d in days[:-1]:
                busy = d.strftime("%Y-%m-%d") in WEEKDAY + HOLIDAY
                ax.axvspan(d, d + pd.Timedelta(hours=6), color="#eef3f9", lw=0)
                ax.axvspan(d + pd.Timedelta(hours=9), d + pd.Timedelta(hours=18), color="#fdf0e6" if busy else "#eef3f9", lw=0)
            top = max(int(p.max()), 1)
            n = p == -1
            ax.scatter(x[~n], p[~n], s=1.2, color=C1, lw=0, rasterized=True)
            ax.scatter(x[n], np.full(n.sum(), -0.06 * top), s=1.2, color=C2, lw=0, rasterized=True)
            ax.set_ylim(-0.12 * top, 1.05 * top)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            k = len(set(p) - {-1})
            ax.set_title(f"w = {w} ({w * SLOT_S / 60:g} min), {'with' if v == 'IF' else 'without'} IF: {k} cluster{'s' if k != 1 else ''}, "
                         f"noise {np.mean(n):.1%}", fontsize=8.5, color=INK, loc="left")
            ax.set_ylabel("Cluster ID")
            ax.set_xlim(days[0], days[-1])
            ax.set_xticks(days[:-1] + pd.Timedelta(hours=12))
            ax.set_xticklabels([d.strftime("%m/%d %a") for d in days[:-1]], fontsize=7.5)
            ax.tick_params(axis="x", length=0)
    fig.text(0.5, -0.01, "Blue: cluster of each window, by window start (eps = 4.0, 246-D). Orange below 0: noise. "
             "Shading: orange = weekday/holiday daytime 9-18, blue = weekend daytime and night 0-6.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_paper_cluster_timeline")


if __name__ == "__main__":
    main()

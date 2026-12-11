# -*- coding: utf-8 -*-
"""
Task 12: label-free state estimation with a hidden Markov model (no calendar, no timetable used in fitting).  (RSSI only)

The calendar and the timetable are used only afterwards, to read the states.
Features per 36-s sample over a centred window (mlfeat.py), 4 summary values over the 123 links, standardised:
  median SD, 90th percentile of SD, median mean |diff|, share of links with SD > 1 dB
Gaussian HMM (full covariance), each day a separate sequence, best log-likelihood of 8 random starts; states are numbered by
their mean median SD (0 = calmest).
  A  whole week, 10-min window (17 samples), k = 2       -> "occupied" (state 1) vs "empty"; per-day occupied time,
     first time it lasts >= 30 min and last time, compared with the supervised estimate of t10 (t10_presence_days.csv)
  A' the same with k = 3 (does a third state add anything?)
  B  weekdays + 11/23, 8:00-19:30, 5.4-min window (9 samples), k = 3 -> which state the breaks / classes / lunch fall in
Read-out: share of each proxy group in each state, NMI / ARI.

Outputs: t12_hmm_groups.csv, t12_hmm_days.csv, fig_hmm_states.(pdf|png)
"""
import warnings
from mlfeat import *
from hmmlearn.hmm import GaussianHMM
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI

warnings.filterwarnings("ignore")
SEEDS = range(8)


def summary(F):
    sd, mad = F["sd"].values, F["mad"].values
    S = np.c_[np.nanmedian(sd, 1), np.nanpercentile(sd, 90, axis=1), np.nanmedian(mad, 1), np.nanmean(sd > 1.0, 1)]
    return pd.DataFrame(S).ffill().bfill().values


def fit(S, lengths, k):
    Ss = StandardScaler().fit_transform(S)
    best = None
    for seed in SEEDS:
        m = GaussianHMM(n_components=k, covariance_type="full", n_iter=300, random_state=seed).fit(Ss, lengths)
        ll = m.score(Ss, lengths)
        if best is None or ll > best[0]:
            best = (ll, m)
    s = best[1].predict(Ss, lengths)
    order = np.argsort([S[s == j, 0].mean() for j in range(k)])
    rank = np.empty(k, int); rank[order] = np.arange(k)
    return rank[s], best[0]


def fmt(h):
    return "" if np.isnan(h) else f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"


def main():
    tt, day, minute, X, Xall = base()
    ph = phase(day, minute)
    assert (np.concatenate([np.flatnonzero(day == d) for d in DAYS]) == np.arange(len(day))).all()
    lengths = [int((day == d).sum()) for d in DAYS]
    grp_w = np.select([np.isin(ph, ["night", "weekend_day"]), np.isin(ph, ["weekday_class", "holiday_class"]),
                       np.isin(ph, ["weekday_break", "holiday_break"]), np.isin(ph, ["weekday_lunch", "holiday_lunch"])],
                      ["quiet (night, weekend 9-18)", "class core", "break", "lunch"], "other")
    G, Drows = [], []

    S17 = summary(rolling_features(X, Xall, 17))
    sA = {}
    for k in (2, 3):
        s, ll = fit(S17, lengths, k)
        sA[k] = s
        sc = grp_w != "other"
        ct = pd.crosstab(grp_w[sc], s[sc], normalize="index")
        for g, r in ct.iterrows():
            G.append({"model": f"A: whole week, 10-min, k={k}", "group": g, **{f"state_{j}": r.get(j, 0.0) for j in range(3)}})
        G.append({"model": f"A: whole week, 10-min, k={k}", "group": f"NMI={NMI(grp_w[sc], s[sc]):.3f}  ARI={ARI(grp_w[sc], s[sc]):.3f}"})
        print(f"A k={k}  log-likelihood {ll:.0f}  NMI {NMI(grp_w[sc], s[sc]):.3f}  ARI {ARI(grp_w[sc], s[sc]):.3f}")
        print(pd.crosstab(grp_w[sc], s[sc], normalize="index").round(3).to_string())
        print(pd.crosstab(day, s, normalize="index").round(3).to_string()); print()

    t10 = pd.read_csv(os.path.join(HERE, "t10_presence_days.csv"), dtype=str).set_index("day")
    s = sA[2]
    for d in DAYS:
        m = day == d; h = minute[m] / 60; occ = s[m] == 1
        run = pd.Series(occ.astype(float)).rolling(50).min().shift(-49).fillna(0).values.astype(bool)     # 30 min
        i = np.flatnonzero(run & (h >= 4)); j = np.flatnonzero(occ & (h >= 4))
        Drows.append({"day": d, "hmm_occupied_hours": occ.sum() * 36 / 3600,
                      "hmm_start": fmt(h[i[0]]) if len(i) else "", "hmm_end": fmt(h[j[-1]]) if len(j) else "",
                      "t10_arrival": t10.loc[d, "arrival"] if isinstance(t10.loc[d, "arrival"], str) else "",
                      "t10_departure": t10.loc[d, "departure"] if isinstance(t10.loc[d, "departure"], str) else "",
                      "t10_hours_present": float(t10.loc[d, "hours_present"]),
                      "hmm_occupied_share_9_18": occ[(h >= 9) & (h < 18)].mean(), "hmm_occupied_share_0_6": occ[h < 6].mean()})
    Dd = pd.DataFrame(Drows)
    Dd.round(3).to_csv(os.path.join(HERE, "t12_hmm_days.csv"), index=False)
    pd.set_option("display.width", 250)
    print(Dd.round(2).to_string(index=False)); print()

    S9 = summary(rolling_features(X, Xall, 9))
    sel = np.isin(day, HOLIDAY + WEEKDAY) & (minute >= hm("08:00")) & (minute < hm("19:30"))
    lB = [int((sel & (day == d)).sum()) for d in HOLIDAY + WEEKDAY]
    sB, ll = fit(S9[sel], lB, 3)
    g = grp_w[sel]
    ct = pd.crosstab(g, sB, normalize="index")
    for gg, r in ct.iterrows():
        G.append({"model": "B: 11/23-27 8:00-19:30, 5.4-min, k=3", "group": gg, **{f"state_{j}": r.get(j, 0.0) for j in range(3)}})
    kb = np.isin(g, ["break", "class core"])
    G.append({"model": "B: 11/23-27 8:00-19:30, 5.4-min, k=3", "group": f"break vs class: NMI={NMI(g[kb], sB[kb]):.3f}  ARI={ARI(g[kb], sB[kb]):.3f}"})
    GG = pd.DataFrame(G)
    GG.round(3).to_csv(os.path.join(HERE, "t12_hmm_groups.csv"), index=False)
    print(f"B k=3  log-likelihood {ll:.0f}")
    print(ct.round(3).to_string())
    print("share of each state's time:", np.round(np.bincount(sB, minlength=3) / len(sB), 3))
    top = sB == 2
    print("state 2 (busiest): break %.2f, class core %.2f, lunch %.2f, other %.2f of its samples"
          % tuple(np.mean(g[top] == x) for x in ("break", "class core", "lunch", "other")))
    print("break vs class NMI %.3f ARI %.3f" % (NMI(g[kb], sB[kb]), ARI(g[kb], sB[kb])))
    plot(day, minute, sA[2], sel, sB)


def plot(day, minute, sA, sel, sB):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), gridspec_kw={"height_ratios": [7, 5.6]})
    M = pd.DataFrame({"d": day, "m": minute.astype(int), "s": sA}).groupby(["d", "m"]).s.max().unstack(0).reindex(range(1440))[DAYS]
    a1.imshow(M.T.values, aspect="auto", cmap=ListedColormap(["#eef3f9", C1]), vmin=0, vmax=1,
              extent=[0, 24, len(DAYS) - 0.5, -0.5], interpolation="nearest")
    a1.set_yticks(range(len(DAYS))); a1.set_yticklabels([pd.Timestamp(d).strftime("%m/%d %a") for d in DAYS])
    a1.set_xticks(range(0, 25, 2)); a1.set_xticklabels([f"{h}:00" for h in range(0, 25, 2)])
    a1.set_title("A  Whole week, 2 states (10-min window): light = state 0 (calm), blue = state 1 (busy)", loc="left", fontsize=9, color=INK)
    d2 = HOLIDAY + WEEKDAY
    N = pd.DataFrame({"d": day[sel], "m": minute[sel].astype(int), "s": sB}).groupby(["d", "m"]).s.max().unstack(0)
    N = N.reindex(range(hm("08:00"), hm("19:30")))[d2]
    a2.imshow(N.T.values, aspect="auto", cmap=ListedColormap(["#eef3f9", "#84b9f3", "#0e3d7e"]), vmin=0, vmax=2,
              extent=[8, 19.5, len(d2) - 0.5, -0.5], interpolation="nearest")
    for a, b in TT_BREAKS:
        a2.plot([hm(a) / 60, hm(b) / 60], [-0.75, -0.75], color=C2, lw=3, solid_capstyle="butt", clip_on=False)
    a2.set_ylim(len(d2) - 0.5, -0.9)
    a2.set_yticks(range(len(d2))); a2.set_yticklabels([pd.Timestamp(d).strftime("%m/%d %a") for d in d2])
    a2.set_xticks(range(8, 20)); a2.set_xticklabels([f"{h}:00" for h in range(8, 20)])
    a2.set_xlabel("Time of day")
    a2.set_title("B  11/23-27, 8:00-19:30, 3 states (5.4-min window): light / mid / dark = calm / middle / busiest.  "
                 "Orange bars: timetable breaks", loc="left", fontsize=9, color=INK)
    for ax in (a1, a2):
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.5, -0.02, "Gaussian HMM on 4 summary values of the 123 links (median SD, 90th percentile SD, median |diff|, share SD > 1 dB). "
             "No calendar or timetable used in fitting.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_hmm_states")


if __name__ == "__main__":
    main()

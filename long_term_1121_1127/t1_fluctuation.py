# -*- coding: utf-8 -*-
"""
Task 1: does the RSSI fluctuate more when people are around?  (RSSI only; no environment data)

Unit: non-overlapping 10-min windows (1,008 = 7 days x 144), links with RSSI in >= 90 % of samples (123 directed links).
Fluctuation of a link in a window = SD (n-1) of its RSSI samples (>= 5 valid samples).
Activity index of a window = median of that SD over the 123 links.
Proxy time categories (there is no ground truth of occupancy):
  weekday_day     11/24-27, 9:00-18:00          weekend_day  11/21-22 (Sat, Sun), 9:00-18:00
  holiday1123_day 11/23 (Mon, national holiday), 9:00-18:00
  night           every day, 0:00-6:00          other        the rest
AUC(a vs b) = P(SD in a random window of a > SD in a random window of b) (+ half the ties); 0.5 = no difference.
Windows are autocorrelated, so no p-values are given; AUC and the ratio of medians are effect sizes.

Outputs (this folder): t1_windows.csv, t1_day_hour.csv, t1_links.csv, t1_nodes.csv, t1_summary.csv, t1_day_similarity.csv,
t1_weekday_peaks.csv, t1_stacks.csv, fig_activity_heatmap.pdf/png, fig_profile.pdf/png, fig_auc_hist.pdf/png,
fig_stack_profile.pdf/png
"""
from common import *
from scipy.stats import mannwhitneyu
from scipy.signal import find_peaks


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return mannwhitneyu(a, b, alternative="two-sided").statistic / (len(a) * len(b))


def ratio(a, b):
    return a / b if b > 0 else np.nan      # NaN when the weekend SD is 0 (the link never changed on the weekend)


def main():
    t, Xall = load_rssi()
    X, av = select_links(Xall)
    mu, va, sd, cnt, n_exp = window_stats(t, X)
    cat = category(sd.index)
    days = sd.index.strftime("%Y-%m-%d"); tod = sd.index.hour * 6 + sd.index.minute // 10
    act = sd.median(axis=1)
    pd.DataFrame({"window_start": sd.index, "category": cat, "activity_median_sd_dB": act.values,
                  "links_with_value": sd.notna().sum(axis=1).values}).to_csv(os.path.join(HERE, "t1_windows.csv"), index=False)
    dh = act.groupby([days, sd.index.hour]).median().unstack()
    dh.index.name = "day"; dh.round(3).to_csv(os.path.join(HERE, "t1_day_hour.csv"))
    print(f"links used: {X.shape[1]} of {Xall.shape[1]} (availability >= {MIN_AVAIL}); windows: {len(sd)}")
    print("category windows:", pd.Series(cat).value_counts().to_dict())

    # ---------- per link ----------
    rec = cnt.div(n_exp.values, axis=0)                     # reception rate per window
    m = {c: cat == c for c in CATS}
    rows = []
    for L in X.columns:
        s, r_ = node_pair(L); v = sd[L].values
        rows.append({
            "link": L, "sender": s, "receiver": r_, "stack_sender": stack_of(s), "stack_receiver": stack_of(r_),
            "same_stack": stack_of(s) == stack_of(r_), "availability": av[L],
            **{f"medSD_{c}": np.nanmedian(v[m[c]]) for c in CATS[:4]},
            "ratio_medSD_weekday_vs_weekend": ratio(np.nanmedian(v[m["weekday_day"]]), np.nanmedian(v[m["weekend_day"]])),
            "AUC_weekday_vs_weekend": auc(v[m["weekday_day"]], v[m["weekend_day"]]),
            "AUC_weekday_vs_night": auc(v[m["weekday_day"]], v[m["night"]]),
            "AUC_1123_vs_weekend": auc(v[m["holiday1123_day"]], v[m["weekend_day"]]),
            "AUC_1123_vs_weekday": auc(v[m["holiday1123_day"]], v[m["weekday_day"]]),
            "mean_shift_weekday_minus_weekend_dB": np.nanmedian(mu[L].values[m["weekday_day"]]) - np.nanmedian(mu[L].values[m["weekend_day"]]),
            "reception_weekday_day": np.nanmean(rec[L].values[m["weekday_day"]]),
            "reception_weekend_day": np.nanmean(rec[L].values[m["weekend_day"]])})
    links = pd.DataFrame(rows).sort_values("AUC_weekday_vs_weekend", ascending=False)
    links.round(4).to_csv(os.path.join(HERE, "t1_links.csv"), index=False)

    # ---------- per node ----------
    nodes = []
    for n in sorted({x for L in X.columns for x in node_pair(L)}):
        sub = links[(links.sender == n) | (links.receiver == n)]
        nodes.append({"node": n, "stack": stack_of(n), "links": len(sub),
                      "median_AUC_weekday_vs_weekend": sub.AUC_weekday_vs_weekend.median(),
                      "links_AUC_ge_0.8": int((sub.AUC_weekday_vs_weekend >= 0.8).sum())})
    pd.DataFrame(nodes).sort_values("median_AUC_weekday_vs_weekend", ascending=False).round(3).to_csv(
        os.path.join(HERE, "t1_nodes.csv"), index=False)

    # ---------- day similarity and daily levels ----------
    prof = pd.DataFrame({"day": days, "tod": tod, "a": act.values}).pivot(index="day", columns="tod", values="a")
    sim = prof.T.corr()
    sim.round(3).to_csv(os.path.join(HERE, "t1_day_similarity.csv"))

    # ---------- weekday time-of-day profile and its peaks ----------
    P = {k: prof.loc[v].median() for k, v in (("weekday", WEEKDAY), ("weekend", WEEKEND), ("11/23", HOLIDAY))}
    wk = P["weekday"].values
    pk, pr = find_peaks(wk, prominence=0.05)
    peaks = pd.DataFrame({"time": [f"{i // 6:02d}:{i % 6 * 10:02d}" for i in pk], "activity_dB": wk[pk].round(3),
                          "prominence_dB": pr["prominences"].round(3)}).sort_values("activity_dB", ascending=False)
    peaks.to_csv(os.path.join(HERE, "t1_weekday_peaks.csv"), index=False)

    # ---------- per stack (links inside one vertical stack only) ----------
    srows, sprof = [], {}
    for k, ns in STACKS.items():
        cols = [L for L in X.columns if all(x in ns for x in node_pair(L))]
        a = sd[cols].median(axis=1).values
        sprof[k] = pd.Series(a).groupby(tod).median() if False else pd.DataFrame({"day": days, "tod": tod, "a": a}).query(
            "day in @WEEKDAY").groupby("tod").a.median()
        srows.append({"stack": k, "nodes": "-".join(map(str, ns)), "links_used": len(cols),
                      "median_activity_weekday_day": np.nanmedian(a[m["weekday_day"]]),
                      "median_activity_weekend_day": np.nanmedian(a[m["weekend_day"]]),
                      "AUC_weekday_vs_weekend": auc(a[m["weekday_day"]], a[m["weekend_day"]])})
    stacks = pd.DataFrame(srows)
    stacks.round(3).to_csv(os.path.join(HERE, "t1_stacks.csv"), index=False)

    # ---------- summary ----------
    A = links.AUC_weekday_vs_weekend; B = links.AUC_weekday_vs_night
    day_mean = act[(sd.index.hour >= 9) & (sd.index.hour < 18)].groupby(days[(sd.index.hour >= 9) & (sd.index.hour < 18)]).median()
    summ = {
        "links used": X.shape[1],
        "activity median, weekday_day [dB]": np.nanmedian(act[m["weekday_day"]]),
        "activity median, holiday1123_day [dB]": np.nanmedian(act[m["holiday1123_day"]]),
        "activity median, weekend_day [dB]": np.nanmedian(act[m["weekend_day"]]),
        "activity median, night [dB]": np.nanmedian(act[m["night"]]),
        "activity AUC weekday_day vs weekend_day": auc(act[m["weekday_day"]], act[m["weekend_day"]]),
        "activity AUC weekday_day vs night": auc(act[m["weekday_day"]], act[m["night"]]),
        "activity AUC 1123_day vs weekend_day": auc(act[m["holiday1123_day"]], act[m["weekend_day"]]),
        "links AUC_weekday_vs_weekend >= 0.9": int((A >= 0.9).sum()),
        "links AUC_weekday_vs_weekend >= 0.8": int((A >= 0.8).sum()),
        "links AUC_weekday_vs_weekend >= 0.7": int((A >= 0.7).sum()),
        "links AUC_weekday_vs_weekend < 0.6": int((A < 0.6).sum()),
        "links AUC_weekday_vs_weekend < 0.5": int((A < 0.5).sum()),
        "median AUC_weekday_vs_weekend": A.median(),
        "median AUC_weekday_vs_night": B.median(),
        "median AUC_1123_vs_weekend": links.AUC_1123_vs_weekend.median(),
        "median AUC_1123_vs_weekday": links.AUC_1123_vs_weekday.median(),
        "median ratio medSD weekday/weekend": links.ratio_medSD_weekday_vs_weekend.median(),
        "same-stack links: n": int(links.same_stack.sum()),
        "same-stack links: median AUC_weekday_vs_weekend": links[links.same_stack].AUC_weekday_vs_weekend.median(),
        "other links: median AUC_weekday_vs_weekend": links[~links.same_stack].AUC_weekday_vs_weekend.median(),
        "mean shift weekday-weekend: median over links [dB]": links.mean_shift_weekday_minus_weekend_dB.median(),
        "mean shift: links <= -0.5 dB": int((links.mean_shift_weekday_minus_weekend_dB <= -0.5).sum()),
        "mean shift: links >= +0.5 dB": int((links.mean_shift_weekday_minus_weekend_dB >= 0.5).sum()),
        "reception weekday_day (median over links)": links.reception_weekday_day.median(),
        "reception weekend_day (median over links)": links.reception_weekend_day.median(),
        "reception weekday-weekend: links lower by >= 0.05": int((links.reception_weekday_day - links.reception_weekend_day <= -0.05).sum()),
        "11/23 profile corr with weekdays (mean)": sim.loc[HOLIDAY[0], WEEKDAY].mean(),
        "11/23 profile corr with weekend (mean)": sim.loc[HOLIDAY[0], WEEKEND].mean(),
        "weekday-weekday profile corr (mean)": sim.loc[WEEKDAY, WEEKDAY].values[np.triu_indices(4, 1)].mean(),
        "weekend-weekend profile corr": sim.loc[WEEKEND[0], WEEKEND[1]],
        **{f"daytime activity median {d} [dB]": v for d, v in day_mean.items()}}
    S = pd.Series(summ, name="value"); S.index.name = "item"
    S.to_frame().round(4).to_csv(os.path.join(HERE, "t1_summary.csv"))
    print(S.round(3).to_string())
    print("\ntop 15 links\n", links.head(15)[["link", "stack_sender", "stack_receiver", "medSD_weekday_day", "medSD_weekend_day",
                                               "AUC_weekday_vs_weekend", "mean_shift_weekday_minus_weekend_dB"]].round(3).to_string(index=False))
    print("\nweekday peaks\n", peaks.head(10).to_string(index=False))
    print("\nstacks\n", stacks.round(3).to_string(index=False))
    print("\nday similarity\n", sim.round(2).to_string())

    # ---------- figures ----------
    lab = [f"{d[5:7]}/{d[8:]} {pd.Timestamp(d).strftime('%a')}" for d in prof.index]
    lo, hi = np.nanquantile(prof.values, [0.01, 0.99])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    im = ax.imshow(prof.values, aspect="auto", cmap=SEQ, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_yticks(range(len(lab)), lab); ax.set_xticks(np.arange(0, 145, 18), [f"{h}:00" for h in range(0, 25, 3)])
    ax.set_xlabel("Time of day (10-min windows)")
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("Median RSSI SD over 123 links [dB]", color=INK2); cb.outline.set_visible(False)
    ax.set_title("RSSI fluctuation by day and time (11/21 Sat - 11/27 Fri)", loc="left", fontsize=10)
    save(fig, "fig_activity_heatmap")

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(144) / 6
    for (k, c, n) in (("weekday", C1, "Weekdays 11/24-27 (median)"), ("11/23", C3, "11/23 Mon, holiday"), ("weekend", C2, "Weekend 11/21-22 (median)")):
        ax.plot(x, P[k].values, color=c, lw=1.5, label=n)
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3), [f"{h}:00" for h in range(0, 25, 3)])
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylabel("Median RSSI SD [dB]"); ax.set_xlabel("Time of day")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Daily profile of the fluctuation", loc="left", fontsize=10)
    save(fig, "fig_profile")

    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.hist(A.dropna(), bins=np.arange(0, 1.0001, 0.05), color=C1, edgecolor="white", linewidth=1)
    ax.axvline(0.5, color=INK2, lw=1, ls="--"); ax.text(0.49, ax.get_ylim()[1] * 0.95, "no difference", ha="right", va="top", color=INK2, fontsize=8)
    ax.set_xlabel("AUC of window SD, weekday day vs weekend day"); ax.set_ylabel("Number of links")
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"{X.shape[1]} links: {int((A >= 0.8).sum())} have AUC >= 0.8", loc="left", fontsize=10)
    save(fig, "fig_auc_hist")

    SP = pd.DataFrame(sprof).T
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    lo, hi = np.nanquantile(SP.values, [0.01, 0.99])
    im = ax.imshow(SP.values, aspect="auto", cmap=SEQ, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_yticks(range(len(SP)), [f"{k} ({'-'.join(map(str, STACKS[k]))})" for k in SP.index])
    ax.set_xticks(np.arange(0, 145, 18), [f"{h}:00" for h in range(0, 25, 3)]); ax.set_xlabel("Time of day (weekday median, 11/24-27)")
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("Median SD [dB]", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Fluctuation of the links inside each vertical stack (inferred)", loc="left", fontsize=10)
    save(fig, "fig_stack_profile")


if __name__ == "__main__":
    main()

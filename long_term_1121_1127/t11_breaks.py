# -*- coding: utf-8 -*-
"""
Task 11: detect the BREAKS between classes (people moving in the corridors) from RSSI alone.  (RSSI only)

Labels from the timetable (t8): break = the 10 min after each period ends (10:40, 12:30, 13:10, 15:00, 16:50), class = the
core of each period (period start + 10 min to end - 10 min). Weekdays 11/24-27 are labelled; 11/23 is held out as an unseen day.
Features per 36-s sample over a centred 9-sample (5.4-min) window: sd + mad of the 123 links (246, mlfeat.py).
Model: logistic regression (median imputation, standardisation, C = 0.05, balanced classes).
Validation: leave one weekday out (train on the other 3 weekdays); 11/23 is predicted by the model trained on all 4 weekdays.
Baseline: the activity index alone (median over the 123 links of the per-link SD, same window), no learning.

Event detection (the timetable is not used here): the out-of-fold probability for 8:00-19:30 is smoothed with a centred 3-min
moving average; peaks with height >= 0.5 at least 20 min apart are "detected breaks". A timetable break counts as found when a
peak lies within its 10 min +- 5 min; peaks outside every break +- 5 min are false alarms (also listed by where they fall).

Outputs: t11_breaks_cv.csv, t11_breaks_events.csv, t11_breaks_peaks.csv, fig_break_probability.(pdf|png)
"""
import warnings
from mlfeat import *
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

warnings.filterwarnings("ignore", category=RuntimeWarning)
L = 9
TOL = 5                       # minutes of tolerance around each break
DAYTIME = (hm("08:00"), hm("19:30"))
EVAL_DAYS = WEEKDAY + HOLIDAY
LR = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))


def where(m):
    if hm("12:40") <= m < hm("13:10"):
        return "lunch"
    if m < hm("09:00"):
        return "before P1"
    if m >= hm("18:40"):
        return "after P5"
    if in_spans(np.array([m]), TT_CORE)[0]:
        return "class core"
    return "period edge"


def main():
    tt, day, minute, X, Xall = base()
    ph = phase(day, minute)
    F = rolling_features(X, Xall, L)
    Z = stack(F, ["sd", "mad"]).values
    act = np.nanmedian(F["sd"].values, axis=1)
    y = np.full(len(day), -1)
    y[np.isin(ph, ["weekday_break", "holiday_break"])] = 1
    y[np.isin(ph, ["weekday_class", "holiday_class"])] = 0
    dt = (minute >= DAYTIME[0]) & (minute < DAYTIME[1])

    P = np.full(len(day), np.nan)
    rows = []
    for d in EVAL_DAYS:
        tr = (y >= 0) & np.isin(day, WEEKDAY) & (day != d)
        te = (day == d) & dt
        P[te] = LR().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        k = te & (y >= 0)
        rows.append({"day": d, "role": "held-out weekday" if d in WEEKDAY else "unseen holiday (11/23)",
                     "break_samples": int((k & (y == 1)).sum()), "class_samples": int((k & (y == 0)).sum()),
                     "AUC_model": roc_auc_score(y[k], P[k]), "balanced_accuracy_model": balanced_accuracy_score(y[k], P[k] > 0.5),
                     "AUC_activity_index": roc_auc_score(y[k], act[k])})
    CV = pd.DataFrame(rows)
    k = (y >= 0) & np.isin(day, WEEKDAY)
    CV.loc[len(CV)] = {"day": "all weekdays", "role": "pooled out-of-fold", "break_samples": int((k & (y == 1)).sum()),
                       "class_samples": int((k & (y == 0)).sum()), "AUC_model": roc_auc_score(y[k], P[k]),
                       "balanced_accuracy_model": balanced_accuracy_score(y[k], P[k] > 0.5), "AUC_activity_index": roc_auc_score(y[k], act[k])}
    CV.round(4).to_csv(os.path.join(HERE, "t11_breaks_cv.csv"), index=False)

    smooth = pd.Series(P).rolling(5, center=True, min_periods=3).mean().values
    ev, pk = [], []
    for d in EVAL_DAYS:
        m = (day == d) & dt
        mm, ps = minute[m], smooth[m]
        idx, _ = find_peaks(np.nan_to_num(ps), height=0.5, distance=33)       # 33 samples = 19.8 min
        tpk = mm[idx]
        hit_any = np.zeros(len(tpk), bool)
        for a, b in TT_BREAKS:
            near = (tpk >= hm(a) - TOL) & (tpk < hm(b) + TOL)
            hit_any |= near
            ev.append({"day": d, "break": f"{a}-{b}", "found": bool(near.any()),
                       "peak_time": fmt(tpk[near][np.argmax(ps[idx][near])]) if near.any() else "",
                       "peak_probability": float(ps[idx][near].max()) if near.any() else np.nan})
        for t, p, h in zip(tpk, ps[idx], hit_any):
            pk.append({"day": d, "time": fmt(t), "probability": p, "matches_break": bool(h), "where": "" if h else where(t)})
    E, K = pd.DataFrame(ev), pd.DataFrame(pk)
    E.round(3).to_csv(os.path.join(HERE, "t11_breaks_events.csv"), index=False)
    K.round(3).to_csv(os.path.join(HERE, "t11_breaks_peaks.csv"), index=False)

    summ = []
    for d in EVAL_DAYS:
        e, kk = E[E.day == d], K[K.day == d]
        summ.append({"day": d, "breaks_found": f"{int(e.found.sum())}/{len(e)}", "peaks": len(kk),
                     "false_alarms": int((~kk.matches_break).sum()),
                     "false_alarm_places": ", ".join(f"{t} ({w})" for t, w in zip(kk.time[~kk.matches_break], kk["where"][~kk.matches_break]))})
    S = pd.DataFrame(summ)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(CV.round(3).to_string(index=False)); print(); print(S.to_string(index=False)); print()
    print(E.pivot(index="break", columns="day", values="peak_time").to_string()); print()
    lag = E[E.found].copy()
    lag["lag_min"] = [hm(t) - hm(b[:5]) for t, b in zip(lag.peak_time, lag["break"])]
    print("lag of the peak after the break start [min]: median", lag.lag_min.median(), " range", lag.lag_min.min(), "to", lag.lag_min.max())
    pre_p1_check(day, minute, ph, F)
    plot(day, minute, smooth, K)


def pre_p1_check(day, minute, ph, F):
    """Why 8:50-9:00 gives peaks: compare the links that react most to breaks (median SD, weekdays + 11/23)."""
    sd = F["sd"]; wk = np.isin(day, WEEKDAY + HOLIDAY)
    c = sd[wk & np.isin(ph, ["weekday_class", "holiday_class"])].median()
    r = lambda m: sd[wk & m].median() / c
    rb = r(np.isin(ph, ["weekday_break", "holiday_break"]))
    rp = r(in_spans(minute, [("08:50", "09:00")])); rq = r(in_spans(minute, [("18:40", "18:50")]))
    top = rb.sort_values(ascending=False).index[:20]
    print("SD / class SD, median over the 123 links: break %.2f, 8:50-9:00 %.2f, 18:40-18:50 %.2f" % (rb.median(), rp.median(), rq.median()))
    print("same, geometric mean over the 20 links that react most to breaks: break %.2f, 8:50-9:00 %.2f, 18:40-18:50 %.2f"
          % tuple(np.exp(np.log(v[top]).mean()) for v in (rb, rp, rq)))


def fmt(m):
    return f"{int(m // 60):02d}:{int(m % 60):02d}"


def plot(day, minute, smooth, K):
    fig, axes = plt.subplots(len(EVAL_DAYS), 1, figsize=(11, 5.6), sharex=True)
    order = HOLIDAY + WEEKDAY
    for ax, d in zip(axes, order):
        for a, b in TT_BREAKS:
            ax.axvspan(hm(a) / 60, hm(b) / 60, color="#eef3f9", lw=0, zorder=0)
        m = (day == d) & (minute >= DAYTIME[0]) & (minute < DAYTIME[1])
        ax.plot(minute[m] / 60, smooth[m], color=C1, lw=1.0)
        kk = K[K.day == d]
        tk = np.array([hm(t) for t in kk.time]) / 60
        ok = kk.matches_break.values
        ax.plot(tk[ok], kk.probability.values[ok] + 0.08, "v", color=C1, ms=4, lw=0)
        ax.plot(tk[~ok], kk.probability.values[~ok] + 0.08, "v", color=C2, ms=4, lw=0)
        ax.axhline(0.5, color=AXIS, lw=0.6, ls=":")
        ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.5, 1])
        lab = pd.Timestamp(d).strftime("%m/%d %a") + (" (holiday)" if d in HOLIDAY else "")
        ax.text(1.005, 0.5, lab, transform=ax.transAxes, va="center", ha="left", fontsize=8, color=INK2)
    axes[0].set_xlim(8, 19.5)
    axes[-1].set_xticks(range(8, 20)); axes[-1].set_xticklabels([f"{h}:00" for h in range(8, 20)])
    axes[len(axes) // 2].set_ylabel("P(break)")
    for a, b in TT_BREAKS:
        axes[0].text((hm(a) + hm(b)) / 120, 1.18, "break", ha="center", va="bottom", fontsize=7, color=INK2)
    fig.text(0.5, -0.035, "Line: break probability (logistic regression on 5.4-min fluctuation of 123 links; each day predicted by a model "
             "trained without it; 3-min moving average).\nShaded: the 10 min after each period.  Markers: detected peaks "
             "(blue = within a break +-5 min, orange = elsewhere).", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    save(fig, "fig_break_probability")


if __name__ == "__main__":
    main()

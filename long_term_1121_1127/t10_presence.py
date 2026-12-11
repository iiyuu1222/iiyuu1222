# -*- coding: utf-8 -*-
"""
Task 10: estimate WHEN people are in the building (presence), with supervised learning on proxy labels.  (RSSI only)

Proxy labels (no ground truth exists): present = weekday daytime (11/24-27, 9:00-18:00); absent = weekend daytime (11/21-22,
9:00-18:00) and night (0:00-6:00, all days). 11/23 and the hours 6-9 and 18-24 are never used for training; the model is
applied to them, which gives the estimates (arrival and departure times, 11/23).
Features per 36-s sample over a centred 10-min window (17 samples), from mlfeat.py:
  A  sd + mad of the 123 links (246)     B  recv of all 212 links (212)     C  A + recv + level (581)
Models: logistic regression (median imputation, standardisation, C = 0.1) on A, B, C; HistGradientBoosting on A.
Validation: leave one day out over the 6 labelled days (the held-out day is never seen in training, so the strong correlation
between neighbouring samples cannot leak). 11/23 is predicted by the model trained on all 6 labelled days.
Main model: logistic regression on A. Its out-of-fold probability is smoothed with a centred 10-min moving average;
  arrival   = first time after 4:00 from which the probability stays > 0.5 for at least 30 min
  departure = last time of the day with probability > 0.5

Outputs: t10_presence_cv.csv, t10_presence_days.csv, t10_presence_hourly.csv, fig_presence_heatmap.(pdf|png)
"""
import warnings
from mlfeat import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=RuntimeWarning)
LABELLED = WEEKEND + WEEKDAY
LR = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
HGB = lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0)
MODELS = [("LR", "A: sd+mad", ["sd", "mad"], LR), ("HGB", "A: sd+mad", ["sd", "mad"], HGB),
          ("LR", "B: reception", ["recv"], LR), ("LR", "C: sd+mad+reception+level", ["sd", "mad", "recv", "level"], LR)]


def fmt(h):
    return "" if np.isnan(h) else f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"


def main():
    tt, day, minute, X, Xall = base()
    cat = category(tt)
    F = rolling_features(X, Xall, 17)
    y = np.full(len(day), -1)
    y[cat == "weekday_day"] = 1
    y[np.isin(cat, ["weekend_day", "night"])] = 0
    rows, P_main = [], None
    for mname, fname, fs, mk in MODELS:
        Z = stack(F, fs).values
        P = np.full(len(day), np.nan)
        for d in LABELLED:
            tr = (y >= 0) & (day != d); te = day == d
            P[te] = mk().fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            yt, pt = y[te], P[te]; k = yt >= 0
            r = {"model": mname, "features": fname, "held_out_day": d, "labelled_samples": int(k.sum())}
            if d in WEEKDAY:
                r.update({"AUC": roc_auc_score(yt[k], pt[k]), "accuracy": np.mean((pt[k] > 0.5) == yt[k]),
                          "present_detected": np.mean(pt[k & (yt == 1)] > 0.5), "night_false_present": np.mean(pt[k & (yt == 0)] > 0.5)})
            else:
                r.update({"false_present_rate": np.mean(pt[k] > 0.5)})
            rows.append(r)
        h = day == HOLIDAY[0]
        P[h] = mk().fit(Z[y >= 0], y[y >= 0]).predict_proba(Z[h])[:, 1]
        hh = minute[h] / 60
        rows.append({"model": mname, "features": fname, "held_out_day": "2026-11-23 (never labelled)",
                     "present_rate_9_18": np.mean(P[h][(hh >= 9) & (hh < 18)] > 0.5), "present_rate_night": np.mean(P[h][hh < 6] > 0.5)})
        if P_main is None:
            P_main = P.copy()
    CV = pd.DataFrame(rows)
    CV.round(4).to_csv(os.path.join(HERE, "t10_presence_cv.csv"), index=False)

    s = pd.Series(P_main).rolling(17, center=True, min_periods=5).mean().values
    drows = []
    for d in DAYS:
        m = day == d; h = minute[m] / 60; p = s[m]; above = p > 0.5
        run = pd.Series(above.astype(float)).rolling(50).min().shift(-49).fillna(0).values.astype(bool)    # 50 samples = 30 min
        i = np.flatnonzero(run & (h >= 4)); j = np.flatnonzero(above & (h >= 4))
        drows.append({"day": d, "arrival": fmt(h[i[0]]) if len(i) else "", "departure": fmt(h[j[-1]]) if len(j) else "",
                      "hours_present": above.sum() * 36 / 3600, "minutes_present_before_9": (above & (h < 9)).sum() * 36 / 60,
                      "minutes_present_after_18": (above & (h >= 18)).sum() * 36 / 60,
                      "mean_probability_9_18": np.nanmean(P_main[m][(h >= 9) & (h < 18)]),
                      "max_probability_9_18_smoothed": np.nanmax(p[(h >= 9) & (h < 18)])})
    Dd = pd.DataFrame(drows)
    Dd.round(3).to_csv(os.path.join(HERE, "t10_presence_days.csv"), index=False)
    H = pd.DataFrame({"day": day, "hour": (minute // 60).astype(int), "p": P_main}).groupby(["day", "hour"]).p.mean().unstack(0)[DAYS]
    H.round(3).to_csv(os.path.join(HERE, "t10_presence_hourly.csv"))
    pd.set_option("display.width", 250)
    print(CV.round(3).to_string(index=False)); print(); print(Dd.round(2).to_string(index=False)); print(); print(H.round(2).to_string())
    plot(day, minute, P_main)


def plot(day, minute, P):
    M = pd.DataFrame({"d": day, "m": minute.astype(int), "p": P}).groupby(["d", "m"]).p.mean().unstack(0).reindex(range(1440))[DAYS]
    fig, ax = plt.subplots(figsize=(11, 2.9))
    im = ax.imshow(M.T.values, aspect="auto", cmap=SEQ, vmin=0, vmax=1, extent=[0, 24, len(DAYS) - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(len(DAYS)))
    ax.set_yticklabels([pd.Timestamp(d).strftime("%m/%d %a") for d in DAYS])
    ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{h}:00" for h in range(0, 25, 2)])
    ax.set_xlabel("Time of day")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("P(present)"); cb.outline.set_visible(False)
    fig.text(0.5, -0.04, "Logistic regression on 10-min fluctuation of 123 links; each day predicted by a model trained without it "
             "(11/23 never labelled). Labels: weekday 9-18 = present, weekend 9-18 and night 0-6 = absent.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_presence_heatmap")


if __name__ == "__main__":
    main()

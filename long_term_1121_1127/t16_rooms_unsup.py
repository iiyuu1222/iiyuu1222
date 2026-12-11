# -*- coding: utf-8 -*-
"""
Task 16: which classroom has a class - UNSUPERVISED learning (no timetable, no threshold set by hand).

Input: the classroom node term of t15 (each link's 10-min fluctuation split into node terms, ridge, lambda 1) for the
three classrooms with a node inside: 5251 (node 9), 5351 (node 13), 5451 (node 16). All 1008 windows of the week
(weekend and nights included), so the models also see the empty building.

Models (one per room, 1-D observation = node term, log2 of x weekend):
  HMM k=3 (main)  GaussianHMM, 3 hidden states, 10 random starts, best log-likelihood. Uses the order in time.
  HMM k=2, k=4    same, other numbers of states (BIC keeps falling up to 4, so it cannot choose k; k=3 is kept because
                  its states read as empty / a few people / busy).
  GMM k=3         GaussianMixture on the same windows, without the order in time.
State with the highest mean = "class". Per period core (8 windows): mean posterior of that state.
  >= 0.7 class, <= 0.3 no class, else unsure.

Checks (none of them used for fitting):
  - weekend periods (11/21-22, 10 per room) should be "no class";
  - break windows: rooms should rise at breaks next to a class period, not at breaks with no class before or after
    (one-sided Mann-Whitney);
  - agreement with the threshold rule of t15 (Cohen's kappa on class / not class, periods where both are sure).

Outputs: t16_rooms_unsup.csv, t16_rooms_unsup_summary.csv, fig_rooms_unsup.(pdf|png), fig_rooms_hmm.(pdf|png)
"""
import warnings
from t15_rooms import *
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture
from sklearn.metrics import cohen_kappa_score
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")
import logging
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

ALL_DAYS = WEEKEND + CLASS_DAYS
METHODS = ["threshold (t15)", "HMM k=3", "HMM k=2", "HMM k=4", "GMM k=3"]


def fit_hmm(x, k, seeds=10):
    best = None
    for s in range(seeds):
        h = GaussianHMM(k, "diag", n_iter=300, tol=1e-4, random_state=s)
        h.fit(x)
        ll = h.score(x)
        if best is None or ll > best[0]:
            best = (ll, h)
    ll, h = best
    npar = k * (k - 1) + (k - 1) + 2 * k
    return h, ll, -2 * ll + npar * np.log(len(x))


def top_posterior(model, x):
    top = int(np.argmax(model.means_.ravel()))
    return model.predict_proba(x)[:, top], model


def per_period(post, d, m, days):
    rows = []
    for day in days:
        for k, (a, b) in enumerate(TT_CORE, 1):
            msk = (d == day) & (m >= hm(a)) & (m + 10 <= hm(b))
            rows.append({"day": day, "period": k, "p_class": float(post[msk].mean())})
    return pd.DataFrame(rows)


def to_label(p):
    return np.where(p >= 0.7, "class", np.where(p <= 0.3, "none", "unsure"))


def main():
    pd.set_option("display.width", 220)
    Y, d, m, ref = window_ratios("cover")
    U, R = decompose(Y, 1.0)
    T, info = label_rooms(U, d, m)                       # t15 threshold rule (class days)
    # the same rule on the weekend periods
    Tw = period_means(U, d, m, WEEKEND).merge(T[["room", "threshold"]].drop_duplicates(), on="room")
    Tw["label"] = np.where(Tw.score <= Tw.threshold, "none", np.where(Tw.score <= Tw.threshold + MARGIN, "unsure", "class"))
    rows, states, fitinfo = [], {}, []
    for room, n in ROOMS.items():
        x = U[n].values.reshape(-1, 1)
        for name, k in (("HMM k=3", 3), ("HMM k=2", 2), ("HMM k=4", 4)):
            h, ll, bic = fit_hmm(x, k)
            post, _ = top_posterior(h, x)
            order = np.argsort(h.means_.ravel())
            fitinfo.append({"room": room, "model": name, "BIC": round(bic, 1),
                            "state_means_x_weekend": " / ".join(f"{v:.2f}" for v in 2 ** h.means_.ravel()[order]),
                            "state_stay_prob": " / ".join(f"{v:.3f}" for v in np.diag(h.transmat_)[order])})
            if name == "HMM k=3":
                states[room] = (np.argsort(order)[h.predict(x)], 2 ** h.means_.ravel()[order], post)
            P = per_period(post, d, m, ALL_DAYS); P["room"] = room; P["method"] = name; rows.append(P)
        g = GaussianMixture(3, n_init=10, random_state=0).fit(x)
        top = int(np.argmax(g.means_.ravel()))
        post = g.predict_proba(x)[:, top]
        fitinfo.append({"room": room, "model": "GMM k=3", "BIC": round(g.bic(x), 1),
                        "state_means_x_weekend": " / ".join(f"{v:.2f}" for v in np.sort(2 ** g.means_.ravel())), "state_stay_prob": ""})
        P = per_period(post, d, m, ALL_DAYS); P["room"] = room; P["method"] = "GMM k=3"; rows.append(P)
    F = pd.DataFrame(fitinfo)
    print("fitted models (states sorted by mean; x weekend):"); print(F.to_string(index=False)); print()
    L = pd.concat(rows, ignore_index=True)
    L["label"] = to_label(L.p_class)
    thr = pd.concat([T.assign(method="threshold (t15)"), Tw.assign(method="threshold (t15)")])[["room", "day", "period", "label", "method"]]
    L = pd.concat([L, thr], ignore_index=True)
    sc = pd.concat([T, Tw])[["room", "day", "period", "score"]]
    L = L.merge(sc, on=["room", "day", "period"], how="left")
    L["ratio"] = 2 ** L.score

    summ = []
    for meth in METHODS:
        Ball = breaks_check(U, d, m, L[(L.method == meth) & L.day.isin(CLASS_DAYS)])
        for room in ROOMS:
            q = L[(L.method == meth) & (L.room == room)]
            c = q[q.day.isin(CLASS_DAYS)]; w = q[q.day.isin(WEEKEND)]
            B = Ball[Ball.room == room]
            x = B[B.kind == "class ends or starts"].score; y = B[B.kind == "no class before or after"].score
            p = mannwhitneyu(x, y, alternative="greater").pvalue if len(x) and len(y) else np.nan
            t = L[(L.method == "threshold (t15)") & (L.room == room) & L.day.isin(CLASS_DAYS)].set_index(["day", "period"]).label
            cc = c.set_index(["day", "period"]).label
            both = (t != "unsure") & (cc != "unsure")
            kappa = cohen_kappa_score(t[both] == "class", cc[both] == "class") if both.sum() and meth != "threshold (t15)" else np.nan
            summ.append({"method": meth, "room": room, "class": int((c.label == "class").sum()), "unsure": int((c.label == "unsure").sum()),
                         "none": int((c.label == "none").sum()), "weekend_class": int((w.label == "class").sum()),
                         "weekend_periods": len(w), "break_next_to_class_x": 2 ** x.median() if len(x) else np.nan, "n1": len(x),
                         "break_no_class_x": 2 ** y.median() if len(y) else np.nan, "n0": len(y), "mannwhitney_p": p,
                         "kappa_vs_threshold": kappa, "same_as_threshold": int((t == cc).sum())})
    S = pd.DataFrame(summ)
    print("summary (11/23-27: 25 periods per room; weekend: 10 periods per room):")
    print(S.round(4).to_string(index=False)); print()
    for room in ROOMS:
        W = L[(L.room == room) & L.day.isin(CLASS_DAYS)].pivot_table(index="method", columns=["day", "period"], values="label", aggfunc="first")
        W.columns = [f"{c[0][5:]} P{c[1]}" for c in W.columns]
        print(room); print(W.loc[METHODS].replace({"class": "C", "none": "-", "unsure": "?"}).to_string()); print()
    L.drop(columns="score").round(4).to_csv(os.path.join(HERE, "t16_rooms_unsup.csv"), index=False)
    S.round(4).to_csv(os.path.join(HERE, "t16_rooms_unsup_summary.csv"), index=False)
    F.to_csv(os.path.join(HERE, "t16_rooms_unsup_models.csv"), index=False)
    plot_grid(L)
    plot_hmm(U, d, m, states)


def plot_grid(L):
    meths = ["threshold (t15)", "HMM k=3", "GMM k=3"]
    col = {"class": C1, "unsure": "#a9cdf6", "none": "#f2f2f2"}
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    y = 0
    yt, yl = [], []
    for room in ROOMS:
        for meth in meths:
            q = L[(L.room == room) & (L.method == meth)].set_index(["day", "period"])
            for j, day in enumerate(CLASS_DAYS):
                for k in range(1, 6):
                    lab = q.loc[(day, k), "label"]
                    ax.add_patch(plt.Rectangle((j * 6 + k - 1, y), 0.92, 0.86, facecolor=col[lab], edgecolor="none"))
            yt.append(y + 0.43); yl.append(f"{room}  {meth.replace(' (t15)', '')}")
            y += 1
        y += 0.5
    for j, day in enumerate(CLASS_DAYS):
        ax.text(j * 6 + 2.46, -0.3, DOW[day], ha="center", va="bottom", fontsize=8.5)
        for k in range(1, 6):
            ax.text(j * 6 + k - 0.54, y - 0.35, f"P{k}", ha="center", va="top", fontsize=7, color=INK2)
    for yy, lab in zip(yt, yl):
        ax.text(-0.3, yy, lab, ha="right", va="center", fontsize=8)
    ax.set_xlim(-0.1, 29.1); ax.set_ylim(y + 0.3, -0.7); ax.axis("off")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col["class"], label="class"), Patch(color=col["unsure"], label="unsure"),
                       Patch(facecolor=col["none"], edgecolor=AXIS, label="no class")], loc="upper left",
              bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.text(0.45, 0.0, "threshold = rule of t15 (weekday evening maximum). HMM k=3 / GMM k=3 = unsupervised, fitted on the whole week "
             "without the timetable; class = the highest state, posterior >= 0.7 (unsure 0.3-0.7).", ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_rooms_unsup")


def plot_hmm(U, d, m, states):
    days = CLASS_DAYS
    fig, axes = plt.subplots(len(ROOMS), 1, figsize=(11, 5.6), sharex=True)
    scol = ["#f2f2f2", "#a9cdf6", C1]
    for ax, (room, n) in zip(axes, ROOMS.items()):
        st, means, post = states[room]
        xs, off = [], 0
        for j, day in enumerate(days):
            sel = (d == day) & (m >= 8 * 60) & (m < 20 * 60)
            xx = off + (m[sel] - 8 * 60) / 60
            for xi, s in zip(xx, st[sel]):
                ax.axvspan(xi, xi + 1 / 6, ymin=0, ymax=0.12, color=scol[s], lw=0)
            for a, b in TT_PERIODS:
                ax.axvspan(off + (hm(a) - 480) / 60, off + (hm(b) - 480) / 60, ymin=0.12, ymax=1, color=GRID, alpha=0.5, lw=0)
            ax.plot(xx + 1 / 12, 2 ** U[n].values[sel], color=INK, lw=1.0)
            if room == "5251":
                ax.text(off + 6, 3.55, DOW[day], ha="center", va="bottom", fontsize=8.5)
            off += 12.5
        ax.set_ylim(0.4, 3.5); ax.set_xlim(0, off - 0.5)
        ax.set_ylabel(f"{room}\nx weekend", fontsize=8.5)
        ax.text(off - 0.6, 3.3, "HMM states (x weekend): " + " / ".join(f"{v:.2f}" for v in means), ha="right", va="top", fontsize=7.5, color=INK2)
    axes[-1].set_xticks([j * 12.5 + h for j in range(len(days)) for h in (2, 6, 10)])
    axes[-1].set_xticklabels([f"{8 + h}:00" for j in range(len(days)) for h in (2, 6, 10)], fontsize=7)
    axes[-1].set_xlabel("hour of day (8-20 h, each weekday)")
    fig.text(0.5, -0.01, "Line: classroom node term (10 min). Grey: periods of the timetable (only for reading; not used by the model). "
             "Strip at the bottom: HMM k=3 state (light grey = empty, light blue = middle, blue = top = class).", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_rooms_hmm")


if __name__ == "__main__":
    main()

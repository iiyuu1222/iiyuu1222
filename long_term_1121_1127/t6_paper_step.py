# -*- coding: utf-8 -*-
"""
Task 6: the same DBSCAN as t5 (paper method), but with windows that do NOT overlap (sliding step delta = w instead of 1).

Why: with delta = 1, two consecutive windows share w-1 of their w slots, so their features are almost equal and DBSCAN links
consecutive windows into chains in time. In the paper every room was measured separately, so a chain ended at the end of
each condition; one week of continuous data has no such breaks. With delta = w no two windows share a slot, so a cluster
can only be formed by windows that are similar without overlapping.
Everything else as in t5 (Eq. (1), IF with the preceding non-outlying slot, z(1) / z(2), eps = 4.0 and 9.92, min_samples = 3,
proxy label, noise left out of ARI/NMI). Window starts: slot 0, w, 2w, ... (16,800 // w windows).

Output: t6_paper_step.csv
"""
from common import *
from t5_paper_dbscan import WINDOWS, SLOT_S, EPS_PAPER, MIN_SAMPLES, FEATS, PAPER_DIM, prepare, features, window_labels, score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN


def main():
    t, X, versions, out = prepare()
    rows = []
    for w in WINDOWS:
        truth, date = window_labels(t, w)
        sel = np.arange(0, len(truth), w)
        for vname, P in versions.items():
            F = features(P, w)
            for f, _ in FEATS:
                Z = StandardScaler().fit_transform(F[f][sel])
                for rule, eps in (("paper", EPS_PAPER), ("scaled", EPS_PAPER * np.sqrt(Z.shape[1] / PAPER_DIM[f]))):
                    p = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(Z)
                    rows.append({"w": w, "minutes": w * SLOT_S / 60, "step": w, "IF": vname, "features": f, "dim": Z.shape[1],
                                 "eps_rule": rule, "eps": round(eps, 3), "windows": len(p),
                                 "scored_windows": int((truth[sel] != -9).sum()), "scored_active": int((truth[sel] == 1).sum()),
                                 **score(p, truth[sel], date[sel], w)})
                    r = rows[-1]
                    print(f"w={w:3d} {vname:4s} {f} eps={rule:6s} n={len(p):5d} clusters={r['clusters']:4d} noise={r['noise_ratio']:.3f} "
                          f"ARI/NMI={r['ARI']:.3f}/{r['NMI']:.3f} noise act/quiet={r['noise_rate_active']:.2f}/{r['noise_rate_quiet']:.2f} "
                          f"NMI_date={r['NMI_date']:.3f}", flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(HERE, "t6_paper_step.csv"), index=False)


if __name__ == "__main__":
    main()

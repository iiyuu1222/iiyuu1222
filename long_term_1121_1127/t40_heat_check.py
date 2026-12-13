# -*- coding: utf-8 -*-
"""
Task 40: are the numbers in the map colours (t30) sound? Checks with numbers. RSSI sheet only.

t30 colours a floor cell by the share of the links passing it that react. Its numbers were set by hand:
  CELL 4 map units (about 0.6 m), LAMBDA 12 (ellipse: d(c,a) + d(c,b) <= d(a,b) + 12, about 2 m),
  FLOOR_H 25 (about 4 m), MIN_LINKS 3, blue at or below 2 %. One map unit is about 0.16 m (read off the installation map).
This script checks them:
  [scale]   sizes of corridors and rooms in metres with 0.16 m per unit; link lengths.
  [fresnel] the physical width of a radio path (first Fresnel zone, 920 MHz LoRa band in Japan) against the ellipse.
  [cv]      leave one node pair out: colour the map from the OTHER links, read the colour along the left-out link, and see
            how well it tells WHEN that link reacts (AUC over the 10-min windows). Done for several ellipse widths; baselines:
            all other links (no place at all) and the links that share a node with it (nodes only, no ellipse).
            Windows: every 4th window (start every 2.4 min); class days 8:00-19:00, and the whole week.
            Both directions of the pair are left out (a->b and b->a run along the same path).
  [sens]    the band maps (as fig_where_bands) with other widths, floor heights, MIN_LINKS and cell sizes, against the
            t30 numbers: rank correlation of the cells (Spearman) and the top 3 places.
  [ref]     t30 = detector-based RTI (Yigitler et al. 2018, eqs. (12)-(15)) with equal link weights: compare with their
            1/A weights; share of cells coloured with the ellipse widths of the papers (fig_heat_width).
  [blue]    the colours at empty times with the current T, and the level that would keep 95 % / 99 % of them blue.
Outputs: t40_heat_check_numbers.txt, fig_heat_check.(png|pdf), fig_heat_width.(png|pdf)
Run: python t40_heat_check.py
"""
import os
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import t29_map as M
import t30_heat as H
import t31_patterns as P

OUT = os.path.join(M.HERE, "t40_heat_check_numbers.txt")
LINES = []
U = 0.16                      # metres per map unit (approximate)
F_HZ = 920e6                  # LoRa in Japan: 920 MHz band
WL = 299792458 / F_HZ         # wavelength, m


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def grid(cell):
    xs = np.arange(M.XLIM[0] + 40, M.XLIM[1], cell) + cell / 2
    ys = np.arange(M.YLIM[0], M.YLIM[1], cell) + cell / 2
    GX, GY = np.meshgrid(xs, ys)
    out = []
    for f in M.FLOORS:
        iy, ix = np.where(M.inside_building(GX, GY, f))
        out.append(np.c_[np.full(len(ix), f), GX[iy, ix], GY[iy, ix], iy, ix])
    C = np.vstack(out)
    return dict(xs=xs, ys=ys, floor=C[:, 0].astype(int), x=C[:, 1], y=C[:, 2], iy=C[:, 3].astype(int), ix=C[:, 4].astype(int))


def xyz(n, fh):
    d = M.NODES[int(n)]
    return np.array([d["x"], d["y"], (d["floor"] - 2) * fh])


def weights(links, G, lam, fh):
    Pt = np.c_[G["x"], G["y"], (G["floor"] - 2) * fh]
    W = np.zeros((len(links), len(Pt)), bool)
    for i, Lk in enumerate(links):
        a, b = map(int, str(Lk).split("-"))
        A, B = xyz(a, fh), xyz(b, fh)
        W[i] = np.linalg.norm(Pt - A, axis=1) + np.linalg.norm(Pt - B, axis=1) <= np.linalg.norm(A - B) + lam
    return W


def heat(W, r, ok, min_links):
    Wf = W.astype(np.float32)
    num = Wf.T @ np.nan_to_num(np.asarray(r, np.float32) * ok)
    den = Wf.T @ np.asarray(ok, np.float32)
    h = num / np.where(den > 0, den, np.nan)
    h[den < min_links] = np.nan
    return h


# ------------------------------------------------------------------ scale and Fresnel
def scale_and_fresnel(J):
    note("[scale] one map unit = about 0.16 m (read off the installation map, not surveyed)")
    L = M.load_layout() if hasattr(M, "load_layout") else None
    rows = []
    for s in (L or []):
        w, h = abs(s["x1"] - s["x0"]) * U, abs(s["y1"] - s["y0"]) * U
        rows.append((s["kind"], s.get("name", ""), s["id"], w, h))
    for kind in ("classroom", "corridor"):
        v = [r for r in rows if r[0] == kind]
        if v:
            short = np.array([min(r[3], r[4]) for r in v]); long_ = np.array([max(r[3], r[4]) for r in v])
            note(f"  {kind}: {len(v)} shapes; short side median {np.median(short):.1f} m (min {short.min():.1f}, max {short.max():.1f}); "
                 f"long side median {np.median(long_):.1f} m")
    for r in rows:
        if r[0] == "classroom" and r[1]:
            note(f"    {r[1]}: {r[3]:.1f} m x {r[4]:.1f} m")
    xs = [x for s in (L or []) for x in (s["x0"], s["x1"])]
    if xs:
        note(f"  building length west-east: {(max(xs) - min(xs)) * U:.0f} m")
    same, cross = [], []
    for Lk in J["links"]:
        a, b = map(int, str(Lk).split("-"))
        dd = np.linalg.norm(xyz(a, H.FLOOR_H) - xyz(b, H.FLOOR_H)) * U
        (same if M.NODES[a]["floor"] == M.NODES[b]["floor"] else cross).append(dd)
    same, cross = np.array(same), np.array(cross)
    note(f"  link length (straight, m): same floor {len(same)} links median {np.median(same):.1f} (min {same.min():.1f}, max {same.max():.1f}); "
         f"across floors {len(cross)} links median {np.median(cross):.1f} (min {cross.min():.1f}, max {cross.max():.1f})")
    note("")
    lam_m = H.LAMBDA * U
    note(f"[fresnel] wavelength at {F_HZ / 1e6:.0f} MHz = {WL:.3f} m; first Fresnel zone = ellipse with path excess wavelength/2 "
         f"= {WL / 2:.3f} m (= {WL / 2 / U:.1f} map units). t30 uses excess {H.LAMBDA:.0f} units = {lam_m:.2f} m "
         f"(= {lam_m / (WL / 2):.0f} x wavelength/2)")
    note("  half width of the ellipse at the middle of the link, b = sqrt(2 d e + e^2) / 2 (d = link length, e = excess):")
    for d in (5, 10, 15, 20, 30):
        bf = np.sqrt(2 * d * WL / 2 + (WL / 2) ** 2) / 2
        bt = np.sqrt(2 * d * lam_m + lam_m ** 2) / 2
        note(f"    d = {d:2d} m: first Fresnel zone +-{bf:.2f} m, t30 ellipse +-{bt:.2f} m")
    # a vertical link (one floor up, same place): how far from the node on its own floor does it reach?
    for fh in (19, 25, 31):
        h = fh * U
        r = ((h + lam_m) ** 2 - h ** 2) / (2 * (h + lam_m))
        note(f"  link straight up one floor (floor height {fh} units = {h:.1f} m): reaches cells within {r:.2f} m of each node")
    note("")


# ------------------------------------------------------------------ leave one pair out
def eval_windows(J):
    idx = np.arange(len(J["d"]))[::4]
    day = idx[np.isin(J["d"][idx], H.CLS) & (J["sec"][idx] >= 8 * 3600) & (J["sec"][idx] < 19 * 3600)]
    return {"class days 8:00-19:00": day, "whole week": idx}


def pairs_of(links):
    pos = {str(L): i for i, L in enumerate(links)}
    out, seen = [], set()
    for i, L in enumerate(links):
        a, b = str(L).split("-")
        key = tuple(sorted((int(a), int(b))))
        if key in seen:
            continue
        seen.add(key)
        out.append([i] + ([pos[f"{b}-{a}"]] if f"{b}-{a}" in pos else []))
    return out


def auc_per_link(pred, y, ok):
    """pred, y, ok: (windows, links) -> AUC per link (NaN when one class is missing)"""
    out = np.full(pred.shape[1], np.nan)
    for l in range(pred.shape[1]):
        m = ok[:, l] & np.isfinite(pred[:, l])
        if m.sum() < 20 or y[m, l].min() == y[m, l].max():
            continue
        out[l] = roc_auc_score(y[m, l], pred[m, l])
    return out


def cv(J, G):
    links = J["links"]
    prs = pairs_of(links)
    nodes = np.array([list(map(int, str(L).split("-"))) for L in links])
    lams = [2, 4, 8, 12, 16, 24, 32, 48, 80]
    res = {}
    for wname, idx in eval_windows(J).items():
        lab = J["lab"][idx]
        ok_all = lab >= 0
        r = (lab == 2).astype(np.float32)
        evalok = (lab == 0) | (lab == 2)          # "unsure" windows are not scored
        y = (lab == 2).astype(int)
        nw, nl = lab.shape
        preds = {}
        # baseline 1: all other links (no place)
        S, N = (r * ok_all).sum(1), ok_all.sum(1)
        g = np.full((nw, nl), np.nan)
        for p in prs:
            s = S - (r[:, p] * ok_all[:, p]).sum(1); n = N - ok_all[:, p].sum(1)
            for l in p:
                g[:, l] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        preds["all other links"] = g
        # baseline 2: links sharing a node (nodes only)
        nb = np.full((nw, nl), np.nan)
        for p in prs:
            a, b = nodes[p[0]]
            share = np.isin(nodes[:, 0], (a, b)) | np.isin(nodes[:, 1], (a, b))
            share[p] = False
            s = (r[:, share] * ok_all[:, share]).sum(1); n = ok_all[:, share].sum(1)
            for l in p:
                nb[:, l] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        preds["links sharing a node"] = nb
        # ellipses of several widths
        for lam in lams:
            W = weights(links, G, lam, H.FLOOR_H).astype(np.float32)           # (links, cells)
            num = (W.T @ (r * ok_all).T)                                          # (cells, windows)
            den = (W.T @ ok_all.astype(np.float32).T)
            pr = np.full((nw, nl), np.nan)
            for p in prs:
                c = W[p[0]] > 0
                n_ = num[c] - (W[p][:, c].T @ (r[:, p] * ok_all[:, p]).T)
                d_ = den[c] - (W[p][:, c].T @ ok_all[:, p].astype(np.float32).T)
                h = np.where(d_ >= 1, n_ / np.maximum(d_, 1), np.nan)
                with np.errstate(all="ignore"):
                    v = np.nanmean(h, axis=0)
                for l in p:
                    pr[:, l] = v
            preds[f"ellipse {lam} units ({lam * U:.1f} m)"] = pr
        A = {k: auc_per_link(v, y, evalok) for k, v in preds.items()}
        common = np.all([np.isfinite(a) for a in A.values()], axis=0)
        note(f"[cv] {wname}: {nw} windows, {nl} links, {len(prs)} node pairs; links scored by every predictor: {common.sum()}")
        note(f"     share of scored link-windows that react: {y[evalok].mean():.1%}")
        base = A["all other links"][common]
        for k, a in A.items():
            ac = a[common]
            note(f"  {k:34s} AUC median {np.median(ac):.3f}, mean {ac.mean():.3f}; better than 'all other links' on "
                 f"{np.mean(ac > base):.0%} of links (mean gain {np.mean(ac - base):+.3f})")
        res[wname] = (lams, {k: a[common] for k, a in A.items()})
        note("")
    return res


# ------------------------------------------------------------------ pairs of links
def pairs_check(J, G):
    """Do two links react together more when their paths cross than when they are far apart (no shared node)?
    Per pair of links: correlation over the windows of the two 0/1 reaction series (phi), raw and after taking out
    the mean of all links in each window (the common rhythm of the day: breaks, nights)."""
    links = J["links"]
    nodes = np.array([list(map(int, str(L).split("-"))) for L in links])
    Wn = weights(links, G, 4, H.FLOOR_H)
    Ww = weights(links, G, 12, H.FLOOR_H)
    keep = {}
    On = (Wn.astype(np.int32) @ Wn.T.astype(np.int32)) > 0
    Ow = (Ww.astype(np.int32) @ Ww.T.astype(np.int32)) > 0
    for wname, idx in eval_windows(J).items():
        lab = J["lab"][idx]
        ok = lab >= 0
        r = np.where(ok, (lab == 2).astype(float), np.nan)
        gm = np.nanmean(r, axis=1, keepdims=True)
        out = {}
        for adj, X in (("raw", r), ("day rhythm taken out", r - gm)):
            nl = X.shape[1]
            C = np.full((nl, nl), np.nan)
            for a in range(nl):
                for b in range(a + 1, nl):
                    m = np.isfinite(X[:, a]) & np.isfinite(X[:, b])
                    if m.sum() < 50 or X[m, a].std() == 0 or X[m, b].std() == 0:
                        continue
                    C[a, b] = np.corrcoef(X[m, a], X[m, b])[0, 1]
            groups = {}
            for a in range(nl):
                for b in range(a + 1, nl):
                    if not np.isfinite(C[a, b]):
                        continue
                    sa, sb = set(nodes[a]), set(nodes[b])
                    k = len(sa & sb)
                    if k == 2:
                        g = "same two nodes (a->b and b->a)"
                    elif k == 1:
                        g = "one node shared"
                    elif On[a, b]:
                        g = "no shared node, paths cross (0.6 m ellipses overlap)"
                    elif Ow[a, b]:
                        g = "no shared node, paths near (2 m ellipses overlap)"
                    else:
                        g = "no shared node, far apart"
                    groups.setdefault(g, []).append(C[a, b])
            out[adj] = groups
        note(f"[pairs] {wname}: correlation of the reaction series of two links (pairs of directed links)")
        order = ["same two nodes (a->b and b->a)", "one node shared", "no shared node, paths cross (0.6 m ellipses overlap)",
                 "no shared node, paths near (2 m ellipses overlap)", "no shared node, far apart"]
        for g in order:
            v0, v1 = np.array(out["raw"].get(g, [])), np.array(out["day rhythm taken out"].get(g, []))
            if len(v0):
                note(f"  {g:52s} pairs {len(v0):5d}: raw median {np.median(v0):.3f} (mean {v0.mean():.3f}); "
                     f"day rhythm taken out median {np.median(v1):.3f} (mean {v1.mean():.3f})")
                keep.setdefault(wname, {})[g] = (np.median(v0), np.median(v1), len(v0))
        note("")
    return keep


# ------------------------------------------------------------------ sensitivity of the band maps
def band_maps(J, W, ml):
    out = []
    for name, spans, days in P.bands():
        rr, ok = H.band_rates(J, P.mask_of(J, spans, days))
        out.append((name, heat(W, rr, ok, ml)))
    return out


def tops(G, h, n=3):
    P._PC.clear()
    return [k for k, _ in P.top_places(G, h, n)]


def nearest_cells(G0, G1):
    """for every cell of G0, the index of the nearest cell of G1 on the same floor"""
    out = np.zeros(len(G0["x"]), int)
    for f in M.FLOORS:
        i0 = np.where(G0["floor"] == f)[0]; i1 = np.where(G1["floor"] == f)[0]
        d = (G0["x"][i0, None] - G1["x"][None, i1]) ** 2 + (G0["y"][i0, None] - G1["y"][None, i1]) ** 2
        out[i0] = i1[np.argmin(d, axis=1)]
    return out


def sens(J):
    G0 = grid(H.CELL)
    W0 = weights(J["links"], G0, H.LAMBDA, H.FLOOR_H)
    base = band_maps(J, W0, H.MIN_LINKS)
    T0 = [tops(G0, h) for _, h in base]
    note(f"[sens] t30 numbers: CELL {H.CELL:.0f}, LAMBDA {H.LAMBDA:.0f}, FLOOR_H {H.FLOOR_H:.0f}, MIN_LINKS {H.MIN_LINKS}")
    for (name, h), t in zip(base, T0):
        note(f"  {name}: top 3 = {' / '.join(t)}")
    variants = [("width 1 m (LAMBDA 6)", dict(lam=6)), ("width 3 m (LAMBDA 18)", dict(lam=18)),
                ("width 4 m (LAMBDA 24)", dict(lam=24)), ("width 0.6 m (LAMBDA 4)", dict(lam=4)),
                ("floor height 3 m (19)", dict(fh=19)), ("floor height 5 m (31)", dict(fh=31)),
                ("MIN_LINKS 1", dict(ml=1)), ("MIN_LINKS 5", dict(ml=5)),
                ("cell 0.3 m (2)", dict(cell=2)), ("cell 1.3 m (8)", dict(cell=8))]
    rows = []
    for vname, kw in variants:
        cell, lam, fh, ml = kw.get("cell", H.CELL), kw.get("lam", H.LAMBDA), kw.get("fh", H.FLOOR_H), kw.get("ml", H.MIN_LINKS)
        G = grid(cell) if cell != H.CELL else G0
        W = weights(J["links"], G, lam, fh)
        maps = band_maps(J, W, ml)
        cov = np.mean(W.sum(0) >= ml)
        rhos, same3, first = [], [], []
        for (name, h0), (_, h1), t0 in zip(base, maps, T0):
            h1g = h1[nearest_cells(G0, G)] if G is not G0 else h1
            m = np.isfinite(h0) & np.isfinite(h1g)
            rhos.append(spearmanr(h0[m], h1g[m])[0])
            t1 = tops(G, h1)
            same3.append(len(set(t0) & set(t1)))
            first.append(t0[0] == t1[0])
        rows.append((vname, rhos, same3, first, cov))
        note(f"  {vname:24s} cells coloured {cov:.1%} (t30 {np.mean(W0.sum(0) >= H.MIN_LINKS):.1%}); Spearman per band "
             + " ".join(f"{x:.2f}" for x in rhos) + f"; top 3 shared " + " ".join(str(x) for x in same3)
             + f"; same top place in {sum(first)}/{len(first)} bands")
    note("  (bands in order: " + " / ".join(n for n, _ in base) + ")")
    note("")
    return [n for n, _ in base], rows


# ------------------------------------------------------------------ the formula of detector-based RTI
def refweight(J):
    """t30 colour = detector-based RTI (Yigitler et al., arXiv:1604.03083, eqs. (12)-(15)) with the same weight for every
    link. Their weight is 1/A (A = area of the link's ellipse): here A = number of cells the link passes. Compare the
    two, and the share of cells that get a colour with the ellipse widths of the papers."""
    G = grid(H.CELL)
    W = weights(J["links"], G, H.LAMBDA, H.FLOOR_H)
    A = W.sum(1).astype(float)
    note(f"[ref] detector-based RTI weight 1/A: cells per link median {np.median(A):.0f} (min {A.min():.0f}, max {A.max():.0f})")
    base, rows = [], []
    for name, spans, days in P.bands():
        rr, ok = H.band_rates(J, P.mask_of(J, spans, days))
        h0 = heat(W, rr, ok, H.MIN_LINKS)
        Wa = W * (1.0 / A)[:, None]
        num = Wa.T @ np.nan_to_num(rr * ok); den = Wa.T @ ok.astype(float)
        h1 = num / np.where(den > 0, den, np.nan)
        h1[W.astype(float).T @ ok.astype(float) < H.MIN_LINKS] = np.nan
        m = np.isfinite(h0) & np.isfinite(h1)
        t0, t1 = tops(G, h0), tops(G, h1)
        note(f"  {name}: Spearman equal vs 1/A {spearmanr(h0[m], h1[m])[0]:.3f}; top 3 equal {' / '.join(t0)}; 1/A {' / '.join(t1)}")
    lam_w = WL / 2
    for nm, lam_m in (("VRTI lambda 0.1 ft = 0.03 m", 0.03048), ("first Fresnel zone 0.16 m", lam_w),
                      ("detector-based RTI 15.625 cm at 2.4425 GHz, scaled by wavelength to 920 MHz", 0.15625 / (299792458 / 2.4425e9) * WL),
                      ("t30", H.LAMBDA * U)):
        Wv = weights(J["links"], G, lam_m / U, H.FLOOR_H)
        n = Wv.sum(0)
        note(f"  width {nm} ({lam_m:.3f} m = {lam_m / U:.2f} units): cells passed by >= 3 links {np.mean(n >= 3):.1%}, by >= 1 link {np.mean(n >= 1):.1%}")
    note("")


# ------------------------------------------------------------------ blue level
def blue(J):
    G = grid(H.CELL)
    W = weights(J["links"], G, H.LAMBDA, H.FLOOR_H)
    note(f"[blue] cells at empty times with the current T (blue at or below {H.QUIET:.0%} in t30)")
    quiet = {}
    for name, spans, days in P.bands():
        rr, ok = H.band_rates(J, P.mask_of(J, spans, days))
        h = heat(W, rr, ok, H.MIN_LINKS)
        v = h[np.isfinite(h)]
        quiet[name] = v
        note(f"  {name}: median {np.median(v):.2%}, <= 2 % {np.mean(v <= 0.02):.0%}, p95 {np.percentile(v, 95):.1%}, "
             f"p99 {np.percentile(v, 99):.1%}, max {v.max():.1%}")
    qn = [n for n in quiet if n.startswith("夜") or n.startswith("土日")]
    for q in (95, 99):
        lv = max(np.percentile(quiet[n], q) for n in qn)
        note(f"  level keeping {q} % of the cells of both empty bands blue: {lv:.1%}; then the share of cells above it: "
             + ", ".join(f"{n.split('（')[0]} {np.mean(quiet[n] > lv):.0%}" for n in quiet))
    note("")


def figure(res, pc, sens_out):
    import matplotlib.pyplot as plt
    M._font()
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.2), gridspec_kw=dict(width_ratios=[1.1, 0.75, 1]))
    ax = axs[0]
    for (wname, (lams, A)), col in zip(res.items(), ("#c2410c", "#257de0")):
        y = [np.median(A[k]) for k in A if k.startswith("ellipse")]
        ax.plot(np.array(lams) * U, y, "o-", color=col, lw=2, label=f"だ円（{ '授業日 8:00〜19:00' if wname.startswith('class') else '1 週間すべて'}）")
        ax.axhline(np.median(A["all other links"]), color=col, ls="--", lw=1.2)
        ax.axhline(np.median(A["links sharing a node"]), color=col, ls=":", lw=1.5)
    ax.axvline(H.LAMBDA * U, color="#555555", lw=1)
    ax.text(H.LAMBDA * U, ax.get_ylim()[1], " 今の 2 m", va="top", fontsize=10, color="#555555")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.6, 1, 2, 4, 8, 13]); ax.set_xticklabels(["0.3", "0.6", "1", "2", "4", "8", "13"])
    ax.set_xlabel("だ円の太さ（2 台までの距離の合計が「2 台の間＋この長さ」以下、m）")
    ax.set_ylabel("当てる力（AUC の中央値）\n0.5＝当てずっぽう、1＝全部当たる")
    ax.set_title("① 1 本を抜き、ほかのリンクで描いた地図から\nその 1 本がいつ反応するかを当てる", fontsize=12)
    ax.plot([], [], "k--", lw=1.2, label="場所を使わない（ほかの全リンクの平均）")
    ax.plot([], [], "k:", lw=1.5, label="ノードだけ（同じノードを使うリンクの平均）")
    ax.legend(fontsize=9, loc="center", bbox_to_anchor=(0.6, 0.57), framealpha=0.95)
    ax = axs[1]
    d = pc["class days 8:00-19:00"]
    ks = ["one node shared", "no shared node, paths cross (0.6 m ellipses overlap)",
          "no shared node, paths near (2 m ellipses overlap)", "no shared node, far apart"]
    lab = ["ノードを 1 つ\n共有する", "ノードは別、\n線が交わる", "ノードは別、\n線が近い（2 m）", "ノードは別、\n遠い"]
    vals = [round(float(d[k][1]), 3) + 0.0 for k in ks]
    ax.bar(range(4), vals, color=["#7a5195", "#c2410c", "#f59e5b", "#9a9a9a"], width=0.65)
    for i, k in enumerate(ks):
        ax.text(i, vals[i] + (0.002 if vals[i] >= 0 else -0.002), f"{vals[i]:+.3f}\n({d[k][2]} 組)", ha="center",
                va="bottom" if vals[i] >= 0 else "top", fontsize=9)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=10)
    ax.set_ylim(-0.045, 0.06)
    ax.set_ylabel("2 本の反応の相関（中央値、1 日のリズムを除く）")
    same = d.get("same two nodes (a->b and b->a)")
    ax.set_title("② 2 本のリンクは一緒に反応するか\n（授業日 8:00〜19:00）", fontsize=12)
    if same:
        ax.text(0.02, 0.97, f"同じ 2 台の往復（a→b と b→a）は {same[1]:+.2f}", transform=ax.transAxes, fontsize=9, va="top",
                color="#555555")
    ax = axs[2]
    bands, rows = sens_out
    Z = np.array([r[1] for r in rows])
    im = ax.imshow(Z, cmap="RdYlGn", vmin=0.5, vmax=1, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=8)
    JA = {"width 1 m (LAMBDA 6)": "だ円の太さ 1 m", "width 3 m (LAMBDA 18)": "だ円の太さ 3 m", "width 4 m (LAMBDA 24)": "だ円の太さ 4 m",
          "width 0.6 m (LAMBDA 4)": "だ円の太さ 0.6 m", "floor height 3 m (19)": "階の高さ 3 m", "floor height 5 m (31)": "階の高さ 5 m",
          "MIN_LINKS 1": "色をつける本数 1 本〜（灰色が減るだけ）", "MIN_LINKS 5": "色をつける本数 5 本〜（灰色が増えるだけ）", "cell 0.3 m (2)": "マス 0.3 m", "cell 1.3 m (8)": "マス 1.3 m"}
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([JA.get(r[0], r[0]) for r in rows], fontsize=10)
    ax.set_xticks(range(len(bands))); ax.set_xticklabels([b.split("（")[0] for b in bands], rotation=30, ha="right", fontsize=10)
    ax.set_title("③ 数を変えたときの地図と、今の地図の似かた\n（マスの順位の相関、1＝同じ並び）", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.text(0.01, 0.99, "地図の色のつくり方の数は妥当か（t40）", fontsize=15, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(M.HERE, f"fig_heat_check.{ext}"), dpi=150)
    plt.close(fig)


def fig_width(J):
    """the cells that get a colour (passed by >= MIN_LINKS links) with the ellipse widths of the papers and of t30"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    M._font()
    G = grid(H.CELL)
    PX, PY = (-336, 286), (76, -114)
    rows = [("VRTI の論文の値（λ＝0.1 ft＝0.03 m、2.4 GHz）", 0.03048),
            ("第 1 フレネルゾーン（920 MHz、波長の半分＝0.16 m）", WL / 2),
            ("検出器型 RTI の論文の値を波長で 920 MHz に直した値（0.42 m）", 0.15625 / (299792458 / 2.4425e9) * WL),
            ("今の地図（t30、12 目盛り＝1.92 m）", H.LAMBDA * U)]
    fig = plt.figure(figsize=(18, 11.5))
    im = None
    for r, (title, lam_m) in enumerate(rows):
        W = weights(J["links"], G, lam_m / U, H.FLOOR_H)
        n = W.sum(0).astype(float)
        y0 = 0.70 - r * 0.215
        fig.text(0.01, y0 + 0.19, f"{title}：色がつくマス {np.mean(n >= H.MIN_LINKS):.1%}", fontsize=13, va="bottom")
        for i, f in enumerate((4, 3, 2)):
            ax = fig.add_axes([0.01 + i * 0.33, y0, 0.32, 0.18])
            M.draw_plan(ax, f, names=False, mute=True, fs=6)
            ax.set_xlim(*PX); ax.set_ylim(*PY); ax.set_aspect("equal"); ax.axis("off")
            ax.text(PX[0] + 2, PY[1] + 4, f"{f}F", fontsize=11, va="top")
            v = np.where(n >= H.MIN_LINKS, n, np.nan)
            im = ax.imshow(H.to_image(G, v, f), extent=H.extent(G), cmap="Purples", vmin=-8, vmax=30, alpha=0.85, zorder=6,
                           interpolation="nearest")
            u = np.where((n > 0) & (n < H.MIN_LINKS), 1.0, np.nan)
            ax.imshow(H.to_image(G, u, f), extent=H.extent(G), cmap=ListedColormap(["#9a9a9a"]), alpha=0.6, zorder=6,
                      interpolation="nearest")
            M.draw_nodes_plan(ax, f, size=70, fs=6)
    cx = fig.add_axes([0.35, 0.035, 0.3, 0.012])
    cb = fig.colorbar(im, cax=cx, orientation="horizontal")
    cb.ax.set_xlim(3, 30)            # the scale starts below 3 only so that 3-link cells are not white; show 3-30
    cb.set_ticks([3, 5, 10, 15, 20, 25, 30])
    cb.set_label("1 つのマスを通るリンクの数（灰色＝1〜2 本、白＝0 本：どちらも色をつけない）", fontsize=10)
    fig.text(0.01, 0.985, "だ円の太さ λ を論文の値にすると、建物のどこに色がつくか（ノード 18 台、リンク 165 本）", fontsize=16, va="top")
    fig.text(0.01, 0.955, "論文の実験はノードがもっと密（VRTI：34 台で約 72 m²）。ここは 18 台で 3 階分（1 階あたり約 1,500 m²）なので、"
                          "細いだ円ではリンクの線のすぐそばにしか色がつかない。", fontsize=10.5, va="top", color="#444444")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(M.HERE, f"fig_heat_width.{ext}"), dpi=150)
    plt.close(fig)


def main():
    J = H.judgement()
    scale_and_fresnel(J)
    res = cv(J, grid(H.CELL))
    pc = pairs_check(J, grid(H.CELL))
    s = sens(J)
    refweight(J)
    blue(J)
    figure(res, pc, s)
    fig_width(J)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()

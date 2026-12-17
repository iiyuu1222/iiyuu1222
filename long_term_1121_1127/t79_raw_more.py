"""
t79: more facts about the raw RSSI (three weeks, 36-s samples, RSSI sheet only). Not covered by t54-t59:
  1. the values themselves: steps, range, how close the links are to the weakest value ever received
  2. missing samples (nothing received in 36 s): how often, which links, and whether more are lost when people are in
     the building (weekday daytime) than at the same hours on the weekend
  3. how much a floor costs: mean RSSI of each node pair against the distance on the map and the number of floors between
     the two nodes (least squares: RSSI = a + b log10(distance) + c x floors)
  4. the two directions of a pair (A->B and B->A): same level? do they react at the same moments?
  5. which way people move the value: weekday daytime (9:00-18:40 class days) median minus the weekend daytime median
     of the same link, and inside the 3 rooms with a node: class periods minus no-booking periods
  6. slow drift: the median of 2:00-5:00 every night for 21 nights
The 148 links usable in all three weeks are used unless said otherwise.

Output fig_raw_more (.png/.pdf), t79_raw_more_numbers.txt, t79_raw_links.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t79_raw_more_numbers.txt"))
WEEKENDS = [d for d in sum(W.WEEKS.values(), []) if d not in W.CLASS_DAYS]


def pct(x):
    return f"{100 * x:.2f} %"


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    d, s = J["d"], J["sec"]
    use = np.where(J["all"])[0]
    links = [str(l) for l in J["links"][use]]
    R = X[links].values.astype(float)
    nodes = pd.read_csv(os.path.join(W.HERE, "building_nodes.csv")).set_index("node")
    # 1. values
    allv = X.values.astype(float)
    f = allv[np.isfinite(allv)]
    N(f"[1] all {X.shape[1]} columns: values are whole dBm (1 dB steps), {int(f.min())} to {int(f.max())} dBm, median {np.median(f):.0f}; "
      f"share of received values at -100 dBm or weaker {pct((f <= -100).mean())}")
    med = np.nanmedian(R, 0)
    N(f"[1] 148 links: link medians {med.min():.0f} to {med.max():.0f} dBm (quartiles {np.percentile(med, 25):.0f}, {np.percentile(med, 75):.0f}); "
      f"links with median -95 dBm or weaker {int((med <= -95).sum())}")
    # 2. missing samples
    miss = np.isnan(R)
    day_t = (s >= W.hm("09:00")) & (s < W.hm("18:40"))
    wkd = np.isin(d, W.CLASS_DAYS)
    wke = np.isin(d, WEEKENDS)
    night = (s >= W.hm("02:00")) & (s < W.hm("05:00"))
    N(f"[2] missing share (148 links): all {pct(miss.mean())}; weekday daytime {pct(miss[wkd & day_t].mean())}, "
      f"weekend daytime {pct(miss[wke & day_t].mean())}, nights {pct(miss[night].mean())}")
    lm_wd, lm_we = miss[wkd & day_t].mean(0), miss[wke & day_t].mean(0)
    weak = med <= -95
    N(f"[2] links where weekday daytime loses more than weekend daytime: {int((lm_wd > lm_we).sum())} of 148; "
      f"weak links (median <= -95 dBm, {int(weak.sum())}): weekday daytime {pct(lm_wd[weak].mean())}, weekend daytime {pct(lm_we[weak].mean())}; "
      f"other links: {pct(lm_wd[~weak].mean())}, {pct(lm_we[~weak].mean())}")
    hours = np.arange(24)
    hr = (s // 3600).astype(int)
    miss_h = pd.DataFrame({"weekday": [miss[wkd & (hr == h)].mean() for h in hours],
                           "weekend": [miss[wke & (hr == h)].mean() for h in hours]}, index=hours)
    # 3. floors and distance (pairs: mean over both directions where available, all columns with data)
    pairs = []
    for c in X.columns:
        a, b = (int(x) for x in str(c).split("-"))
        v = X[c].values.astype(float)
        if np.isfinite(v).mean() < 0.05:
            continue
        pa, pb = nodes.loc[a], nodes.loc[b]
        dist = float(np.hypot(pa.x - pb.x, pa.y - pb.y))
        pairs.append(dict(link=c, a=a, b=b, floors=abs(int(pa.floor) - int(pb.floor)), dist=dist, mean=np.nanmean(v),
                          received=np.isfinite(v).mean()))
    P = pd.DataFrame(pairs)
    m = P.dist > 0
    A = np.c_[np.ones(m.sum()), np.log10(P.dist[m]), P.floors[m]]
    coef, *_ = np.linalg.lstsq(A, P["mean"][m], rcond=None)
    pred = A @ coef
    r2 = 1 - ((P["mean"][m] - pred) ** 2).sum() / ((P["mean"][m] - P["mean"][m].mean()) ** 2).sum()
    N(f"[3] {len(P)} directed links with >= 5 % of samples received: mean RSSI = {coef[0]:.1f} {coef[1]:+.1f} log10(distance) "
      f"{coef[2]:+.1f} x floors (R2 {r2:.3f}); i.e. each floor between the nodes costs {-coef[2]:.1f} dB, ten times the distance costs {-coef[1]:.1f} dB")
    for k in (0, 1, 2):
        z = P[P.floors == k]
        N(f"[3]   {k} floor(s) apart: {len(z)} links, mean RSSI {z['mean'].mean():.1f} dBm, received {pct(z.received.mean())}")
    allpairs = [(a, b) for a in nodes.index for b in nodes.index if a < b]
    for k in (0, 1, 2):
        tot = [p for p in allpairs if abs(int(nodes.loc[p[0]].floor) - int(nodes.loc[p[1]].floor)) == k]
        got = {tuple(sorted((r.a, r.b))) for r in P.itertuples() if r.floors == k}
        N(f"[3]   node pairs {k} floor(s) apart that hear each other (either way): {len(got)} of {len(tot)}")
    # 4. the two directions
    lab = J["lab"][:, use]
    idx = {l: i for i, l in enumerate(links)}
    rec, dlev = [], []
    for l in links:
        a, b = l.split("-")
        r_ = f"{b}-{a}"
        if r_ in idx and int(a) < int(b):
            i, j = idx[l], idx[r_]
            dlev.append(np.nanmedian(R[:, i]) - np.nanmedian(R[:, j]))
            mm = wkd & day_t & (lab[:, i] >= 0) & (lab[:, j] >= 0)
            li, lj = (lab[mm, i] == 2).astype(float), (lab[mm, j] == 2).astype(float)   # 2 = reaction (SD > 1.1 T)
            both = (li == 1) & (lj == 1)
            either = (li == 1) | (lj == 1)
            vi, vj = J["v"][mm, i].astype(float), J["v"][mm, j].astype(float)
            rec.append(dict(link=l, back=r_, level_diff=dlev[-1], same_moment=both.sum() / max(1, either.sum()),
                            chance=(li.mean() * lj.mean()) / max(1e-9, (li.mean() + lj.mean() - li.mean() * lj.mean())),
                            sd_corr=np.corrcoef(np.log(vi), np.log(vj))[0, 1]))
    Q = pd.DataFrame(rec)
    N(f"[4] {len(Q)} pairs usable both ways: |A->B minus B->A| median {np.median(np.abs(Q.level_diff)):.1f} dB "
      f"(>= 3 dB in {int((np.abs(Q.level_diff) >= 3).sum())}); weekday daytime: when either way reacts, both react together "
      f"{pct(Q.same_moment.mean())} (if independent {pct(Q.chance.mean())}); correlation of the 10-min SD of the two ways {Q.sd_corr.median():.3f} (median)")
    # 5. which way people move the value
    eff = np.nanmedian(R[wkd & day_t], 0) - np.nanmedian(R[wke & day_t], 0)
    N(f"[5] weekday daytime median minus weekend daytime median, 148 links: lower on weekdays {int((eff < 0).sum())}, higher "
      f"{int((eff > 0).sum())}, same {int((eff == 0).sum())}; median {np.median(eff):+.1f} dB, range {eff.min():+.0f} to {eff.max():+.0f} dB")
    meta, F, names = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    n = len(names) // 3
    inroom = {"5251": 9, "5351": 13, "5451": 16}
    for room, node in inroom.items():
        cols = [i for i, l in enumerate(links) if str(node) in l.split("-")]
        lev = F[:, n:2 * n][:, cols]
        y = Y[room]
        diff = np.nanmean(lev[y == 1], 0) - np.nanmean(lev[y == 0], 0)
        N(f"[5] {room} (node {node} inside), its {len(cols)} links: class period minus no-booking period (both against the same "
          f"morning): median {np.median(diff):+.2f} dB, lower in class {int((diff < 0).sum())} of {len(cols)}")
    # 6. drift
    days = sum(W.WEEKS.values(), [])
    nightly = np.array([np.nanmedian(R[(d == dd) & night], 0) for dd in days])
    rng = np.nanmax(nightly, 0) - np.nanmin(nightly, 0)
    first, last = np.nanmean(nightly[:3], 0), np.nanmean(nightly[-3:], 0)
    N(f"[6] nightly (2:00-5:00) median over 21 nights, 148 links: range median {np.median(rng):.1f} dB, >= 3 dB in {int((rng >= 3).sum())} links, "
      f">= 5 dB in {int((rng >= 5).sum())}; last 3 nights minus first 3 nights median {np.nanmedian(last - first):+.1f} dB "
      f"(|change| >= 2 dB in {int((np.abs(last - first) >= 2).sum())} links)")
    L = pd.DataFrame(dict(link=links, median_dbm=med, missing_weekday_day=lm_wd, missing_weekend_day=lm_we, weekday_minus_weekend_db=eff,
                          night_range_db=rng, last_minus_first_night_db=last - first))
    L.to_csv(os.path.join(W.HERE, "t79_raw_links.csv"), index=False, float_format="%.4f")
    figure(f, miss_h, P, coef, Q, eff, nightly, days)
    N.save()


def figure(f, miss_h, P, coef, Q, eff, nightly, days):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    a_ = ax[0, 0]
    vals, cnt = np.unique(f, return_counts=True)
    a_.bar(vals, cnt / cnt.sum() * 100, 0.8, color="#2f6db3")
    a_.set_xlabel("受信の強さ（dBm、1 dB きざみ）"); a_.set_ylabel("割合（%）")
    a_.set_title("(a) 受けた値の分布（全リンク、3週間）", fontsize=11, loc="left")
    a_ = ax[0, 1]
    a_.plot(miss_h.index, 100 * miss_h.weekday, "-o", color="#d0632b", ms=4, label="平日（授業日）")
    a_.plot(miss_h.index, 100 * miss_h.weekend, "-o", color="#9aa4b1", ms=4, label="土日")
    a_.set_xticks(range(0, 24, 3)); a_.set_xlabel("時刻"); a_.set_ylabel("受け取れなかった割合（%）")
    a_.legend(frameon=False)
    a_.set_title("(b) 受け取れなかったサンプル（148リンク）", fontsize=11, loc="left")
    a_ = ax[0, 2]
    cols = {0: "#2f6db3", 1: "#e8a33c", 2: "#d0632b"}
    for k in (0, 1, 2):
        z = P[(P.floors == k) & (P.dist > 0)]
        a_.scatter(z.dist, z["mean"], s=16, color=cols[k], label=f"{k}階はなれている（{len(z)}本）" if k else f"同じ階（{len(z)}本）")
        xx = np.linspace(max(5, P.dist[P.dist > 0].min()), P.dist.max(), 50)
        a_.plot(xx, coef[0] + coef[1] * np.log10(xx) + coef[2] * k, color=cols[k], lw=1.5)
    a_.set_xscale("log"); a_.set_xlabel("地図の上の水平の距離（地図の単位、対数）"); a_.set_ylabel("平均の受信の強さ（dBm）")
    a_.legend(frameon=False, fontsize=9)
    a_.set_title(f"(c) 距離と階：1階ごとに {-coef[2]:.1f} dB 下がる", fontsize=11, loc="left")
    a_ = ax[1, 0]
    a_.hist(Q.level_diff, bins=np.arange(-15.5, 16, 1), color="#2f6db3")
    a_.set_xlabel("A→B の中央値 − B→A の中央値（dB）"); a_.set_ylabel("組の数")
    a_.set_title(f"(d) 2つの向きの違い（{len(Q)}組）", fontsize=11, loc="left")
    a_ = ax[1, 1]
    a_.hist(eff, bins=np.arange(-8.5, 9, 1), color="#d0632b")
    a_.axvline(0, color="#111111", lw=1)
    a_.set_xlabel("平日の昼の中央値 − 土日の昼の中央値（dB）"); a_.set_ylabel("リンクの数")
    a_.set_title("(e) 人がいると値は上がるか下がるか（148リンク）", fontsize=11, loc="left")
    a_ = ax[1, 2]
    rng = np.nanmax(nightly, 0) - np.nanmin(nightly, 0)
    a_.hist(rng, bins=np.arange(-0.5, 15.5, 1), color="#8e3b8e")
    a_.set_xlabel("21夜の夜（2〜5時）の中央値の、最大 − 最小（dB）"); a_.set_ylabel("リンクの数")
    a_.set_title(f"(f) 夜の値は日によってどれだけ動くか（中央値 {np.median(rng):.0f} dB）", fontsize=11, loc="left")
    for a_ in ax.ravel():
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_raw_more")


if __name__ == "__main__":
    main()

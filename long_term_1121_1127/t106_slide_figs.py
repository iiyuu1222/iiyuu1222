"""
t106: two figures for the seminar slides that explain the processed input of the machine learning, drawn exactly as
the method is now (36-s samples, 10-min windows of 17 samples moved by one sample, SD from the samples received
(>= 5 of 17, floored at 0.3 dB), one T per link = the 99th percentile of the SD of the weekend daytime windows;
for pattern ① T comes from the weekends of the training weeks 1 and 2 only, the bars are counted on test week 3).
Example link 9->8 (node 9 inside classroom 5251 -> node 8 in the 2nd-floor central corridor). No titles (the slide has
them); large labels.

  fig_slide_threshold   left: share of the windows whose SD is above T, weekend days 9:00-18:40 against the weekday
                        periods 1-5; right: the SD through a class day (12/9 Wed) and a Sunday (12/6) against T
  fig_slide_three       the three values of one window on 12/9: 揺れ = log(SD/T) of the window, 強さの変化 = window
                        mean minus the 7:00-8:30 median of the same day, 直前の10分の揺れ = 揺れ of the window just before

  fig_slide_multiroom   the building seen from the side: the links of the 148 that pass over classroom 5251, red when the
                        link also passes over another of the 12 rooms, grey when 5251 is the only one (t100 geometry);
                        rooms 5251, 5351, 5451 in yellow

  fig_slide_threshold_ts the right panel of fig_slide_threshold alone (for a 3-minute talk with fewer slides)

Output fig_slide_threshold, fig_slide_threshold_ts, fig_slide_three, fig_slide_multiroom (.png/.pdf),
t106_slide_figs_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
from common import save

mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t106_slide_figs_numbers.txt"))
LINK = "9-8"
DAY, SUN = "2026-12-09", "2026-12-06"
ORANGE, BLUE, GREEN = "#E46C0A", "#2F6DB3", "#054E3C"


def threshold_fig(plt, d, sec, sd, T, wk, cl):
    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 3.9), gridspec_kw=dict(width_ratios=[0.8, 1.5], wspace=0.28))
    a = ax[0]
    shares = [100 * (sd[cl] > T).mean(), 100 * (sd[wk] > T).mean()]
    a.barh([1, 0], shares, color=[ORANGE, BLUE], height=0.55)
    for yy, v in zip([1, 0], shares):
        a.text(v + 1.0, yy, f"{v:.2f} %", va="center", fontsize=15)
    a.set_yticks([1, 0])
    a.set_yticklabels(["第3週の平日の\n授業時間（1〜5限）", "第3週の土日の昼\n（T には使っていない）"], fontsize=13)
    a.set_xlim(0, 75)
    a.set_xticks([0, 20, 40, 60]); a.set_xticklabels(["0", "20", "40", "60 %"], fontsize=12)
    a.set_xlabel("$\\sigma$ が $T$ を超えたウィンドウの割合", fontsize=13)
    a.set_ylim(-0.6, 1.6)
    b = ax[1]
    for day, col, lab in ((DAY, ORANGE, "12/9（水）授業日"), (SUN, BLUE, "12/6（日）")):
        m = (d == day) & (sec >= W.hm("08:00")) & (sec <= W.hm("14:00"))
        hh = sec[m] / 3600
        b.plot(hh, sd[m], color=col, lw=1.8, label=lab)
        if day == DAY:
            b.fill_between(hh, T, sd[m], where=sd[m] > T, color=col, alpha=0.25, lw=0)
    b.axhline(T, color="#111111", lw=2.0, ls=(0, (5, 3)), label=f"$T$＝{T:.2f} dB")
    for p in (1, 2, 3):
        s0, s1 = (W.hm(v) / 3600 for v in W.PERIODS[p])
        s1 = min(s1, 14.0)
        b.axvspan(s0, s1, color="#E6E6E6", zorder=0, lw=0)
        b.text((s0 + s1) / 2, 7.6, f"{p}限", ha="center", va="top", fontsize=12.5, color="#444444")
    b.set_yscale("log")
    b.set_ylim(0.25, 8)
    b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([0.3, 0.5, 1, 2, 4]); b.set_yticklabels(["0.3", "0.5", "1", "2", "4"], fontsize=12)
    b.set_xticks(range(8, 15)); b.set_xticklabels([f"{h}:00" for h in range(8, 15)], fontsize=12)
    b.set_xlim(8, 14)
    b.set_ylabel("ウィンドウの標準偏差 $\\sigma$ [dB]", fontsize=13)
    b.legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=3, handlelength=2.6)
    for a_ in ax:
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.87, bottom=0.17)
    save(fig, "fig_slide_threshold")
    plt.close(fig)


def threshold_ts_fig(plt, d, sec, sd, T):
    from matplotlib.ticker import NullFormatter
    fig, b = plt.subplots(figsize=(7.4, 3.7))
    for day, col, lab in ((DAY, ORANGE, "12/9（水）授業日"), (SUN, BLUE, "12/6（日）")):
        m = (d == day) & (sec >= W.hm("08:00")) & (sec <= W.hm("14:00"))
        hh = sec[m] / 3600
        b.plot(hh, sd[m], color=col, lw=1.6, label=lab)
        if day == DAY:
            b.fill_between(hh, T, sd[m], where=sd[m] > T, color=col, alpha=0.25, lw=0)
    b.axhline(T, color="#111111", lw=1.8, ls=(0, (5, 3)), label=f"$T$＝{T:.2f} dB")
    for p in (1, 2, 3):
        s0, s1 = (W.hm(v) / 3600 for v in W.PERIODS[p])
        s1 = min(s1, 14.0)
        b.axvspan(s0, s1, color="#E6E6E6", zorder=0, lw=0)
        b.text((s0 + s1) / 2, 7.6, f"{p}限", ha="center", va="top", fontsize=12, color="#444444")
    b.set_yscale("log")
    b.set_ylim(0.25, 8)
    b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([0.3, 0.5, 1, 2, 4]); b.set_yticklabels(["0.3", "0.5", "1", "2", "4"], fontsize=11.5)
    b.set_xticks(range(8, 15)); b.set_xticklabels([f"{h}:00" for h in range(8, 15)], fontsize=11.5)
    b.set_xlim(8, 14)
    b.set_ylabel("ウィンドウの標準偏差 $\\sigma$ [dB]", fontsize=12.5)
    b.legend(frameon=False, fontsize=11.5, loc="upper left", bbox_to_anchor=(-0.02, 1.17), ncol=3, handlelength=2.4, columnspacing=1.2)
    for s_ in ("top", "right"):
        b.spines[s_].set_visible(False)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.86, bottom=0.12)
    save(fig, "fig_slide_threshold_ts")
    plt.close(fig)


def three_fig(plt, t, d, sec, x, sd, T):
    m = (d == DAY) & (sec >= W.hm("06:50")) & (sec <= W.hm("09:45"))
    idx = np.where(m)[0]
    w0 = idx[np.argmin(np.abs(sec[idx] - W.hm("09:20")))]      # the window that starts at about 9:20
    wp = w0 - (W.L - 1)                                        # the window just before (ends where this one starts)
    early = idx[(sec[idx] >= W.hm("07:00")) & (sec[idx] < W.hm("08:30"))]
    base = float(np.nanmedian(x.values[early]))
    wmean = float(np.nanmean(x.values[w0:w0 + W.L]))
    v_now, v_prev = np.log(sd[w0] / T), np.log(sd[wp] / T)
    N(f"window {DAY} {pd.Timestamp(t[w0]).strftime('%H:%M:%S')}: SD {sd[w0]:.3f} dB, 揺れ {v_now:.3f}; morning median {base:.1f}, "
      f"window mean {wmean:.2f}, 強さの変化 {wmean - base:.2f} dB; previous window SD {sd[wp]:.3f}, 直前の10分の揺れ {v_prev:.3f}")
    fig, a = plt.subplots(figsize=(9.2, 3.7))
    hh = sec[idx] / 3600
    top, lo = np.nanmax(x.values[idx]), np.nanmin(x.values[idx])
    a.plot(hh, x.values[idx], "o-", color="#555555", ms=3.2, lw=0.8)
    a.axvspan(7, 8.5, color="#DCEBE3", lw=0, zorder=0)
    a.hlines(base, 7, 8.5, color=GREEN, lw=2.6)
    a.text(7.75, base + 1.2, f"朝7:00〜8:30の中央値 {base:.0f} dBm".replace("-", "−"), ha="center", va="bottom", fontsize=12, color=GREEN)
    s_now0, s_now1 = sec[w0] / 3600, sec[w0 + W.L - 1] / 3600
    s_pr0, s_pr1 = sec[wp] / 3600, sec[wp + W.L - 1] / 3600
    a.axvspan(s_pr0, s_pr1, color="#FBE3CF", lw=0, zorder=0)
    a.axvspan(s_now0, s_now1, color="#F6B98A", lw=0, zorder=0, alpha=0.8)
    a.hlines(wmean, s_now0, s_now1, color=ORANGE, lw=2.6)
    a.hlines(base, 8.5, s_now1 + 0.08, color=GREEN, lw=1.2, ls=(0, (4, 3)))
    a.annotate("", xy=(s_now1 + 0.04, wmean), xytext=(s_now1 + 0.04, base), arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", color="#111111", lw=1.6))
    arrow = dict(arrowstyle="-|>", color="#111111", lw=1.2)
    a.annotate(f"①揺れ  log(SD/T)＝{v_now:.2f}", xy=((s_now0 + s_now1) / 2, top + 0.4), xytext=(9.27, top + 4.3),
               fontsize=12, ha="left", va="center", arrowprops=arrow)
    a.annotate(f"③直前の10分の揺れ  {v_prev:.2f}", xy=((s_pr0 + s_pr1) / 2, top + 0.4), xytext=(8.25, top + 4.3),
               fontsize=12, ha="left", va="center", arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.2))
    a.annotate(f"②強さの変化\n{wmean - base:+.1f} dB".replace("-", "−"), xy=(s_now1 + 0.05, (wmean + base) / 2),
               xytext=(9.78, base - 5.0), fontsize=12, ha="left", va="center", arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.2))
    a.axvline(9.0, color="#999999", lw=1.0)
    a.text(9.01, lo - 0.4, "1限 9:00〜", fontsize=12, color="#444444", va="top")
    a.set_xlim(6.85, 10.3)
    a.set_ylim(lo - 2.5, top + 5.8)
    a.set_xticks([7, 7.5, 8, 8.5, 9, 9.5]); a.set_xticklabels(["7:00", "7:30", "8:00", "8:30", "9:00", "9:30"], fontsize=12)
    yt = list(range(-95, -74, 5))
    a.set_yticks(yt); a.set_yticklabels([str(v).replace("-", "−") for v in yt], fontsize=12)
    a.set_ylabel("受信信号強度 [dBm]", fontsize=13)
    for s_ in ("top", "right"):
        a.spines[s_].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.12)
    save(fig, "fig_slide_three")
    plt.close(fig)


def multiroom_fig(plt, J):
    import matplotlib.patches as mp
    import t29_map as M
    import t44_video_lines3d as L4
    import t46_rooms_all as R46
    import t47_room_links_check as T47
    O = pd.read_csv(os.path.join(W.HERE, "t100_room_links_status.csv"), dtype={"room": str})
    over = O[O.week == "w1"].groupby("link").room.apply(set).to_dict()
    use = set(J["links"][J["all"]])
    links = sorted(l for l in use if "5251" in over.get(l, set()))
    multi = [l for l in links if len(over[l]) >= 2]
    N(f"links of the 148 over 5251: {len(links)}, also over another room: {len(multi)}; over any room: "
      f"{sum(1 for l in use if over.get(l))}, over two or more: {sum(1 for l in use if len(over.get(l, ())) >= 2)}")
    fig = plt.figure(figsize=(6.2, 6.0))
    ax = fig.add_axes([0, 0, 1, 1])
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=7, mute=True, nodes=False, floor_labels=True, floor_fs=15, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        if ptc.get_facecolor()[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    sid = {room: sid for f, rs in R46.ROOMS.items() for room, sid in rs}
    for room, f in (("5251", 2), ("5351", 3), ("5451", 4)):
        r = T47.shape(sid[room])
        u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
        ax.add_patch(mp.Polygon(np.c_[u, v], closed=True, facecolor="#ffd54a", edgecolor="#a16207", lw=1.6, alpha=0.9, zorder=9))
    pairs = {}
    for l in links:
        a, b = map(int, l.split("-"))
        k = (min(a, b), max(a, b))
        pairs[k] = pairs.get(k, False) or (l in multi)
    for (a, b), mul in sorted(pairs.items(), key=lambda kv: kv[1]):
        pth, _ = L4.path(a, b)
        ax.plot(pth[:, 0], pth[:, 1], color="#C0262D" if mul else "#9AA4B1", lw=2.0 if mul else 1.4, zorder=14 if mul else 12, alpha=0.9)
    M.draw_nodes_3d(ax, size=120, fs=7, zorder=30)
    ax.set_xlim(-262, 312)
    ax.set_ylim(M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10, M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fig_slide_multiroom")
    plt.close(fig)


def main():
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    J = W.judgement()
    t, X = W.data()
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second)
    x = X[LINK].astype(float)
    sd = mlfeat.roll(x.to_frame(), W.L, W.MIN_VALID).std().clip(lower=W.FLOOR_DB)[LINK].values
    # pattern ① (w1 + w2 -> w3): T from the weekends of the training weeks only (11/21, 22, 28, 29); the bars are
    # counted on the test week, whose weekend (12/5, 12/6) is not used for T
    day_ok = (sec >= W.hm("09:00")) & (sec + W.WIN < W.hm("18:40")) & np.isfinite(sd)
    T_days = W.W1[:2] + W.W2[:2]
    T = float(np.nanpercentile(sd[np.isin(d, T_days) & day_ok], W.Q))
    T6 = float(J["T"][list(J["links"]).index(LINK)])
    wk = np.isin(d, W.W3[:2]) & day_ok
    inper = np.zeros(len(sec), bool)
    for p, (a, b) in W.PERIODS.items():
        if p <= 5:
            inper |= (sec >= W.hm(a)) & (sec + W.WIN <= W.hm(b))
    cl = np.isin(d, W.W3[2:]) & inper & np.isfinite(sd)
    N(f"link {LINK}: T from the weekends {T_days} {T:.3f} dB (from all six weekend days {T6:.3f} dB)")
    N(f"test week: weekend daytime windows {int(wk.sum())}, share above T {100 * (sd[wk] > T).mean():.2f} %; "
      f"weekday period 1-5 windows {int(cl.sum())}, share above T {100 * (sd[cl] > T).mean():.2f} %; "
      f"median SD weekend {np.median(sd[wk]):.3f}, weekday periods {np.median(sd[cl]):.3f}")
    threshold_fig(plt, d, sec, sd, T, wk, cl)
    threshold_ts_fig(plt, d, sec, sd, T)
    three_fig(plt, t, d, sec, x, sd, T)
    multiroom_fig(plt, J)
    N.save()


if __name__ == "__main__":
    main()

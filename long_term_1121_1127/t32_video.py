# -*- coding: utf-8 -*-
"""
Task 32: videos of WHERE on the map the judgement reacts, moving through the day. RSSI sheet only.

Each frame = the heat of t30 (share of the radio paths over a spot that are "reaction") for the 10-min windows that start
at that moment (t37 four-step judgement with T from weekend daytime, windows stamped at their FIRST sample), averaged over a few neighbouring windows so that the
picture does not flicker. The right-hand side shows the clock, which part of the timetable the 10 minutes cover, the
places with the most reaction, and the whole-building share through the day with a cursor.

Videos (folder video/):
  v1_1124.mp4        11/24 (Tue) 7:00-21:00, one frame per 2 windows (72 s), smoothed over 5 windows, 20 frames/s
  v2_1121_1124.mp4   11/21 (Sat) and 11/24 (Tue) side by side, same clock
  v3_week.mp4        the whole week 11/21 0:00 - 11/27 24:00, one frame per 10 windows (6 min), smoothed over 11 windows
  *.gif              smaller copies for documents
Run: python t32_video.py [v1 v2 v3 gif]
"""
import os
import subprocess
import sys
import numpy as np

import t29_map as M
import t30_heat as H
import t31_patterns as P

OUTDIR = os.path.join(M.HERE, "video")
FFMPEG = "/usr/bin/ffmpeg"
VMAX = 0.4
WIN = 576          # a window covers 17 samples = 16 x 36 s
DAYNAME = {"2026-11-21": "11/21（土）", "2026-11-22": "11/22（日）", "2026-11-23": "11/23（月・祝）授業あり",
           "2026-11-24": "11/24（火）", "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）", "2026-11-27": "11/27（金）"}


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:]) * 60


SEGS = [("夜〜朝", "00:00", "08:00"), ("1限前", "08:00", "09:00"), ("1限", "09:00", "10:40"), ("休み時間", "10:40", "10:50"),
        ("2限", "10:50", "12:30"), ("昼休み", "12:30", "13:20"), ("3限", "13:20", "15:00"), ("休み時間", "15:00", "15:10"),
        ("4限", "15:10", "16:50"), ("休み時間", "16:50", "17:00"), ("5限", "17:00", "18:40"), ("5限後", "18:40", "19:00"),
        ("夜", "19:00", "24:00")]
SEG_COL = {"休み時間": "#b4380c", "昼休み": "#b4380c", "1限前": "#8a5a00", "5限後": "#8a5a00"}


def timetable_label(day, s):
    """which parts of the timetable the 10-min window starting at s covers (parts of at least 1 min)"""
    if day in H.WE:
        return "土日（授業なし）", "#555555"
    names = []
    for n, a, b in SEGS:
        ov = min(s + WIN, hm(b) if b != "24:00" else 86400) - max(s, hm(a))
        if ov >= 60 and (not names or names[-1] != n):
            names.append(n)
    lab = " → ".join(names)
    col = next((SEG_COL[n] for n in names if n in SEG_COL), "#1d4e89")
    return lab, col


def clock(s):
    s = int(s) % 86400
    return f"{s // 3600}:{s % 3600 // 60:02d}"


# ------------------------------------------------------------------ data per frame
def series(J, W, idx, half):
    """heat (cells, frames), whole-building share (frames,) for frames at the time indices idx, each the mean over
    the windows idx-half .. idx+half"""
    lab = J["lab"]
    n = len(lab)
    R = np.zeros((lab.shape[1], len(idx)), np.float32)
    V = np.zeros_like(R, dtype=bool)
    share = np.full(len(idx), np.nan)
    for k, i in enumerate(idx):
        q = lab[max(0, i - half):min(n, i + half + 1)]
        ok = q >= 0
        cnt = ok.sum(0)
        R[:, k] = np.where(cnt > 0, (q == 2).sum(0) / np.maximum(cnt, 1), 0)
        V[:, k] = cnt > 0
        if ok.any():
            share[k] = (q == 2).sum() / ok.sum()
    return H.heat(W, R, V), share


def curve(J, day_mask, half):
    """whole-building share for every window of the selection (for the curve), smoothed like the frames"""
    lab = J["lab"]
    ok = (lab >= 0).sum(1).astype(float)
    re = (lab == 2).sum(1).astype(float)
    k = np.ones(2 * half + 1)
    s = np.convolve(re, k, "same") / np.maximum(np.convolve(ok, k, "same"), 1)
    s[np.convolve(ok, k, "same") == 0] = np.nan
    return s[day_mask]


PLACES = None


def place_groups(G):
    """cell masks of the place groups of t31 per floor, with names that say the room numbers"""
    global PLACES
    if PLACES is None:
        pc, names = P.place_of_cells(G)
        out = []
        for f in M.FLOORS:
            for k, nm in enumerate(names):
                m = (pc == k) & (G["floor"] == f)
                if m.sum() >= 8:
                    out.append((f, concrete(nm, f), m))
        PLACES = out
    return PLACES


def concrete(nm, f):
    if nm.startswith("教室 x251"):
        return f"教室 5{f}51"
    if nm.startswith("教室 x274"):
        return "部屋（番号なし）" if f == 4 else f"教室 5{f}74"
    if nm.startswith("教室 x242"):
        return "院生室・5441" if f == 4 else f"教室 5{f}42・5{f}41"
    if nm.startswith("教室 x261"):
        return "部屋 5461" if f == 4 else f"部屋 5{f}61・5{f}62"
    return nm


def top_places(G, h, n=3, floor_min=0.05):
    vals = []
    for f, nm, m in place_groups(G):
        v = h[m]
        v = v[np.isfinite(v)]
        if len(v) >= 8:
            vals.append((f"{f}F {nm}", float(v.mean())))
    vals.sort(key=lambda kv: -kv[1])
    return [kv for kv in vals[:n] if kv[1] >= floor_min]


# ------------------------------------------------------------------ drawing
def floor_panel(fig, rect, f, G, node_size=210, node_fs=9.5, label_fs=13):
    ax = fig.add_axes(rect)
    M.draw_plan(ax, f, names=False, mute=True, fs=6)
    ax.set_xlim(*P.PX); ax.set_ylim(*P.PY); ax.set_aspect("equal"); ax.axis("off")
    ax.text(P.PX[0] + 2, P.PY[1] + 4, f"{f}F", ha="left", va="top", fontsize=label_fs, color="#222222", zorder=40)
    # spots no path covers (static: all links counted)
    H.draw_heat(ax, G, COVER, f, vmax=VMAX, uncovered=True).remove()
    im = ax.imshow(H.to_image(G, np.full(len(G["x"]), np.nan), f), extent=H.extent(G), cmap=H.heat_cmap(VMAX), vmin=0,
                   vmax=VMAX, zorder=5, interpolation="bilinear")
    M.draw_nodes_plan(ax, f, size=node_size, fs=node_fs)
    return ax, im


COVER = None


def cover(G, W):
    """NaN where fewer than MIN_LINKS paths pass, 0 elsewhere (with every link counted)"""
    global COVER
    COVER = H.heat(W, np.zeros(W.shape[0], np.float32), np.ones(W.shape[0], bool)) * 0
    return COVER


def colorbar(fig, rect, fs=9):
    import matplotlib as mpl
    cx = fig.add_axes(rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, VMAX), cmap=H.heat_cmap(VMAX)), cax=cx,
                      orientation="horizontal", ticks=[0, 0.1, 0.2, 0.3, 0.4])
    cb.ax.set_xticklabels(["0 %", "10 %", "20 %", "30 %", "40 %〜"], fontsize=fs)
    cb.outline.set_visible(False)
    return cb


def shade_periods(ax, x_of, days, y1):
    for day in days:
        if day in H.WE:
            continue
        for n, a, b in SEGS:
            if n[-1] == "限":
                ax.axvspan(x_of(day, hm(a)), x_of(day, hm(b)), color="#f1e8da", zorder=0, lw=0)


class Writer:
    def __init__(self, fig, path, fps):
        self.fig = fig
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        self.p = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
                                   "-preset", "medium", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

    def frame(self):
        self.fig.canvas.draw()
        self.p.stdin.write(bytes(self.fig.canvas.buffer_rgba()))

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def side_texts(fig, x, y_top, big=44):
    T = {}
    T["day"] = fig.text(x, y_top, "", fontsize=17, va="top", color="#222222")
    T["clock"] = fig.text(x, y_top - 0.045, "", fontsize=big, va="top", color="#111111")
    T["span"] = fig.text(x, y_top - 0.155, "", fontsize=11, va="top", color="#555555")
    T["seg"] = fig.text(x, y_top - 0.195, "", fontsize=19, va="top")
    T["head"] = fig.text(x, y_top - 0.27, "反応が多い場所（推定。% はその場所の色の平均）", fontsize=11.5, va="top", color="#555555")
    T["top"] = [fig.text(x, y_top - 0.305 - 0.04 * k, "", fontsize=13.5, va="top", color="#222222") for k in range(3)]
    return T


def set_side(T, G, day, s, h):
    T["day"].set_text(DAYNAME[day])
    T["clock"].set_text(clock(s))
    T["span"].set_text(f"この絵＝{clock(s)} から始まる 10 分間（前後 1 分ほどもならした値）")
    lab, col = timetable_label(day, s)
    T["seg"].set_text(lab); T["seg"].set_color(col)
    tp = top_places(G, h)
    for k in range(3):
        T["top"][k].set_text(f"{k + 1}. {tp[k][0]}　{tp[k][1]:.0%}" if k < len(tp) else ("目立った反応なし" if k == 0 else ""))


# ------------------------------------------------------------------ V1: one day
def video_day(J, G, W, day, tag, t0="07:00", t1="21:00", step=2, half=2, fps=20):
    import matplotlib.pyplot as plt
    M._font()
    sel = np.where((J["d"] == day) & (J["sec"] >= hm(t0)) & (J["sec"] < hm(t1)))[0]
    idx = sel[::step]
    heat, share = series(J, W, idx, half)
    dm = (J["d"] == day)
    cs = curve(J, dm, half)
    csec = J["sec"][dm]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
    fig.patch.set_facecolor("white")
    ims = []
    for i, f in enumerate((4, 3, 2)):
        ax, im = floor_panel(fig, [0.005, 0.615 - i * 0.297, 0.575, 0.287], f, G)
        ims.append((f, im))
    fig.text(0.012, 0.985, "どこが反応しているか（5 号館 2〜4 階、RSSI の揺れから判定）", fontsize=15, va="top")
    fig.text(0.012, 0.945, "色＝その場所を通る電波の通り道のうち「反応あり」の割合。青＝反応なし、灰色＝分からない所、○＝ノード。",
             fontsize=8.8, va="top", color="#555555")
    T = side_texts(fig, 0.615, 0.93)
    colorbar(fig, [0.615, 0.425, 0.33, 0.018])
    fig.text(0.615, 0.457, "色の目盛り", fontsize=9.5, color="#555555")
    H.key(fig, 0.615, 0.375, fs=9, row=True, short=True, dx=0.17)
    cx = fig.add_axes([0.63, 0.075, 0.345, 0.25])
    hx = lambda d_, s_: s_ / 3600
    shade_periods(cx, hx, [day], 1)
    cx.plot(csec / 3600, cs * 100, color="#c2410c", lw=1.2)
    cx.set_xlim(hm(t0) / 3600, hm(t1) / 3600); cx.set_ylim(0, max(30, np.nanmax(cs[(csec >= hm(t0)) & (csec < hm(t1))]) * 100 * 1.1))
    cx.set_xticks(range(int(hm(t0) / 3600), int(hm(t1) / 3600) + 1, 2))
    cx.set_xticklabels([f"{h}時" for h in range(int(hm(t0) / 3600), int(hm(t1) / 3600) + 1, 2)], fontsize=8.5)
    cx.tick_params(axis="y", labelsize=8.5)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.set_title("建物全体で「反応あり」の割合（%）　薄茶の帯＝授業の時間", fontsize=9.5, loc="left", color="#333333")
    cur = cx.axvline(0, color="#111111", lw=1.2)
    dot, = cx.plot([], [], "o", color="#111111", ms=5)
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, f"v1_{tag}.mp4")
    wr = Writer(fig, path, fps)
    for k, i in enumerate(idx):
        h = heat[:, k]
        for f, im in ims:
            im.set_data(H.to_image(G, h, f))
        set_side(T, G, day, J["sec"][i], h)
        x = J["sec"][i] / 3600
        cur.set_xdata([x, x]); dot.set_data([x], [share[k] * 100])
        wr.frame()
        if k == np.argmin(np.abs(J["sec"][idx] - hm("10:38"))) and tag == "1124":
            fig.savefig(os.path.join(OUTDIR, f"still_{tag}_1038.png"), dpi=125)
    wr.close()
    plt.close(fig)
    print(path, len(idx), "frames")
    return path


# ------------------------------------------------------------------ V2: two days side by side
def video_pair(J, G, W, days=("2026-11-21", "2026-11-24"), t0="07:00", t1="21:00", step=2, half=2, fps=20):
    import matplotlib.pyplot as plt
    M._font()
    sels = [np.where((J["d"] == d) & (J["sec"] >= hm(t0)) & (J["sec"] < hm(t1)))[0][::step] for d in days]
    nfr = min(len(s) for s in sels)
    sels = [s[:nfr] for s in sels]
    data = [series(J, W, s, half) for s in sels]
    fig = plt.figure(figsize=(15.36, 8.64), dpi=125)
    cols = []
    for c, d in enumerate(days):
        x0 = 0.005 + c * 0.5
        ims = []
        for i, f in enumerate((4, 3, 2)):
            ax, im = floor_panel(fig, [x0, 0.6 - i * 0.235, 0.49, 0.225], f, G, node_size=150, node_fs=8, label_fs=11)
            ims.append((f, im))
        t_day = fig.text(x0 + 0.005, 0.885, DAYNAME[d] + ("　授業なし" if d in H.WE else "　授業あり"), fontsize=17, va="top",
                         color="#555555" if d in H.WE else "#1d4e89")
        t_seg = fig.text(x0 + 0.005, 0.845, "", fontsize=13, va="top")
        t_sh = fig.text(x0 + 0.33, 0.885, "", fontsize=13, va="top", color="#333333")
        cols.append((d, ims, t_seg, t_sh))
    fig.add_artist(__import__("matplotlib.lines", fromlist=["x"]).Line2D([0.5, 0.5], [0.175, 0.9], color="#bbbbbb", lw=1))
    fig.text(0.01, 0.985, "土曜日と火曜日を同じ時刻で並べる：どこが反応しているか", fontsize=16, va="top")
    t_clk = fig.text(0.99, 0.985, "", fontsize=30, va="top", ha="right")
    fig.text(0.01, 0.945, "色＝その場所の上を通る電波の通り道のうち「反応あり」の割合（濃いほど人が動いていそう）。"
                          "青＝反応なし、灰色＝分からない所、○＝ノード。", fontsize=9.5, va="top", color="#555555")
    colorbar(fig, [0.06, 0.035, 0.25, 0.018])
    H.key(fig, 0.06, 0.095, fs=9, row=True, short=True, dx=0.15)
    cx = fig.add_axes([0.40, 0.04, 0.57, 0.09])
    shade_periods(cx, lambda d_, s_: s_ / 3600, [days[1]], 1)
    for d, col in zip(days, ("#888888", "#c2410c")):
        dm = J["d"] == d
        cx.plot(J["sec"][dm] / 3600, curve(J, dm, half) * 100, color=col, lw=1.1, label=DAYNAME[d])
    cx.set_xlim(hm(t0) / 3600, hm(t1) / 3600); cx.set_ylim(0, 40)
    cx.set_xticks(range(7, 22)); cx.set_xticklabels([f"{h}" for h in range(7, 22)], fontsize=8)
    cx.tick_params(axis="y", labelsize=8); cx.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.set_title("建物全体で「反応あり」の割合（%）", fontsize=9, loc="left")
    cur = cx.axvline(0, color="#111111", lw=1.2)
    path = os.path.join(OUTDIR, "v2_1121_1124.mp4")
    wr = Writer(fig, path, fps)
    for k in range(nfr):
        s = J["sec"][sels[1][k]]
        t_clk.set_text(clock(s))
        for c, (d, ims, t_seg, t_sh) in enumerate(cols):
            h = data[c][0][:, k]
            for f, im in ims:
                im.set_data(H.to_image(G, h, f))
            lab, colr = timetable_label(d, J["sec"][sels[c][k]])
            if d in H.WE:
                lab = ""
            t_seg.set_text(lab); t_seg.set_color(colr)
            sh = data[c][1][k]
            t_sh.set_text(f"全体 {sh:.0%}" if np.isfinite(sh) else "データなし")
        cur.set_xdata([s / 3600] * 2)
        wr.frame()
    wr.close()
    plt.close(fig)
    print(path, nfr, "frames")
    return path


# ------------------------------------------------------------------ V3: the whole week
def video_week(J, G, W, step=10, half=5, fps=24):
    import matplotlib.pyplot as plt
    M._font()
    idx = np.arange(0, len(J["d"]), step)
    heat, share = series(J, W, idx, half)
    days = H.WE + H.CLS
    xd = lambda d_, s_: days.index(d_) + s_ / 86400
    xs = np.array([xd(d, s) for d, s in zip(J["d"], J["sec"])])
    cs = curve(J, np.ones(len(J["d"]), bool), half)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
    ims = []
    for i, f in enumerate((4, 3, 2)):
        ax, im = floor_panel(fig, [0.005, 0.615 - i * 0.297, 0.575, 0.287], f, G)
        ims.append((f, im))
    fig.text(0.012, 0.985, "1 週間を早送り：どこが反応しているか（11/21〜27）", fontsize=15, va="top")
    fig.text(0.012, 0.945, "色＝その場所を通る電波の通り道のうち「反応あり」の割合。1 コマ＝6 分。青＝反応なし、灰色＝分からない所。",
             fontsize=8.8, va="top", color="#555555")
    T = side_texts(fig, 0.615, 0.93)
    colorbar(fig, [0.615, 0.425, 0.33, 0.018])
    fig.text(0.615, 0.457, "色の目盛り", fontsize=9.5, color="#555555")
    H.key(fig, 0.615, 0.375, fs=9, row=True, short=True, dx=0.17)
    cx = fig.add_axes([0.63, 0.075, 0.345, 0.25])
    for k, d in enumerate(days):
        if d in H.WE:
            cx.axvspan(k, k + 1, color="#f1f1f1", lw=0, zorder=0)
    shade_periods(cx, xd, days, 1)
    cx.plot(xs, cs * 100, color="#c2410c", lw=0.6)
    cx.set_xlim(0, 7); cx.set_ylim(0, 40)
    cx.set_xticks(np.arange(7) + 0.5)
    cx.set_xticklabels(["土", "日", "月", "火", "水", "木", "金"], fontsize=9)
    cx.tick_params(axis="x", length=0); cx.tick_params(axis="y", labelsize=8.5)
    for k in range(1, 7):
        cx.axvline(k, color="#cccccc", lw=0.6)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.set_title("建物全体で「反応あり」の割合（%）　灰色＝土日、薄茶＝授業の時間", fontsize=9.5, loc="left")
    cur = cx.axvline(0, color="#111111", lw=1.2)
    path = os.path.join(OUTDIR, "v3_week.mp4")
    wr = Writer(fig, path, fps)
    for k, i in enumerate(idx):
        h = heat[:, k]
        for f, im in ims:
            im.set_data(H.to_image(G, h, f))
        set_side(T, G, J["d"][i], J["sec"][i], h)
        T["span"].set_text(f"この絵＝{clock(J['sec'][i])} から始まる 10 分間（前後 3 分ほどもならした値）")
        cur.set_xdata([xs[i]] * 2)
        wr.frame()
    wr.close()
    plt.close(fig)
    print(path, len(idx), "frames")
    return path


def gif(src, dst, fps=10, width=960, speed=1.0):
    vf = (f"setpts=PTS/{speed},fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
          "[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-vf", vf, dst], check=True)
    print(dst, os.path.getsize(dst) // 1024, "KB")


def main(which):
    J, G, W = H.setup()
    cover(G, W)
    os.makedirs(OUTDIR, exist_ok=True)
    if "v1" in which:
        video_day(J, G, W, "2026-11-24", "1124")
    if "v2" in which:
        video_pair(J, G, W)
    if "v3" in which:
        video_week(J, G, W)
    if "gif" in which:
        gif(os.path.join(OUTDIR, "v1_1124.mp4"), os.path.join(OUTDIR, "v1_1124.gif"), fps=8, width=800, speed=2.0)
        gif(os.path.join(OUTDIR, "v3_week.mp4"), os.path.join(OUTDIR, "v3_week.gif"), fps=8, width=800, speed=2.0)


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1", "v2", "v3", "gif"])

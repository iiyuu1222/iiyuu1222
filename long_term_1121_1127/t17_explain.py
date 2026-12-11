# -*- coding: utf-8 -*-
"""
Figures that explain t17 (people between two nodes) in plain Japanese, for the report and the doc.

  fig_explain_idea      how it works: a person near node A disturbs all of A's links; a person between A and B disturbs A-B only
  fig_explain_5274      example: the line 6-8 on 2F runs through classroom 5274; 8->6 loses packets on weekday daytime only,
                        while node 8's other links and node 6's other links do not (RSSI sheet only: received = value present)
  fig_explain_summary   the result on the three floors, one colour per kind of line (from t17_between_summary.csv)
"""
from t17_between import *

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
C4 = "#8e6bd8"   # purple, only for the "unclear" lines

JP_ROOM = {"4F room (no number)": "番号なし", "grad room": "院生室"}
JP_ZONE = {"LABS_E": "研究室", "W_HALL": "西の階段", "C_CORR": "中央の廊下", "NE": "研究室", "WC_C": "WC・EV"}
DAY_JP = ["11/21\n(土)", "11/22\n(日)", "11/23\n(月・祝)", "11/24\n(火)", "11/25\n(水)", "11/26\n(木)", "11/27\n(金)"]


def wavy(ax, p, q, color, lw=2.2, amp=0.13, cycles=9, z=2):
    p, q = np.array(p, float), np.array(q, float)
    s = np.linspace(0, 1, 300); v = q - p; n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    pts = p[None] + s[:, None] * v[None] + (amp * np.sin(2 * np.pi * cycles * s) * np.sin(np.pi * s))[:, None] * n[None]
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z, solid_capstyle="round")


def person(ax, x, y, s=1.0, color=INK):
    ax.add_patch(plt.Circle((x, y + 0.42 * s), 0.17 * s, color=color, zorder=5))
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - 0.17 * s, y - 0.33 * s), 0.34 * s, 0.56 * s,
                                                   boxstyle="round,pad=0,rounding_size=0.12", color=color, zorder=5))


def node(ax, x, y, label, r=0.3, fs=11):
    ax.add_patch(plt.Circle((x, y), r, facecolor="white", edgecolor=INK2, lw=1.2, zorder=6))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=7)


def plot_idea():
    P = {"A": (1, 1), "B": (5.4, 1), "C": (0, 3), "D": (0, -1), "E": (6.4, 3), "F": (6.4, -1)}
    links = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "E"), ("B", "F")]
    cases = [("① 人がいないとき", None, set(), "どのリンクも電波が安定して届く"),
             ("② ノード A のすぐ近くに人がいる", (1.75, 1.85), {("A", "B"), ("A", "C"), ("A", "D")},
              "A のリンクが全部乱れる\n→ 人は「A の近く」"),
             ("③ A と B の間に人がいる", (3.2, 1.5), {("A", "B")},
              "A–B だけが乱れて、A・B のほかのリンクは静か\n→ 人は「A と B の間（線の近く）」")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, (title, who, bad, note) in zip(axes, cases):
        for a, b in links:
            if (a, b) in bad:
                wavy(ax, P[a], P[b], C2)
            else:
                ax.plot(*zip(P[a], P[b]), color=AXIS, lw=2, zorder=1)
        for k, (x, y) in P.items():
            node(ax, x, y, k)
        if who:
            person(ax, *who, s=1.1)
        ax.set_title(title, fontsize=11.5, loc="left")
        ax.text(3.2, -2.0, note, ha="center", va="top", fontsize=10.5, color=INK if bad else INK2)
        ax.set_xlim(-0.6, 7.0); ax.set_ylim(-2.9, 3.6); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(bottom=0.12, top=0.92)
    fig.text(0.5, 0.06, "線（リンク）の近くに人がいると、電波がさえぎられたり反射が変わったりして、RSSI が揺らぎ、パケットが届かなくなる"
             "（オレンジの波線）。\nそこで「A–B の乱れ」から「A のほかのリンクの乱れ」と「B のほかのリンクの乱れ」で説明できる分を引き、"
             "残りが大きいときだけ「A と B の間に人がいる」とした。",
             ha="center", va="top", fontsize=9.5, color=INK2)
    save(fig, "fig_explain_idea")


def floor_base(ax, f, label_zones=True, fs=8):
    for z, (x0, x1, y0, y1) in ZONES.items():
        cls = z in CLASSROOMS
        ax.add_patch(plt.Rectangle((x0, -y1), x1 - x0, y1 - y0, facecolor="#f1f1f1" if cls else "none",
                                   edgecolor=AXIS, lw=0.7, ls="-" if cls else ":", zorder=0))
        if cls:
            nm = room_name(z, f)
            ax.text((x0 + x1) / 2, -(y0 + y1) / 2, JP_ROOM.get(nm, nm), ha="center", va="center", fontsize=fs, color=INK2, zorder=8,
                    bbox=dict(facecolor="#f1f1f1", edgecolor="none", pad=0.5, alpha=0.9))
        elif label_zones and z in ("LABS_E", "W_HALL"):
            ax.text((x0 + x1) / 2, -y1 + 4, JP_ZONE[z], ha="center", va="bottom", fontsize=fs - 1, color=INK2, zorder=1)


def nodes_of(ax, f, s=150, fs=7.5):
    for n, (fl, p, x, y) in NODE_INFO.items():
        if fl == f:
            ax.scatter([x], [-y], s=s, color="white", edgecolor=INK2, lw=0.8, zorder=9)
            ax.text(x, -y, str(n), ha="center", va="center", fontsize=fs, zorder=10)


def seg(ax, a, b, **kw):
    xa, ya = NODE_INFO[a][2:]; xb, yb = NODE_INFO[b][2:]
    ax.plot([xa, xb], [-ya, -yb], **kw)


def plot_5274():
    t, X = load_rssi()
    R = X.notna().groupby(t.dt.floor("30min").values).mean()
    good = [L for L in X.columns if R[L].mean() >= 0.5]
    o8 = [L for L in good if node_pair(L)[0] == 8 and L != "8-6"]
    i6 = [L for L in good if node_pair(L)[1] == 6 and L != "8-6"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1.9]})
    # left: where the line runs
    floor_base(a1, 2, label_zones=False)
    P = pd.read_csv(os.path.join(HERE, "t17_paths.csv"))
    for _, r in P[(P.floor == 2) & (P.signals_used != "none")].iterrows():
        a, b = map(int, r.pair.split("-"))
        if {a, b} != {6, 8}:
            seg(a1, a, b, color=AXIS, lw=1, zorder=2)
    seg(a1, 6, 8, color=C2, lw=4, zorder=3, solid_capstyle="round")
    nodes_of(a1, 2)
    a1.set_xlim(-215, 270); a1.set_ylim(-80, 130); a1.set_aspect("equal"); a1.axis("off")
    a1.set_title("2 階：ノード 6 と 8 を結ぶ線（オレンジ）は、\n半分以上が教室 5274 の中を通る", fontsize=11, loc="left")
    # right: reception over the week
    x = np.arange(len(R)) / 48
    for k, day in enumerate(DAYS):
        if day not in WEEKEND:
            a2.axvspan(k + 9 / 24, k + 18 / 24 + 40 / 1440, color="#eef4fc", lw=0, zorder=0)
    a2.plot(x, R[o8].median(axis=1).values, color=C1, lw=1.3, label="ノード 8 から出るほかのリンク（中央値）", zorder=2)
    a2.plot(x, R[i6].median(axis=1).values, color=C3, lw=1.3, ls=(0, (4, 2)), label="ノード 6 に入るほかのリンク（中央値）", zorder=2)
    a2.plot(x, R["8-6"].values, color=C2, lw=1.8, label="8→6（5274 を通る線）", zorder=3)
    a2.set_xticks(np.arange(7) + 0.5); a2.set_xticklabels(DAY_JP, fontsize=8.5)
    a2.set_xticks(np.arange(8), minor=True); a2.tick_params(axis="x", which="major", length=0)
    a2.tick_params(axis="x", which="minor", length=4)
    a2.set_xlim(0, 7); a2.set_ylim(0, 1.08); a2.set_ylabel("パケットが届いた割合（30 分ごと）")
    a2.legend(loc="lower left", fontsize=8.5, ncol=1, bbox_to_anchor=(0.0, 0.0))
    a2.text(1.0, 1.06, "土日：ずっと届く", ha="center", va="top", fontsize=9, color=INK2)
    a2.annotate("平日の昼だけ\n届かなくなる", xy=(4.58, 0.32), xytext=(3.45, 0.18), fontsize=9.5, ha="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    a2.annotate("夜には\n戻る", xy=(4.06, 0.975), xytext=(4.06, 0.72), fontsize=9, ha="center", va="center", color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    a2.text(6.62, 0.62, "11/27 だけは\n夜も戻らない\n（原因不明）", ha="center", va="center", fontsize=9, color=INK2)
    a2.set_title("パケットが届いた割合：8→6 だけが平日の昼に下がる", fontsize=11, loc="left")
    fig.text(0.5, -0.02, "薄い青の帯：平日の授業の時間帯（9:00〜18:40）。ノード 8 とノード 6 のほかのリンクはずっと届いているので、"
             "ノード 8 や 6 の近くではなく、その間（5274 か、その前の WC・EV のあたり）に人がいると考えられる。",
             ha="center", va="top", fontsize=9, color=INK2)
    fig.subplots_adjust(wspace=0.2)
    save(fig, "fig_explain_5274")


KIND = {  # from t17_between_summary.csv (shares in class periods / breaks / weekday evenings), see REPORT 7-9
    "class": ("授業中も休み時間も人がいる", C2, "-", 4.5, ["6-8"]),
    "break": ("休み時間に人が通る（廊下）", C1, "-", 3.2, ["13-22", "12-13", "16-23", "16-24", "4-8", "7-8", "14-24"]),
    "always": ("夜にも人がいる（研究室など。授業とは関係ない）", C3, "-", 3.2, ["11-13", "11-22", "11-12", "14-23"]),
    "unclear": ("授業中にときどき（はっきりしない）", C4, (0, (3, 1.5)), 2.4, ["15-16", "15-17"]),
}


def plot_summary():
    Sm = pd.read_csv(os.path.join(HERE, "t17_between_summary.csv"), index_col=0)
    P = pd.read_csv(os.path.join(HERE, "t17_paths.csv"))
    used = {p for v in KIND.values() for p in v[4]}
    notes = {2: [(C2, "6-8（5274 を通る）", "授業中 17/25 時限、休み時間 22/25 回、\n夜 1/5 回"),
                 (C1, "4-8・7-8（中央の廊下 → 東の階段）", "休み時間 8/25 回、授業中 0〜3 時限")],
             3: [(C1, "13-22・12-13（教室の前の南側の廊下）", "休み時間 16〜20/25 回、授業中 0〜3 時限"),
                 (C3, "11-13・11-22・11-12（中央・研究室側）", "授業中 16〜22 時限、夜も 2〜4/5 回")],
             4: [(C1, "16-23・16-24（教室の前の南側の廊下）", "休み時間 18〜19/25 回、授業中 7 時限"),
                 (C4, "15-16（5451）・15-17（番号なし）", "授業中 9・5 時限、休み時間・夜はほぼ 0。\n弱いリンクで、はっきりしない"),
                 (C3, "14-23（研究室）", "夜も 2/5 回")]}
    fig, axes = plt.subplots(3, 1, figsize=(13, 11.2))
    for ax, f in zip(axes, (4, 3, 2)):
        floor_base(ax, f)
        for _, r in P[P.floor == f].iterrows():
            a, b = map(int, r.pair.split("-"))
            if r.signals_used == "none":
                seg(ax, a, b, color=AXIS, lw=0.8, ls=(0, (1.5, 2)), zorder=1)
            elif r.pair not in used:
                seg(ax, a, b, color="#d6d6d6", lw=1.2, zorder=1)
        for k, (lab, col, ls, lw, pairs) in KIND.items():
            for p in pairs:
                a, b = map(int, p.split("-"))
                if NODE_INFO[a][0] == f:
                    seg(ax, a, b, color=col, lw=lw, ls=ls, zorder=3 if k == "class" else 2, solid_capstyle="round")
        nodes_of(ax, f)
        y = 112
        for col, head, txt in notes.get(f, []):
            ax.plot([292, 312], [y, y], color=col, lw=3.5, solid_capstyle="round")
            ax.text(320, y, head, fontsize=9.5, color=INK, ha="left", va="center")
            ax.text(320, y - 13, txt, fontsize=8.5, color=INK2, ha="left", va="top")
            y -= 62 if "\n" in txt else 50
        ax.text(-212, 118, f"{f} 階", fontsize=13, ha="left", va="center")
        ax.set_xlim(-215, 520); ax.set_ylim(-90, 130); ax.set_aspect("equal"); ax.axis("off")
    hs = [matplotlib.lines.Line2D([], [], color=c, lw=lw, ls=ls, label=lab) for lab, c, ls, lw, _ in KIND.values()]
    hs += [matplotlib.lines.Line2D([], [], color="#d6d6d6", lw=1.2, label="ほとんど反応なし"),
           matplotlib.lines.Line2D([], [], color=AXIS, lw=0.8, ls=(0, (1.5, 2)), label="使えるリンクがない（判定できない）")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("2 台のノードの間に人がいたところ（平日 11/23〜27）", fontsize=13, x=0.08, ha="left", y=0.995)
    fig.text(0.5, -0.015, "灰色の四角は教室、点線の枠は廊下・階段・研究室（設置図から目で読んだおおよその範囲）。"
             "分かるのは「線の近く」まで。線の上のどこ（教室の中か、前の廊下か）かは分からない。",
             ha="center", va="top", fontsize=8.5, color=INK2)
    fig.subplots_adjust(hspace=0.04, bottom=0.07, top=0.97)
    save(fig, "fig_explain_summary")


if __name__ == "__main__":
    plot_idea()
    plot_5274()
    plot_summary()

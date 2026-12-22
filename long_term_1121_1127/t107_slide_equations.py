"""
t107: the equations of the processed input (the threshold method) as images for the slides, one image per equation,
math only (the Japanese labels are written on the slide in its own font). Rendered with matplotlib mathtext (STIX,
LaTeX look) at 18 pt and 300 dpi with a transparent background, so an image put on a slide at its natural size has
18-pt characters.

Notation as the system model of the journal paper (directed link (i, j), time slot t of 36 s, reception s_ijt,
received RSSI p*_ijt, complemented RSSI p_ijt (paper Eq. (1)), window size w = 17, sliding step 1):
  fig_eq_raw    raw input x_t = (p_ijt) over the 148 links (paper Eq. (7) on the 148 links)
  fig_eq_P      the received RSSI of the window starting at t (the window P_ijt of Eq. (2) of the paper without
                the slots not received; |P*| >= 5 for the SD to be computed); no extra index k
  fig_eq_mu     mean of the received RSSI of the window
  fig_eq_sigma  SD of the received RSSI of the window (floored at 0.3 dB in the code, written on the slide)
  fig_eq_T      T_ij = 99th percentile of sigma over T_0 (windows inside 9:00-18:40 of the six weekend days)
  fig_eq_f1     揺れ          f1 = ln(sigma / T)
  fig_eq_f2     強さの変化    f2 = mu - median of the received RSSI of the same day's 7:00-8:30 (M_t)
  fig_eq_f3     直前の10分の揺れ f3 at t = f1 at t - w + 1 (the window that ends where this one starts)
  fig_eq_in     the processed input: 148 links x 3 = 444 values

Output fig_eq_*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["mathtext.fontset"] = "stix"
EQ = {
    # notation of the system model of the journal paper: directed link (i, j) in E, time slot t (Delta t = 36 s),
    # s_ijt = 1 when the message is received, p*_ijt its RSSI, p_ijt the RSSI complemented with the previous value,
    # window size w = 17, sliding step delta = 1; E' = the 148 links usable in all three weeks
    "raw": r"$\mathbf{x}_t=\left(p_{ijt}\right)_{(i,j)\in\mathcal{E}'}\in\mathbb{R}^{148}$",
    "P": r"$\mathcal{P}^{*}_{ijt}=\left\{\,p^{*}_{ijt'}\ \middle|\ t\leq t'\leq t+w-1,\ s_{ijt'}=1\,\right\}$",
    "mu": r"$\mu_{ijt}=\dfrac{1}{|\mathcal{P}^{*}_{ijt}|}\sum_{p\in\mathcal{P}^{*}_{ijt}}p$",
    "sigma": r"$\sigma_{ijt}=\sqrt{\dfrac{1}{|\mathcal{P}^{*}_{ijt}|-1}\sum_{p\in\mathcal{P}^{*}_{ijt}}\left(p-\mu_{ijt}\right)^2}$",
    "T": r"$T_{ij}=P_{99}\left\{\,\sigma_{ijt}\ \middle|\ t\in\mathcal{T}_0\,\right\}$",
    "f1": r"$f^{(1)}_{ijt}=\ln\dfrac{\sigma_{ijt}}{T_{ij}}$",
    "f2": r"$f^{(2)}_{ijt}=\mu_{ijt}-\mathrm{med}\left\{\,p^{*}_{ijt'}\ \middle|\ t'\in\mathcal{M}_t,\ s_{ijt'}=1\,\right\}$",
    "f3": r"$f^{(3)}_{ijt}=f^{(1)}_{ij,t-w+1}$",
    "in": r"$\mathbf{f}_t=\left(f^{(1)}_{ijt},\ f^{(2)}_{ijt},\ f^{(3)}_{ijt}\right)_{(i,j)\in\mathcal{E}'}\in\mathbb{R}^{444}$",
}


def main():
    for k, eq in EQ.items():
        fig = plt.figure(figsize=(8, 1.2))
        fig.text(0.0, 0.5, eq, fontsize=18, va="center", ha="left")
        fig.savefig(os.path.join(HERE, f"fig_eq_{k}.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)
        print(k)


if __name__ == "__main__":
    main()

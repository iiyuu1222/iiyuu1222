"""
t107: the equations of the processed input (the threshold method) as images for the slides, one image per equation,
math only (the Japanese labels are written on the slide in its own font). Rendered with matplotlib mathtext (STIX,
LaTeX look) at 18 pt and 300 dpi with a transparent background, so an image put on a slide at its natural size has
18-pt characters.

Notation as the system model of the journal paper (directed link (i, j), time slot t of 36 s, reception s_ijt,
received RSSI p*_ijt, complemented RSSI p_ijt (paper Eq. (1)), window size w = 17, sliding step 1):
  fig_eq_raw    raw input x_t = (p_ijt) over the 148 links (paper Eq. (7) on the 148 links)
  fig_eq_P      the window of Eq. (2) of the paper. Written for the missing values filled with the previous
                value (p_ijt of Eq. (1)), so every window has w values (the "直前の値" treatment of t96)
  fig_eq_mu, fig_eq_v, fig_eq_sigma  mean, variance and SD of the window P_ijt, named only (as the paper names mu and v in words);
                the SD is floored at 0.3 dB in the code, written on the slide
  fig_eq_T      T_ij = Q_0.99 (quantile function, the 99th percentile) of sigma over T_0; P is not used as it is the
                letter of the window and the RSSI (windows inside 9:00-18:40 of the six weekend days)
  fig_eq_T0, fig_eq_m  the symbols alone, for their definitions in words on the slide
  fig_eq_f1     揺れ          f1 = ln(sigma / T)
  fig_eq_f2     強さの変化    f2 = mu - m, m = median of p of the same day's 7:00-8:30 (defined in words on the slide)
  fig_eq_f3     直前の10分の揺れ f3 at t = f1 at t - w + 1 (the window that ends where this one starts)
  fig_eq_in     the processed input: 148 links x 3 = 444 values
  fig_eq_std    standardisation of each input z (p_ijt or one of the f) with the mean and SD of the training data (same form as Eq. (4)-(6)
                of the paper; StandardScaler before logistic regression, SVM and the networks, raw input as well)

LATEX: the same equations in plain LaTeX for native PowerPoint equations (pptx_math); the images are their fallback.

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
    # window size w = 17, sliding step delta = 1; E_u = the 148 links usable in all three weeks
    "raw": r"$\mathbf{x}_t=\left(p_{ijt}\right)_{(i,j)\in\mathcal{E}_\mathrm{u}}\in\mathbb{R}^{148}$",
    "P": r"$\mathcal{P}_{ijt}=\left\{\,p_{ijt},\ p_{ij,t+1},\ \ldots,\ p_{ij,t+w-1}\,\right\}$",
    "mu": r"$\mu_{ijt}$",
    "v": r"$v_{ijt}$",
    "sigma": r"$\sigma_{ijt}=\sqrt{v_{ijt}}$",
    "T": r"$T_{ij}=Q_{0.99}\left(\left\{\,\sigma_{ijt}\ \middle|\ t\in\mathcal{T}_0\,\right\}\right)$",
    "T0": r"$\mathcal{T}_0$",
    "m": r"$m_{ijt}$",
    "f1": r"$f^{(1)}_{ijt}=\ln\dfrac{\sigma_{ijt}}{T_{ij}}$",
    "f2": r"$f^{(2)}_{ijt}=\mu_{ijt}-m_{ijt}$",
    "f3": r"$f^{(3)}_{ijt}=f^{(1)}_{ij,t-w+1}$",
    "std": r"$z'=\dfrac{z-\bar{z}}{\sigma_z}$",
    "in": r"$\mathbf{f}_t=\left(f^{(1)}_{ijt},\ f^{(2)}_{ijt},\ f^{(3)}_{ijt}\right)_{(i,j)\in\mathcal{E}_\mathrm{u}}\in\mathbb{R}^{444}$",
}


# the same equations in plain LaTeX, for the native PowerPoint equations (pptx_math: LaTeX -> OMML by pandoc); the
# images above are the fallback of each equation
LATEX = {
    "raw": r"\mathbf{x}_t=\left(p_{ijt}\right)_{(i,j)\in\mathcal{E}_\mathrm{u}}\in\mathbb{R}^{148}",
    "P": r"\mathcal{P}_{ijt}=\left\{p_{ijt},\ p_{ij,t+1},\ \ldots,\ p_{ij,t+w-1}\right\}",
    "mu": r"\mu_{ijt}",
    "v": r"v_{ijt}",
    "sigma": r"\sigma_{ijt}=\sqrt{v_{ijt}}",
    "T": r"T_{ij}=Q_{0.99}\left(\left\{\sigma_{ijt}\mid t\in\mathcal{T}_0\right\}\right)",
    "T0": r"\mathcal{T}_0",
    "m": r"m_{ijt}",
    "f1": r"f^{(1)}_{ijt}=\ln\frac{\sigma_{ijt}}{T_{ij}}",
    "f2": r"f^{(2)}_{ijt}=\mu_{ijt}-m_{ijt}",
    "f3": r"f^{(3)}_{ijt}=f^{(1)}_{ij,t-w+1}",
    "std": r"z'=\frac{z-\bar{z}}{\sigma_z}",
    "in": r"\mathbf{f}_t=\left(f^{(1)}_{ijt},\ f^{(2)}_{ijt},\ f^{(3)}_{ijt}\right)_{(i,j)\in\mathcal{E}_\mathrm{u}}\in\mathbb{R}^{444}",
}
assert set(LATEX) == set(EQ)


def main():
    for k, eq in EQ.items():
        fig = plt.figure(figsize=(8, 1.2))
        fig.text(0.0, 0.5, eq, fontsize=18, va="center", ha="left")
        fig.savefig(os.path.join(HERE, f"fig_eq_{k}.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)
        print(k)


if __name__ == "__main__":
    main()

"""
t107: the equations of the processed input (the threshold method) as images for the slides, one image per equation,
math only (the Japanese labels are written on the slide in its own font). Rendered with matplotlib mathtext (STIX,
LaTeX look) at 18 pt and 300 dpi with a transparent background, so an image put on a slide at its natural size has
18-pt characters.

  fig_eq_sd    SD of the 10-min window of link l starting at sample t (K = the received samples of the 17, |K| >= 5;
               in the code the SD is floored at 0.3 dB, written on the slide)
  fig_eq_T     T_l = 99th percentile of the SD over the weekend daytime windows W
  fig_eq_x1    揺れ          x1 = ln(SD / T) (natural logarithm, np.log in the code)
  fig_eq_x2    強さの変化    x2 = window mean - median of the same day's 7:00-8:30 samples M
  fig_eq_x3    直前の10分の揺れ x3(t) = x1(t - 16)
  fig_eq_in    the input vector of one decision: 148 links x 3 = 444 values

Output fig_eq_*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["mathtext.fontset"] = "stix"
EQ = {
    "sd": r"$\mathrm{SD}_\ell(t)=\sqrt{\dfrac{1}{|K|-1}\sum_{k\in K}\left(r_\ell(k)-\bar{r}_\ell(t)\right)^2}$",
    "T": r"$T_\ell=P_{99}\left\{\,\mathrm{SD}_\ell(t)\ \middle|\ t\in W\,\right\}$",
    "x1": r"$x^{(1)}_\ell(t)=\ln\dfrac{\mathrm{SD}_\ell(t)}{T_\ell}$",
    "x2": r"$x^{(2)}_\ell(t)=\bar{r}_\ell(t)-\mathrm{med}\left\{\,r_\ell(k)\ \middle|\ k\in M\,\right\}$",
    "x3": r"$x^{(3)}_\ell(t)=x^{(1)}_\ell(t-16)$",
    "in": r"$\boldsymbol{x}(t)=\left[\,x^{(1)}_\ell(t),\ x^{(2)}_\ell(t),\ x^{(3)}_\ell(t)\,\right]_{\ell=1,\ldots,148}\in\mathbb{R}^{444}$",
}


def main():
    for k, eq in EQ.items():
        fig = plt.figure(figsize=(8, 1.2))
        fig.text(0.0, 0.5, eq, fontsize=18, va="center", ha="left")
        fig.savefig(os.path.join(HERE, f"fig_eq_{k}.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        print(k)


if __name__ == "__main__":
    main()

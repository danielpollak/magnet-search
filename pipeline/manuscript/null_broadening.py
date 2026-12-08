"""Numbers for the worked example of the sigma-hat correction (quantifying_modulation_B.tex,
the paragraph after Eqn eq:c-hat-null): how many extra positives the naive Rayleigh null
gives when sigma is estimated from M reference frequencies.

Setup, as in the text: recording time T = 60 s, stimulus frequency f_s = 3 Hz, reference
band 0.9-1.1 f_s, so M = 0.2 f_s T = 36 reference frequencies and eps = 1/(2 sqrt M) = 1/12.

Exact null. sigma_hat^2 = (1/2M) sum_n (X_n^2 + Y_n^2) over the M reference coefficients
(magpyneto2.statistics.get_sgm), so 2M sigma_hat^2 / sigma^2 ~ chi^2_{2M}, independent of the
stimulus-frequency coefficient, whose |c|^2 / sigma^2 ~ chi^2_2. Hence
c_hat^2 / 2 ~ F(2, 2M), and
    P(c_hat > r) = (1 + r^2 / 2M)^(-M).
The naive Rayleigh threshold at p < alpha is r* = sqrt(-2 ln alpha); under the exact null it
is exceeded with probability (1 + ln(1/alpha) / M)^(-M). The text cites that rate and its
excess over alpha.

This is NOT what the pipeline computes: its p-values use the log-normal approximation
(normalized_Fourier_PDF_corrected), which gives a smaller excess (1.23% vs 1.31% here). The
user chose (2026-12-07) to cite the exact value in the text and leave the pipeline as it is.
Both are printed below for reference; a Monte Carlo of the definition checks the exact one.

Usage:
    python pipeline/manuscript/null_broadening.py   # writes the null_broadening block of numbers.tex
"""
import numpy as np

import tex_numbers

T = 60.0          # recording time (s)
F_S = 3.0         # stimulus frequency (Hz)
BAND = 0.10       # reference band half-width, fraction of f_s (0.9-1.1 f_s)
ALPHA = 0.01      # naive Rayleigh detection threshold


def exact_tail(r, M):
    """P(c_hat > r) under the exact null, c_hat^2/2 ~ F(2, 2M)."""
    return (1 + r**2 / (2 * M)) ** (-M)


def monte_carlo_tail(r, M, n=4_000_000, seed=0):
    """P(c_hat > r) by drawing |c|^2/sigma^2 ~ chi2_2 and sigma_hat^2/sigma^2 ~ chi2_2M / 2M."""
    rng = np.random.default_rng(seed)
    c2 = rng.chisquare(2, n)
    s2 = rng.chisquare(2 * M, n) / (2 * M)
    return np.mean(c2 / s2 > r**2)


def pipeline_tail(r, M):
    """P(c_hat > r) under the pipeline's log-normal approximation (for reference only)."""
    from magpyneto2 import statistics as S
    xx, yy = S.normalized_Fourier_PDF(upper=8.0)
    # get_epsilon takes the per-side bin count Q, with M = 2Q reference frequencies
    pdf = S.normalized_Fourier_PDF_corrected(xx, xx, yy, S.get_epsilon(M / 2))
    cdf = S.normalized_Fourier_CDF_corrected(pdf, xx)
    return 1 - np.interp(r, xx[1:], cdf)


def main():
    M = int(round(2 * BAND * F_S * T))
    eps_inv = 2 * np.sqrt(M)
    r_star = np.sqrt(-2 * np.log(ALPHA))

    rate = exact_tail(r_star, M)
    mc = monte_carlo_tail(r_star, M)
    assert abs(mc - rate) < 4 * np.sqrt(rate / 4_000_000), (mc, rate)
    excess = 100 * (rate / ALPHA - 1)

    print(f"M = {M}, eps = 1/{eps_inv:g}, naive threshold r* = {r_star:.4f} (p < {ALPHA})")
    print(f"exact null:    P(c_hat > r*) = {rate:.5f}  (Monte Carlo {mc:.5f})  -> {excess:.1f}% more positives")
    pl = pipeline_tail(r_star, M)
    print(f"pipeline null: P(c_hat > r*) = {pl:.5f}  -> {100 * (pl / ALPHA - 1):.1f}% more positives (not cited)")

    assert float(eps_inv).is_integer(), "eps is cited as 1/<integer>"
    tex_numbers.write_numbers("null_broadening", {
        "n_ref_freqs_example": M,
        "eps_inv_example": int(eps_inv),
        "pct_naive_fp_exact": f"{100 * rate:.2f}",
        "pct_naive_excess_exact": f"{excess:.0f}",
    })


if __name__ == "__main__":
    main()

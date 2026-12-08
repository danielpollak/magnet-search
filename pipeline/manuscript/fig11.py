"""Appendix Figure 11 (fig:NFR): the NFC null distribution on real data.

Panel A (ported from cell 212 of the deleted MM_Analysis_2.ipynb; recover
with `git show da496e4^:MM_Analysis_2.ipynb`): NFC histogram at 4 Hz for the
275 units of one zebra finch recording (Matt Rosenberg's recording 2,
`magneto_settled_10min_FG085_g0`, 3 Hz magnetic stimulation, so 4 Hz was
never stimulated), against the eps-corrected null. Spike times from
github.com/markusmeister/MagnetSearch data_in/r2_magneto_settled_10min_FG085_g0.pickle,
stored as data/precomputed/fig11_mhr_r2/r2_spike_times.npz (npz, not pickle,
so aggregate.py's precomputed/**/*.pickle glob never picks it up), with that
repo's recording table next to it. As the notebook: spikes clipped to
T = 396 s, units with > 0.5 spikes/s kept, reference frequencies = the 1/T
grid from ceil(3.6 T)/T to below floor(4.4 T)/T minus 4 Hz itself (315), null
eps = 1 / (2 sqrt(315)) (statistics.get_epsilon's 1/(2 sqrt(2M)), 2M = 315).
The vertical line is the null's 99th percentile (the notebook drew 98%).

Panel B: the same test on every neuron of Fig 2C.

Panel B: if the eps-corrected null of the NFC is right, then p-values from
the very neurons of Fig 2C, computed at a frequency that is neither the
stimulus frequency nor one of its harmonics, must be Uniform(0, 1).

Population: exactly Fig 2C's (fig2.plot_fig2): every magnetic-experiment
neuron (statistics.get_poscontrols_negresults), one recording each, the one
closest to 3 Hz (fig3.one_recording_per_neuron), rows with a p-value only
(owl has none). Spiking and imaging alike.

Test frequency: f' = f / phi (phi = golden ratio, f' = 0.618 f) for every
recording. phi is the "most irrational" number, so f' is far from every
small-integer ratio of f (no harmonic or subharmonic of the stimulus lands
on or near it), and below f, so it stays under the imaging Nyquist frequency
(0.49-0.5 Hz) for the 0.3/0.4 Hz zebrafish.
  - Spike trains: f' is snapped to the nearest bin of the recording's own 1/T
    grid (T = fit_fourier_sig's max(period)/f), as the stimulus frequency is,
    so the reference coefficients are the standard grid around it.
  - Imaging: fit_Fourier's default align="shift" evaluates the transform on a
    grid shifted onto f' exactly (as production does for the 2022 Q1 fish).
Everything else is the real analysis's: same spike trains / traces (checked:
recomputing at f reproduces the parquet's NFC), same off-frequency bin count
M on each side (so the null is the identical eps-corrected distribution),
p-values via statistics.corrected_pvalues. Each recording's window f' +/- M
bins is checked to stay strictly between 0 Hz and f.

Panel B question: if the eps-corrected null is right, p-values at a
non-stimulus frequency must be Uniform(0, 1) (see above). f_s/phi came out
about 2 sigma high at p < 0.05 (5.6% vs 5%); other non-harmonic ratios
0.55-1.8 f_s give 4.0-6.0% (checked 2026-12-03, kept as is).

Outputs:
  data/manuscript/fig11_offfreq_pvalues.parquet   panel B per-neuron p-values (cache)
  data/manuscript/fig11_offfreq_frequencies.csv   base -> test frequency table
  figs/paper/appendix/NFR_null_calibration.pdf             the figure (A and B)

Usage (magneto2 env):
    python pipeline/manuscript/fig11.py [--recompute]
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm.auto as tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magpyneto2 import statistics
from magpyneto2.engert_helpers import fit_Fourier
from pipeline import body_outline
from pipeline.analysis_stages import engert as engert_stage
from pipeline.analysis_stages import medaka as medaka_stage
from pipeline.schema import load_experiment

import format_parameters as FP
import fig3
import fig4s_fig3_populations as f4s

_REPO_ROOT = Path(__file__).resolve().parents[2]
PHI = (1 + 5 ** 0.5) / 2
RATIO = 1 / PHI
CACHE = _REPO_ROOT / "data" / "manuscript" / "fig11_offfreq_pvalues.parquet"
FREQ_TABLE = _REPO_ROOT / "data" / "manuscript" / "fig11_offfreq_frequencies.csv"
OUT = Path(FP.APPENDIX_DIR) / "NFR_null_calibration.pdf"
R2_SPIKES = _REPO_ROOT / "data" / "precomputed" / "fig11_mhr_r2" / "r2_spike_times.npz"
A_T, A_FS, A_RATE_MIN = 396.0, 4.0, 0.5
INSET_PMAX = 0.05


def fig2c_population():
    df = pd.read_parquet(FP.PARQUET_PATH)
    neg, _, _ = statistics.get_poscontrols_negresults(df)
    one = fig3.one_recording_per_neuron([neg])
    return one.loc[one.p_value.notna()].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Spiking
# ---------------------------------------------------------------------------
def spiking_rows(pop):
    sp = pop.loc[~pop.species.isin(f4s.IMAGING_SPECIES)]
    groups = f4s.load_groups(sp)  # checks NFC at f reproduces the parquet
    out = []
    for g in groups:
        rdf = pop.loc[g["rows"]]
        f, T = g["f"], float(g["T"])
        M = int(g.get("Q_bins") or statistics.bins_for_fraction(f, g["Q_frac"], 1 / T))
        if not np.all(rdf.Q.to_numpy() == M):
            raise ValueError(f"{rdf.rec.iloc[0]}: M {M} != parquet Q {rdf.Q.unique()}")
        k0 = f * T
        k = int(round(RATIO * k0))
        f_test = k / T
        if not (k - M > 0 and k + M < round(k0)):
            raise ValueError(f"{rdf.rec.iloc[0]}: window {k}+/-{M} bins reaches 0 Hz or f (bin {k0:.1f})")
        NFC_f = statistics.fourier_analysis(g["spks"], f, Q=M, T=T)[-1]
        NFC = statistics.fourier_analysis(g["spks"], f_test, Q=M, T=T)[-1]
        out.append(pd.DataFrame({
            "row": g["rows"], "f": f, "f_test": f_test, "M": M, "T": T,
            "p_stim_recomputed": statistics.corrected_pvalues(np.ravel(NFC_f), M),
            "NFC_test": np.ravel(NFC), "p_test": statistics.corrected_pvalues(np.ravel(NFC), M)}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Imaging
# ---------------------------------------------------------------------------
def _imaging_configs():
    out = {}
    for yml in sorted((_REPO_ROOT / "experiments").glob("*.yml")):
        cfg = load_experiment(str(yml))
        if cfg.paradigm == "engert":
            out[cfg.name] = cfg
        elif cfg.paradigm == "medaka":
            out[os.path.basename(cfg.session_path.rstrip("/\\")) + ".tif"] = cfg
    return out


def imaging_rows(pop):
    cfgs = _imaging_configs()
    im = pop.loc[pop.species.isin(f4s.IMAGING_SPECIES)]
    out = []
    for rec, rdf in tqdm.tqdm(im.groupby("rec"), desc="imaging"):
        cfg = cfgs[rec]
        stage = medaka_stage if cfg.paradigm == "medaka" else engert_stage
        F, _, included, _ = stage._load_from_nwb(
            cfg.nwb_path(), cfg.iscell_threshold, cfg.npix_threshold,
            outline=body_outline.params_for(cfg.body_outline),
            coverage_min=cfg.coverage_threshold, sample_period=cfg.sample_period)
        pos = {roi: i for i, roi in enumerate(np.where(included)[0])}
        F = F[[pos[int(i)] for i in rdf.id]]
        f, sp = float(rdf.freq.iloc[0]), cfg.sample_period
        (M,) = rdf.Q.unique().astype(int)
        N = min(int(120 * (F.shape[1] // 60)), F.shape[1])
        res = 1 / (N * sp)
        NFC_f, *_ , M_f, _ = fit_Fourier(F, T=sp, f=f, Q_frac=cfg.analysis.Q_frac)
        if M_f != M or not np.allclose(NFC_f, rdf.NFC.to_numpy(), rtol=1e-6, atol=1e-9):
            raise ValueError(f"{rec}: NFC/M at {f} Hz does not reproduce the parquet's")
        f_test = RATIO * f
        # Q_frac giving exactly the real analysis's M at f_test
        NFC, _, _, win, M_t, _ = fit_Fourier(F, T=sp, f=f_test, Q_frac=M * res / f_test)
        if M_t != M or not (win.min() > 0 and win.max() < f):
            raise ValueError(f"{rec}: test window {win.min():.4f}-{win.max():.4f} Hz, M {M_t}")
        NFC = np.asarray(NFC)
        out.append(pd.DataFrame({
            "row": rdf.index.to_numpy(), "f": f, "f_test": f_test, "M": M, "T": N * sp,
            "p_stim_recomputed": statistics.corrected_pvalues(np.asarray(NFC_f), M),
            "NFC_test": NFC, "p_test": statistics.corrected_pvalues(NFC, M)}))
    return pd.concat(out, ignore_index=True)


def compute(pop):
    res = pd.concat([spiking_rows(pop), imaging_rows(pop)], ignore_index=True)
    res = res.set_index("row").sort_index()
    if len(res) != len(pop):
        raise ValueError(f"{len(res)} results for {len(pop)} neurons")
    out = pop.join(res)
    dp = np.abs(out.p_stim_recomputed - out.p_value)
    print(f"p at f recomputed vs parquet: max |diff| {dp.max():.2e}")
    return out


# ---------------------------------------------------------------------------
# Table and figure
# ---------------------------------------------------------------------------
def frequency_table(df):
    df = df.assign(modality=np.where(df.species.isin(f4s.IMAGING_SPECIES), "imaging", "spiking"))
    t = (df.groupby(["modality", "f"])
           .agg(species=("species", lambda s: ", ".join(sorted(s.unique()))),
                recordings=("rec", "nunique"), neurons=("id", "size"),
                f_test_min=("f_test", "min"), f_test_max=("f_test", "max"),
                M=("M", lambda m: f"{int(m.min())}" if m.nunique() == 1 else f"{int(m.min())}-{int(m.max())}"))
           .reset_index().sort_values(["modality", "f"]))
    t["f_test_nominal"] = t.f * RATIO
    t["f_test / f"] = t.f_test_min / t.f
    t.to_csv(FREQ_TABLE, index=False)
    return t


def panel_A_nfc():
    """NFC at A_FS for the r2 units above A_RATE_MIN, and the null's eps."""
    z = np.load(R2_SPIKES)
    spks = [z[k][z[k] < A_T] for k in sorted(z.files)]
    spks = [x for x in spks if len(x) > A_RATE_MIN * A_T]
    T, fs = A_T, A_FS
    fre = np.arange(np.ceil(0.9 * fs * T) / T, np.floor(1.1 * fs * T) / T, 1 / T)
    i0 = int(round(fs * T - np.ceil(0.9 * fs * T)))
    assert np.isclose(fre[i0], fs)
    fou = np.array([np.exp(-2j * np.pi * fre[:, None] * x).sum(axis=1) / T for x in spks])
    ref = np.delete(fou, i0, axis=1)
    nfc = np.abs(fou[:, i0]) / np.sqrt(0.5 * np.mean(np.abs(ref) ** 2, axis=1))
    return nfc, 1 / (2 * np.sqrt(ref.shape[1]))


def plot_A(ax):
    nfc, eps = panel_A_nfc()
    counts, bins, _ = ax.hist(nfc, bins=50, color="r", alpha=0.5)
    R, YY = statistics.normalized_Fourier_PDF(upper=max(6.0, nfc.max() * 1.1))
    pdf = statistics.normalized_Fourier_PDF_corrected(R[1:], R[1:], YY[1:], eps)
    cdf = statistics.normalized_Fourier_CDF_corrected(pdf, R[1:])
    q99 = np.interp(0.99, cdf, R[2:])
    keep = R[1:] <= nfc.max() * 1.1
    ax.plot(R[1:][keep], len(nfc) * (bins[1] - bins[0]) * pdf[keep], color="blue", lw=FP.LW_TRACE, label="Null")
    ax.axvline(q99, color="blue", alpha=0.5, lw=FP.LW_REFERENCE, label="99%")
    ax.set(xlabel="Normalized Fourier response at 4 Hz", ylabel="Number of cells", xlim=(0, None))
    ax.set_title(f"One recording (N={len(nfc)})", fontsize=FP.FS_BODY)
    ax.legend(fontsize=FP.FS_LEGEND, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    print(f"Panel A: {len(nfc)} units, NFC {nfc.min():.3f}-{nfc.max():.3f}, eps {eps:.4f}, "
          f"99th pct {q99:.3f}, {np.sum(nfc > q99)} above")


def plot_B(ax, df):
    p = np.sort(df.p_test.to_numpy(float))
    n = len(p)
    x = statistics.ECDF_P_GRID
    statistics.plot_binomial_ecdf_band(ax, n)
    ax.plot(x, statistics.ecdf_minus_uniform(p, x), color=FP.COLOR_MAG, lw=FP.LW_TRACE)
    ax.axhline(0, color=FP.COLOR_NULL, ls="--", lw=FP.LW_REFERENCE, alpha=0.6)
    ax.set(xlim=(0, 1), xlabel="p-value at $f_s/\\varphi$", ylabel="ECDF - uniform")
    ax.set_ylim(-0.02, 0.05)
    ax.set_title(f"All magnetic experiments (N={n})", fontsize=FP.FS_BODY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # Inset: the ECDF itself near zero, against the uniform CDF and its band.
    ins = ax.inset_axes((0.62, 0.62, 0.36, 0.34))
    xi = np.linspace(0, INSET_PMAX, 201)
    half = 1.959964 * np.sqrt(xi * (1 - xi) / n)
    ins.fill_between(xi, xi - half, xi + half, color="#d9d9d9", lw=0)
    ins.plot(xi, xi, color=FP.COLOR_NULL, ls="--", lw=FP.LW_REFERENCE)
    ins.plot(xi, np.searchsorted(p, xi, side="right") / n, color=FP.COLOR_MAG, lw=FP.LW_TRACE)
    ticks = [0, INSET_PMAX / 2, INSET_PMAX]
    labels = ["0", f"{INSET_PMAX / 2:g}", f"{INSET_PMAX:g}"]
    ins.set(xlim=(0, INSET_PMAX), ylim=(0, INSET_PMAX), xticks=ticks, yticks=ticks)
    ins.set_xticklabels(labels)
    ins.set_yticklabels(labels)
    ins.tick_params(labelsize=FP.FS_LEGEND - 1, length=2, pad=1)
    ins.set_xlabel("p-value", fontsize=FP.FS_LEGEND, labelpad=1)
    ins.set_ylabel("ECDF", fontsize=FP.FS_LEGEND, labelpad=1)
    for side in ("top", "right"):
        ins.spines[side].set_visible(False)
    for a in (0.01, 0.05):
        print(f"Panel B: fraction p < {a}: {np.mean(p < a):.4f}  (expected {a}, "
              f"95% band +/- {1.96 * np.sqrt(a * (1 - a) / n):.4f})")


def plot(df, out=OUT):
    matplotlib.rc("font", family=FP.FONT_FAMILY, size=FP.FS_BODY)
    fig, (ax_A, ax_B) = plt.subplots(1, 2, figsize=(FP.MAIN_FIG_WIDTH, 2.6),
                                     gridspec_kw=dict(wspace=0.35))
    plot_A(ax_A)
    plot_B(ax_B, df)
    for ax, letter in ((ax_A, "A"), (ax_B, "B")):
        ax.annotate(letter, xy=(-0.18, 1.06), xycoords="axes fraction", fontfamily="arial",
                    fontsize=12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description="Appendix Fig 11: NFC null on real data")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if CACHE.exists() and not args.recompute:
        df = pd.read_parquet(CACHE)
    else:
        df = compute(fig2c_population())
        df.to_parquet(CACHE)
    t = frequency_table(df)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.to_string(index=False))
    plot(df)


if __name__ == "__main__":
    main()

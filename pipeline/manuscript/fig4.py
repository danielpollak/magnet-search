"""Fig 4 — modulation strength vs firing rate and q-value responder counts.

Pools a pigeon-HP "pseudopopulation" -- real ("mag" contingency) spike
trains from every experiment YAML with species=="Pigeon" and area=="HP" --
then synthetically modulates the pooled units to show detection thresholds.
Pooling this way (instead of a single recording) keeps Fig4's population
consistent with the "Pigeon HP" population Fig2/Fig3 already report on.

Each pigeon-HP site contains 6-10 separate magnetic recordings, which are
CONCATENATED end-to-end into one non-overlapping timeline per site before a
unit's spikes are pooled (see concat_mag_recs, and EQUAL_WINDOW_S for why
this is not optional). Every unit is then truncated to the first
EQUAL_WINDOW_S (350 s) of its site's timeline (see
truncate_pseudopop_to_window), so the four sites -- whose full timelines run
352.5-784.8 s -- contribute equal-length observations, and must hold at
least MIN_SPIKES (50) spikes over that shared window to be pooled at all.
This applies to the whole file, not just one panel: the same `spks` list feeds panel A's example
unit, panel B's scatter, compute_sensitivity's top-decile ranking and panels
C/D's responder sweep, so doing either step anywhere but at the loader would
leave those panels describing different populations.
Panel C ports fig4_pilot.py's Storey q-value/FDR responder-count heatmap
onto this file's full pseudopopulation. Panel D repeats that exact
analysis restricted to the top decile (>=90th percentile) by a synthetic-
baseline sensitivity proxy (spk_count/T/2/sigma, computed at this file's
own simulation frequency/Q -- see compute_sensitivity) -- deliberately NOT
the REAL per-unit sens column in data/manuscript/all_fourier_df.parquet
that fig4_pilot.py itself used to select its own (single, subsampled)
population, so this file's population stays fully self-contained from
local NWBs with no aggregate.py/parquet dependency. Panel B (FR vs NFC
scatter) marks those same top-decile-sensitivity units with a black
outline. The old excess-suspects-vs-modulation-amplitude panel (formerly
"B", a single % modulated slice, long before today's B/C/D letters were
reassigned to their current panels) was dropped once the responder-count
heatmap's 2D amplitude x participation sweep made it a strict
generalization -- every "% modulated" line the old panel plotted is one
row of that heatmap's grid.

Panels C/D average N_REPEATS (10) independent random draws of which units
are in the modulated pool at each (participation, amplitude) grid cell,
rather than the single deterministic evenly-rank-spaced pool used
previously -- this washes out a banding/staircase artifact the fixed pool
selection produced. This is affordable despite the added repeats because
compute_responder_df builds a per-unit NFC lookup table ONCE per amplitude
value (a unit's NFC doesn't depend on which other units are also
modulated), so the repeats only add cheap FDR-recombination work, not
more Fourier computation -- see compute_responder_df's docstring for the
full mechanism. compute_responder_df returns every raw per-repeat row
(tagged by a `repeat` column); plot_fig4 does the actual averaging via an
explicit, commented groupby-mean step immediately before each panel's
pivot() call, so the load -> average -> plot flow is visible directly in
the plotting code.

Requires:
  data/{experiment}.nwb for every discovered pigeon-HP experiment
  seaborn

Cached simulation results are saved to data/manuscript/ on first run and
reused on subsequent runs (pass --recompute to force a fresh simulation).
Every sweep (panels B, C, D) is embarrassingly parallel across its grid
cells -- pass --workers N (N>1) to fan them out across a multiprocessing
Pool, same convention as pipeline/processing.py's/analysis.py's --workers.
With N>1, each worker renders its own tqdm progress bar (see
_run_parallel) instead of one pooled counter, so progress is visible
per-worker -- in a terminal or a notebook cell alike.

At the current grid resolution --workers is worth setting for exactly one
step: compute_responder_df's per-amplitude NFC lookup table, which is
~50 min single-process and ~2.5 min at --workers 24. Panels C/D's responder
sweep itself, once the dominant cost, is now seconds -- every cell shares
one pinned null distribution instead of rebuilding it (see
compute_responder_df's `pvalue_upper`) -- so it deliberately stays
in-process below _SWEEP_PARALLEL_MIN_CELLS rather than paying Windows
pool-spawn overhead that exceeds the work itself.

Usage:
    python pipeline/manuscript/fig4.py
    python pipeline/manuscript/fig4.py --workers 8
    python pipeline/manuscript/fig4.py --experiments 20230413_firstsite 20230415
    python pipeline/manuscript/fig4.py --recompute
"""
import argparse
import os
from multiprocessing import Pool, RLock
from pathlib import Path

# Detect if running in Jupyter notebook (must do this before matplotlib.use)
try:
    from IPython import get_ipython
    in_notebook = get_ipython() is not None
except ImportError:
    in_notebook = False

import matplotlib
if not in_notebook:
    matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns
import tqdm.auto as tqdm

from magpyneto2 import statistics
from pipeline import nwb_io
from pipeline.schema import load_experiment

import format_parameters as FP
import tex_numbers

# Anchored to this file's own location (repo_root/pipeline/manuscript/fig4.py
# -> repo_root), not the process's CWD -- previously these were plain
# CWD-relative strings ("data/manuscript/..."), which silently wrote (and
# once got committed) a stray duplicate cache under
# pipeline/manuscript/data/manuscript/ when this script was run with CWD set
# to its own directory (e.g. from a Jupyter notebook there) instead of the
# repo root the docstring's own usage examples assume.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_EXPERIMENTS_DIR = _REPO_ROOT / "experiments"

# Every pooled unit is observed over the SAME window: the first
# EQUAL_WINDOW_S seconds of its experiment's own CONCATENATED timeline (see
# concat_mag_recs and truncate_pseudopop_to_window).
#
# Why a concatenated timeline at all: each pigeon-HP site contributes 6-10
# separate magnetic recordings, and nwb_io.build_modulation_frame hands back
# RECORDING-LOCAL spike times (`all_sts - beginning_time`, see the
# local_offset comment there) because that is what fit_fourier_sig wants --
# it groups by ("rec", "freq"), so a group is always one rec and local times
# are exactly right. Pooling a unit's recs, as this file does, is the one
# thing that convention cannot survive: every rec's magnetic epoch starts
# ~30-60 s into that rec, so a naive groupby("id") OVERLAYS all 6-10 recs on
# one ~30-90 s axis instead of laying them end to end. That inflated every
# firing rate by however many recs the unit appeared in (6-13x, varying by
# site) and left fourier_analysis's T at ~60 s when 350-785 s had really been
# observed. concat_mag_recs shifts each rec onto a single non-overlapping
# timeline instead.
#
# 350 s is the largest round window every site can supply -- the four sites'
# concatenated durations are 544.8, 465.8, 784.8 and 352.5 s. Because a unit
# is recorded for its site's whole timeline whether or not it fires in every
# rec, nothing needs dropping for spanning too little: the old
# first-to-last-spike span test (and the "duration banding" it was written to
# fix, which was itself an artifact of the overlay) is gone, and only a
# min-spike floor remains.
EQUAL_WINDOW_S = 350.0
# 50 spikes over the WHOLE concatenated, window-truncated spike train -- not
# the legacy per-(unit, rec) 50-spike threshold, which is still disabled at
# the build_modulation_frame call (see load_unit_spks_for_experiment). The two
# are different rules: the per-rec one discards real spikes from recs a unit
# fired sparsely in while still charging it those recs' seconds, whereas this
# one only asks that the pooled train be worth a Fourier estimate at all.
# Below it a unit is not a measurement: at 6-49 spikes over 350 s its NFC sits
# at the Rayleigh null median (~1.18) at every modulation amplitude the
# simulation applies, so it contributes an undetectable-by-construction floor
# to panel B and nothing but denominator to panels C/D. It also made panel B's
# left edge visibly QUANTIZED -- the smallest achievable rates are 6/350,
# 7/350, ... Hz, so sub-0.02 Hz units were all literally 6-spike trains.
MIN_SPIKES = 50  # same floor load_unit_spks_for_experiment applies at load time
# Two tag components beyond the window length, because two changes have each
# altered what a given nominal window MEANS:
#   "concat"  -- every cache predating it was computed on the OVERLAID
#                timeline, where the same nominal window was a completely
#                different observation of every unit.
#   "allspk"  -- min_spikes=0 on the build_modulation_frame call (see
#                load_unit_spks_for_experiment): restores the ~4% of
#                in-window spikes the per-rec 50-spike threshold discarded,
#                and admits units that cleared it in no single rec, so the
#                pooled population itself is larger.
#   "min50"   -- MIN_SPIKES raised 6 -> 50, applied to the pooled, truncated
#                train (see MIN_SPIKES): a strictly smaller population again,
#                and every panel's denominator with it.
# None of an old "..._60s.pkl", "..._concat350s.pkl" or
# "..._concat350s_allspk.pkl" may be silently reloaded as if it matched the
# current definition.
_WINDOW_TAG = f"concat{EQUAL_WINDOW_S:g}s_allspk_min{MIN_SPIKES:d}"

# Panel B's three synthetic modulation amplitudes. A [0, 0.1, 0.2] variant
# was tried -- with MIN_SPIKES at 50 it put both non-zero conditions astride
# the null line (15.6% and 38.8% of units above it, against 60.5%/95.4%
# here) -- and rejected on looks; the panel reads better with the separation
# these give. Deliberately NOT the same triple as panel A's rasters
# ([0, 0.5, 1], see panel_A_axes): panel A needs modulation visible by eye
# in a single unit's raster, panel B needs a population spread -- different
# jobs, and coupling them would compromise one of the two.
# Defined here, well above the panel B code that consumes it, only because
# the cache-path block below derives _AMP_TAG from it.
AMPLITUDES_FIG4B = [0.0, 0.3, 0.6]

# Panel B y-axis cap -- see the set_ylim call in plot_fig4 for why.
NFC_YLIM_TOP = 40

# _pigeon_hp_pseudopop suffix: deliberately distinct from the old
# single-recording cache filenames (modulation_strength_vs_excess_count.pkl /
# modulation_strength_vs_FR.pkl) so a stale single-session cache can never be
# silently reused now that the population is pooled across experiments. The
# old files, if present, are simply orphaned -- harmless, untracked. (The
# excess-count cache itself -- CI_DF_CACHE -- was dropped along with the
# panel it fed; qvalue_responder_df_pigeon_hp_pseudopop.pkl, if a stale copy
# lingers, is unaffected.) FR_DF_CACHE additionally carries a "_v3" suffix:
# compute_fr_df's FR values have changed meaning twice now -- v2 normalized
# by each unit's own experiment's mag-trial window T; v3 bounded T by each
# unit's own first-to-last-spike span, a strictly tighter per-unit bound;
# v3_{_WINDOW_TAG} (current) divides instead by the one common observation
# window every unit now shares, see unit_firing_rates -- so any older
# _pigeon_hp_pseudopop.pkl / "_v2".pkl / unstamped "_v3".pkl left on disk is
# stale and must not be silently reloaded. It carries an _A amplitude
# component too, derived from AMPLITUDES_FIG4B rather than bumped by hand:
# the `mod` column holds those amplitudes and plot_fig4 looks its legend up
# by them, so reloading a frame computed at a different triple would draw an
# empty legend over the wrong points -- the same failure
# fig4B_nfc_vs_Sa.py's own cache-key hash exists to prevent. Deriving it
# means editing AMPLITUDES_FIG4B is sufficient on its own. Every cache path below
# is additionally stamped with _WINDOW_TAG, so changing EQUAL_WINDOW_S (which
# changes both which units are pooled and how much of each one is kept, hence
# every NFC in every panel) can never silently reload a pickle computed for a
# different window.
_AMP_TAG = "A" + "-".join(f"{a:g}" for a in AMPLITUDES_FIG4B)
# Simulated modulation frequency. 4 Hz since 2026-11-10 (was 5): three of the
# four pooled sites include real 5 Hz magnetic recordings inside the 350 s
# window (15-35% of it), and no pigeon-HP recording used 4 Hz, so the A=0
# baseline carries no real stimulus at the simulated frequency. Every cache
# path is stamped with it (_FREQ_TAG) so a 5 Hz pickle can't be reloaded.
FREQ        = 4
_FREQ_TAG   = f"f{FREQ:g}Hz"
FR_DF_CACHE   = _REPO_ROOT / "data" / "manuscript" / f"modulation_strength_vs_FR_pigeon_hp_pseudopop_v3_{_WINDOW_TAG}_{_AMP_TAG}_{_FREQ_TAG}.pkl"
# "_lineargrid" suffix: AMPLITUDES_RESP/PARTICIPATION_RESP went through a
# log-spaced detour (several different ranges) before settling back on a
# plain linear arange -- any older qvalue_responder_df*.pkl (any "_log*"
# suffix) holds responder counts indexed by one of those OLD grids and must
# not be silently reloaded as if it matched the current one.
# "_halfpart_10rep" suffix (added on top of "_lineargrid"): marks two
# coupled changes made together -- (a) PARTICIPATION_RESP's resolution was
# halved (100 -> 50 points, see its definition below) and (b) each grid
# cell now holds N_REPEATS randomly-pooled repeat rows (a new `repeat`
# column) instead of a single deterministic rank-spaced pool -- see
# compute_responder_df. An old "..._lineargrid.pkl" (one pool per cell, no
# `repeat` column, 100-point participation axis) must never be silently
# reloaded as if it already had repeats or the new grid: either difference
# would otherwise corrupt plot_fig4's pivot()/groupby() silently rather
# than raising a loud error.
RESP_DF_CACHE = _REPO_ROOT / "data" / "manuscript" / f"qvalue_responder_df_pigeon_hp_pseudopop_lineargrid_halfpart_10rep_{_WINDOW_TAG}_{_FREQ_TAG}.pkl"
RESP_DF_TOP_DECILE_CACHE = _REPO_ROOT / "data" / "manuscript" / f"qvalue_responder_df_pigeon_hp_pseudopop_top_decile_lineargrid_halfpart_10rep_{_WINDOW_TAG}_{_FREQ_TAG}.pkl"

SENSITIVITY_PERCENTILE = 90.0  # panel C / panel D outline: top decile by compute_sensitivity

# Panel A palette. Everything in this panel is achromatic on purpose: Fig4 is
# a SIMULATION, and the manuscript reserves blue/orange (FP.COLOR_MAG /
# FP.COLOR_VIS) for real magnetic vs. visual stimulation -- using either here
# would imply a stimulus contingency these synthetic spike trains don't have.
# Within the panel, darkness encodes what's primary: the on-frequency stem
# (the quantity the panel is about) is black, and the off-frequency |c_n|
# cloud and the raster ticks are mid-grey. The PSTH curve is black too --
# it plays no part in the Fourier/NFC computation, but it's the only thing
# in the raster that shows the modulation as a shape rather than as tick
# density, so it reads as a summary of the grey ticks rather than as
# something subordinate to them.
#
# SIGMA_COLOR is black rather than the mid-grey it used to be: sgm_c is the
# literal denominator of the NFC the whole panel is about, so it belongs
# with the stem on the "primary" side of that scheme, and at 0.6 grey it was
# too close to SPECTRUM_DOT_COLOR's 0.45 to separate from the cloud it has
# to be read against. It still sits BEHIND the |c_n| dots: plot_spectrum
# draws its axhline before the scatter, and at matplotlib's equal default
# zorder the later artist wins, so no zorder argument is needed.
SPECTRUM_DOT_COLOR = "0.45"
# Light enough that the A=0 panel's small |c_s| dot, which sits inside the
# cloud, shows through the |c_n| dots drawn over it.
SPECTRUM_DOT_ALPHA = 0.4
SIGMA_COLOR        = "black"
# --rec-boundaries only: the one deliberately non-achromatic element in panel
# A, and only when that flag is passed. It marks where each of the exemplar's
# site's mag recordings starts, which is an annotation about how the pooled
# timeline was built, not part of the simulation -- so it should not be
# mistakable for one of the panel's own greys.
REC_BOUNDARY_COLOR = "#d62728"
# --rec-boundaries appends this many extra panel-A-only pages, one per
# randomly drawn pooled unit (see panel_A_page). Randomly rather than
# hand-picked, and seeded so the same ten units come back on a re-run: the
# pages are there to judge whether horizontal banding in panel A's raster
# lines up with the rec boundaries, and a set chosen by looking for banding
# could not answer that.
# Panel A's exemplar unit, as a '<experiment>:<unit id>' pseudopopulation
# key (see load_pseudopopulation_spks). Hand-picked from the --rec-boundaries
# diagnostic's randomly-drawn pages: at 1056 spikes / 3.02 Hz over the 350 s
# window it is an ordinary mid-rate unit (above the population's own mean
# count, but nowhere near the high-rate tail), its A=0 raster reads as a flat
# baseline, and it shows none of the horizontal banding some higher-rate
# units do -- so the panel illustrates warp_mod's modulation rather than the
# exemplar's own rate drift. Set to None to go back to picking the unit
# nearest the mean spike count automatically (see example_unit_index).
EXAMPLE_UNIT_KEY = "20230413_firstsite:1224"

RANDOM_PANEL_A_UNITS = 10
RANDOM_PANEL_A_SEED = 0
RASTER_COLOR       = "0.45"
PSTH_COLOR         = "black"

# PSTH smoothing: finer bins than the helper's 36 default, with a
# proportionally wider Gaussian (sigma 6/72 bins = 30 deg of phase, vs the
# default's 20 deg), so the curve reads as a smooth modulation envelope
# rather than a 36-segment polyline tracing bin-to-bin Poisson noise.
PSTH_N_BINS      = 72
PSTH_SMOOTH_BINS = 6.0

# Padding on panel A's rasters, as a fraction of the phase span / cycle
# count. Without it the axes limits snap exactly to the data, so spikes at
# phase 0/2*pi and on the first/last cycle are drawn half-under the spines,
# and the PSTH curve's troughs sit right on the bottom spine.
# Panel A's rasters keep only the endpoint/midpoint phase ticks rather than
# statistics._PHASE_TICKS' full five. At FIGSIZE_FIG4's width each raster is
# under an inch wide, and five LaTeX-rendered labels ("0", "$\pi/2$", ...)
# run into each other. Overridden here rather than in the shared helper
# because fig1's rasters are wide enough to keep all five.
RASTER_PHASE_TICKS      = [0, np.pi, 2 * np.pi]
RASTER_PHASE_TICKLABELS = ["0", r"$\pi$", r"$2\pi$"]

RASTER_PAD_X = 0.03
RASTER_PAD_Y = 0.03
PSTH_PAD_Y   = 0.06
# Same treatment for the spectra's magnitude axis, and for the same reason:
# the off-frequency |c_n| cloud sits low on the shared scale (it is what the
# stem is large RELATIVE to), so with the axis snapped to exactly 0 its
# lowest points are drawn half-under the bottom spine and read as part of
# the axis line rather than as data. Kept smaller than PSTH_PAD_Y -- a PSTH
# trough genuinely reaches 0 and needs clearing, whereas the scatter only
# approaches it. Fig1's spectra use the same value, see fig1.py.
SPECTRUM_PAD_Y = 0.03

# Panel B mod-condition hues. Dark2 rather than seaborn's Set1 default, whose
# first two entries are a red and a blue close enough to the manuscript's own
# stimulus colors to be misread as them.
PALETTE_FIG4B = "Dark2"

# AMPLITUDES_FIG4B, which these hues color, is defined further up -- the
# cache-path block needs it to build _AMP_TAG.

# Panel B (ported from fig4_pilot.py) sweep grids -- matches Markus Meister's
# MM_Analysis_3.ipynb notebook's own grids. Named "_RESP" (for the
# responder-count sweep computed below), not "_B" -- the panel letter this
# maps to is a display choice made once, in plot_fig4, not baked into
# identifiers here.
#
# Linear grid, 0.0 through 0.9 (np.arange's stop is exclusive, so this
# does NOT include 1.0) -- reverted back to this after a log-spaced detour
# (logspace(-2,0), then logspace(-1.2,0)) meant to reveal more of the
# detectability contour's shape near small amplitude/participation values;
# on balance this plain linear grid read better. Unlike the previous
# linear grid this file had (AMPLITUDES_RESP starting at 0.1, with
# amplitude=0.0 handled as a separate baseline case -- see
# compute_responder_df), AMPLITUDES_RESP now includes 0.0 directly, so
# compute_responder_df's own amplitude=0.0 baseline-row shortcut skips
# building a redundant (and pivot()-breaking, since it'd duplicate the
# (participation, amplitude) index) task for amplitude==0.0 explicitly.
#
# PARTICIPATION_RESP's resolution was later halved (100 -> 50 points) to
# make room for N_REPEATS-fold repetition (see below) at a comparable
# overall grid cell count: 50 x 10 x 99 = 49,500 cells vs. the old
# 100 x 99 = 9,900 -- a 5x increase, not 10x, since the y-axis got coarser
# at the same time repeats were added. This is affordable because
# compute_responder_df no longer recomputes a Fourier transform per grid
# cell (see its docstring): the actually expensive step now runs only
# ~len(AMPLITUDES_RESP) times total (an NFC lookup table, built once),
# regardless of participation resolution or repeat count.
#
# Each grid cell's modulated pool used to be a single DETERMINISTIC
# rank-spaced subset (evenly spaced by baseline sensitivity rank) -- fully
# reproducible, but this produced a visible banding/staircase artifact in
# panels C/D from pool_size = int(participation * n) truncation interacting
# with that fixed selection. Pool membership is now drawn RANDOMLY per
# repeat (see compute_responder_df), and N_REPEATS independent draws are
# averaged (see plot_fig4's explicit groupby-mean step) specifically to
# wash out that artifact.
AMPLITUDES_RESP    = np.arange(0, 1, 0.01)
PARTICIPATION_RESP = np.arange(0, 1, 0.02)
QVALUE_FDR         = 0.05
# Responder-sweep cell count above which compute_responder_df bothers with a
# worker pool -- at ~0.1 ms/cell this is roughly a minute of serial work,
# comfortably more than pool startup costs. Well above the current grid's
# 49,500 cells; it only trips if PARTICIPATION_RESP/AMPLITUDES_RESP/N_REPEATS
# are refined by an order of magnitude.
_SWEEP_PARALLEL_MIN_CELLS = 500_000
N_REPEATS          = 10  # independent random-pool draws averaged per (participation, amplitude) cell

# Detection criterion for panels C/D: this many responders at q < 0.05 (the
# dotted contour), and the amplitudes at which the manuscript quotes the
# participation needed to reach it (exported to numbers.tex, see main).
DETECTION_RESPONDERS = 10
# Panel C's contours (2026-11-23): responder count -> line style. The
# detection criterion (dotted) plus a looser 3-responder level (dashed).
# Only DETECTION_RESPONDERS feeds the numbers quoted in the Results.
RESPONDER_CONTOURS = {DETECTION_RESPONDERS: "dotted", 3: "dashed"}
QUOTED_AMPLITUDES = (0.05, 0.10, 0.20)
# Pseudopopulation-era panel B threshold (Hz); only fig4B_diagnostics.py's
# and fig4B_nfc_vs_Sa.py's pseudopopulation views still use it.
HIGH_RATE_HZ = 10.0
# Panel B Results sentence (since 2026-11-22): neurons with at least this many
# spikes in the recording Fig 3 tests them on.
HIGH_SPIKE_COUNT = 1000
# Panel B's data (since 2026-11-22): Fig 3's pigeon-HP neurons on Fig 3's own
# spike trains, at each recording's stimulus frequency. "warp": time-warp
# modulation (statistics.warp_mod, as panels A and C-F), not the random-shift
# statistics.modulate the pseudopopulation's compute_fr_df uses.
FIG4B_CACHE = (_REPO_ROOT / "data" / "manuscript" /
               f"fig4b_fig3_trains_pigeon_hp_fstim_nocap_warp_{_AMP_TAG}.pkl")


def discover_pigeon_hp_experiments(experiments_dir: Path):
    """Auto-discover every experiment YAML with species=="Pigeon" and
    area=="HP" -- the same predicate fig3.py uses to build its "Pigeon HP"
    panels off all_fourier_df.parquet -- so Fig4's pseudopopulation tracks
    that set automatically instead of a hardcoded experiment list.
    """
    names = []
    for yml_path in sorted(experiments_dir.glob("*.yml")):
        cfg = load_experiment(yml_path)
        if cfg.species == "Pigeon" and cfg.area == "HP":
            names.append(cfg.name)
    if not names:
        raise ValueError(f"No species=='Pigeon' & area=='HP' experiment YAMLs found in {experiments_dir}")
    return names


def concat_mag_recs(nwbfile, mag_substr):
    """Lay one experiment's magnetic recordings end-to-end onto a single
    non-overlapping timeline.

    Returns (rec_map, total_duration) where rec_map maps a rec name to
    (local_start, duration, offset): subtract `local_start` from that rec's
    recording-local spike times to re-zero them on its own stimulus epoch,
    then add `offset` to place it after every preceding rec. See
    EQUAL_WINDOW_S for why this is necessary at all.

    Both quantities come from the NWB `stimulus_epochs` table rather than
    from the spikes:

      duration    = stop_time - start_time. This is the same T
                    fit_fourier_sig derives for the rec from the period
                    column ((1/freq) * max(period)) -- checked on all 32
                    pigeon-HP mag recs, where the two agree to <= 0.0036 s
                    -- so the concatenated timeline is tiled by exactly the
                    windows the real per-rec analysis uses. Taking it from
                    the epoch table instead of the periods keeps it
                    independent of which units happened to fire.
      local_start = start_time - local_offset_seconds, i.e. the epoch's
                    start expressed in the same recording-local frame as
                    `spk` (write_epochs_table stores start/stop in the
                    aggregated whole-catalog domain, and
                    build_modulation_frame subtracts local_offset_seconds
                    from the spike times only).

    Recs are ordered by `start_time`, i.e. the order they sit in the
    concatenated catalog Kilosort actually sorted. That is deliberately NOT
    the same as sorting by the wall-clock timestamp in the rec NAME --
    20230413_firstsite's catalog runs 15-08, then 15-29 down to 15-11 -- but
    correctness doesn't depend on the choice (any consistent order yields a
    valid non-overlapping timeline, and warp_mod imposes its synthetic
    modulation coherently on whatever timeline it is given), and catalog
    order needs no filename parsing.
    """
    epochs = nwbfile.intervals["stimulus_epochs"].to_dataframe()
    epochs = epochs.loc[[mag_substr in rec for rec in epochs["rec"]]]
    if epochs.empty:
        raise ValueError(
            f"No stimulus_epochs rows matching mag_rec_substring={mag_substr!r}"
        )
    # One epoch per mag rec holds for every pigeon-HP experiment. Guarded
    # rather than assumed: with two windows for one rec, a single
    # (local_start, offset) pair per rec would silently misplace one of them.
    multi = epochs["rec"].value_counts()
    if (multi > 1).any():
        raise ValueError(
            f"Expected one stimulus epoch per mag rec, got "
            f"{multi[multi > 1].to_dict()} -- concat_mag_recs needs extending "
            f"to place each window separately."
        )

    epochs = epochs.sort_values("start_time")
    durations = (epochs["stop_time"] - epochs["start_time"]).values
    local_starts = (epochs["start_time"] - epochs["local_offset_seconds"]).values
    # Exclusive cumulative sum: rec 0 lands at 0, rec i after every rec
    # before it. NOT i * duration[i-1] -- these recs run 47.8-139.0 s within
    # a single site, so a uniform stride would both overlap and leave gaps.
    offsets = np.concatenate([[0.0], np.cumsum(durations)[:-1]])
    rec_map = {rec: (float(ls), float(d), float(o))
               for rec, ls, d, o in zip(epochs["rec"], local_starts, durations, offsets)}
    return rec_map, float(durations.sum())


def load_unit_spks_for_experiment(data_dir: str, experiment: str):
    """Load one pigeon-HP experiment's "mag"-contingency spike trains, one
    spike array per real unit, with that experiment's magnetic recordings
    CONCATENATED end-to-end onto a single non-overlapping timeline (see
    concat_mag_recs).

    Returns (unit_spks, Q_frac, total_duration) where unit_spks maps
    f"{experiment}:{cluster_id}" -> spike-time array on that timeline. The
    namespaced key only exists to keep this experiment's units distinct when
    pooled with other experiments' units downstream -- cluster_id alone is
    not globally unique (see fig2.py/fig3.py's species/date/id dedup key).

    Pooling a unit's recs is meaningful because they share a single Kilosort
    sort. It is NOT what fit_fourier_sig does, though -- that groups by
    ("rec", "freq") and never mixes recs, which is why the concatenation
    above has to be done explicitly here rather than inherited from the real
    analysis path.

    `min_spikes=0` on the build_modulation_frame call, against its default of
    50: that default is a faithful port of legacy process_raw_data_NPIX's
    `if len(st) < 50: continue`, applied PER (unit, rec). It is the right
    convention for the real per-rec analysis -- a 50-spike Fourier estimate
    from one rec is not worth having -- but it is wrong for a pooled,
    concatenated timeline, where a unit's spikes from every rec are counted
    together against one duration. Under the default, a unit is simply absent
    from any rec it fired under 50 times in, so those real spikes vanish
    while the rec's seconds still count toward its firing rate. Measured on
    the four pigeon-HP sites: 2612 of 6200 (unit, rec) pairs were dropped in
    20230414_firstsite alone (every one holding 0-49 real spikes, verified
    against Units.spike_times, max 49 -- versus a minimum of 50 in every
    retained pair), costing 109,563 of 2,891,431 in-window spikes (3.8%)
    across all sites, with 1020 of 1555 units losing some. The bias is
    strongly rate-dependent, so it lands hardest exactly where it matters
    most for a detectability simulation: units firing under 0.5 Hz kept a
    median of just 48% of their spikes.

    The 50 is not abandoned, only moved: MIN_SPIKES re-imposes it once, on
    the pooled train, both here and again after truncation (see
    truncate_pseudopop_to_window). So a unit that fired 20 times in each of
    eight recs is now kept -- 160 real spikes, which the per-rec rule would
    have thrown away entirely -- while a unit with 30 spikes across its whole
    timeline is not, exactly as under the per-rec rule. That is the intended
    trade: this file simulates detectability as a function of firing rate, so
    it must see each unit's actual rate rather than a per-rec-thresholded
    view of it, but a train too sparse to support a Fourier estimate at all
    is not a data point about detectability.
    """
    # Reads the pipeline's own {experiment}.nwb (Phase 7 cutover -- no
    # paradigm writes the legacy {experiment}_processing.pickle anymore),
    # same reproducible-from-NWB principle applied to fig1.py.
    cfg = load_experiment(_EXPERIMENTS_DIR / f"{experiment}.yml")
    nwb_path = Path(data_dir) / f"{experiment}.nwb"
    io_r, nwbfile = nwb_io.read_nwbfile(str(nwb_path))
    # min_spikes=0, NOT the default 50 -- see this function's docstring. For
    # phase_method="crossings" the filter is `len(st) < min_spikes`, so 0
    # disables it outright (a unit with no spikes in a window contributes an
    # empty frame, which concats away harmlessly).
    modulation_df = nwb_io.build_modulation_frame(nwbfile, good_only=cfg.good,
                                                  min_spikes=0)
    # Read from the same open file -- the epoch table this uses is the one
    # whose local_offset_seconds build_modulation_frame just applied.
    mag_substr = cfg.analysis.mag_rec_substring
    rec_map, total_T = concat_mag_recs(nwbfile, mag_substr)
    io_r.close()

    # Same plain substring test analysis_stages/multistim.py uses to build
    # its mag_mask -- "mag" contingency is the real magnetic-trial recs,
    # excluding auxiliary_stimuli (visual/WN/oddball) recs, which are always
    # "positive control".
    mag_df = modulation_df.loc[[mag_substr in rec for rec in modulation_df.rec]]
    if mag_df.empty:
        available = modulation_df.rec.unique().tolist()
        raise ValueError(
            f"No recs matching mag_rec_substring={mag_substr!r} in "
            f"{nwb_path.name}. Available recs: {available}"
        )
    missing = set(mag_df.rec.unique()) - set(rec_map)
    if missing:
        raise ValueError(
            f"{nwb_path.name}: recs present in modulation_df with no stimulus "
            f"epoch to place them on the concatenated timeline: {sorted(missing)}"
        )

    unit_spks = {}
    for uid, g in mag_df.groupby("id"):
        parts = []
        for rec, g_rec in g.groupby("rec"):
            local_start, _dur, offset = rec_map[rec]
            parts.append(np.asarray(g_rec.spk.values, dtype=float) - local_start + offset)
        # Sorted because the pooled frame's row order is dict/table iteration
        # order across recs, not time -- fit_fourier_sig sorts its own
        # per-unit arrays for the same reason (np.sort(id_subdf.spk.values)).
        spkt = np.sort(np.concatenate(parts))
        # Applied here as well as after truncation only as an early-out: a
        # unit under MIN_SPIKES on its full timeline is necessarily under it
        # on the [0, EQUAL_WINDOW_S) prefix too, so this drops nothing
        # truncate_pseudopop_to_window would have kept.
        if len(spkt) >= MIN_SPIKES:
            unit_spks[f"{experiment}:{uid}"] = spkt

    # Cheap check that the tiling really is non-overlapping: every spike must
    # land inside [0, total_T). A violation means a spike outside its own
    # epoch window, which is exactly what the offsets assume away.
    for key, spkt in unit_spks.items():
        if spkt[0] < -1e-6 or spkt[-1] >= total_T + 1e-6:
            raise ValueError(
                f"{key}: concatenated spike times span [{spkt[0]:.3f}, "
                f"{spkt[-1]:.3f}] s, outside the [0, {total_T:.3f}) s timeline "
                f"-- a spike falls outside its own rec's stimulus epoch."
            )

    print(f"  {experiment}: {len(unit_spks)} mag units with >={MIN_SPIKES} spikes, "
          f"{len(rec_map)} mag recs concatenated -> {total_T:.1f} s timeline")

    Q_frac = cfg.analysis.mag_Q_frac if cfg.analysis.mag_Q_frac > 0 else cfg.analysis.Q_frac
    if Q_frac <= 0:
        raise ValueError(
            f"{experiment}.yml has no analysis.mag_Q_frac/Q_frac set -- "
            f"Fig4's simulation derives its off-frequency bin count from "
            f"this experiment's own Q_frac, same as the real per-experiment "
            f"analysis."
        )
    return unit_spks, Q_frac, total_T


def mag_rec_offsets(data_dir: str, experiment: str):
    """This experiment's rec start times on its own concatenated timeline,
    ascending, plus the total duration.

    Only used by --rec-boundaries (a diagnostic overlay on panel A, see
    plot_fig4) -- delegates to concat_mag_recs so the marks are guaranteed to
    be the same tiling the spike times were shifted onto, rather than a
    second, independently-derived copy of it.
    """
    cfg = load_experiment(_EXPERIMENTS_DIR / f"{experiment}.yml")
    io_r, nwbfile = nwb_io.read_nwbfile(str(Path(data_dir) / f"{experiment}.nwb"))
    rec_map, total_T = concat_mag_recs(nwbfile, cfg.analysis.mag_rec_substring)
    io_r.close()
    return sorted(offset for _ls, _dur, offset in rec_map.values()), total_T


def truncate_pseudopop_to_window(unit_spks, window_s=EQUAL_WINDOW_S,
                                 min_spikes=MIN_SPIKES):
    """Put every unit on a common observation window: keep only the first
    `window_s` seconds of its experiment's concatenated timeline. Returns a
    new dict; the input is not modified.

    Anchored at t=0 of that timeline (the first mag rec's epoch start), NOT
    at each unit's own first spike. On a real timeline the electrode was
    recording for the whole window regardless of when a given unit happened
    to fire, so t=0 is the honest observation start and every kept unit
    shares exactly `window_s` seconds of it -- which is also what makes
    fourier_analysis's single population-wide T correct for all of them.

    This replaces the old equalize_unit_windows, which measured each unit's
    first-to-last-spike SPAN and dropped anything under the window. That test
    only made sense on the overlaid timeline, where there was no real
    duration to appeal to; it dropped 249 of 1555 units purely for firing
    sparsely near the edges of a ~60 s overlay (see the fig4B_fano_by_rec
    diagnostic). Nothing is dropped for duration now -- only the same
    MIN_SPIKES floor load_unit_spks_for_experiment applies at load time,
    re-applied here because truncation is what makes it binding: the sites'
    full timelines run 352.5-784.8 s, so a unit can clear 50 spikes overall
    and still fall short over the shared first 350 s.
    """
    kept, sparse = {}, 0
    for key, spkt in unit_spks.items():
        trunc = spkt[spkt < window_s]
        if len(trunc) < min_spikes:
            sparse += 1
            continue
        kept[key] = trunc
    print(f"  truncated to a common {window_s:g} s window: {len(kept)} units kept, "
          f"{sparse} dropped for having <{min_spikes} spikes left after truncation")
    if not kept:
        raise ValueError(
            f"No units survive the {window_s:g} s common window. "
            f"Lower EQUAL_WINDOW_S."
        )
    return kept


def load_pseudopopulation_spks(data_dir: str, experiments):
    """Pool load_unit_spks_for_experiment() across every given experiment
    into one pigeon-HP pseudopopulation, put every unit on the same
    EQUAL_WINDOW_S observation window (see truncate_pseudopop_to_window),
    then sort by spike count ascending. The sort is what makes `spks` a
    rank-ordered list for compute_responder_df's pooling; panel A's exemplar
    no longer depends on it (see example_unit_index).

    Each experiment's units arrive on that experiment's OWN concatenated
    timeline, all starting at t=0, so truncating the merged dict is
    equivalent to truncating each experiment separately -- there is no
    cross-experiment timeline and none is implied.
    """
    all_units = {}
    q_fracs = {}
    total_Ts = {}
    for experiment in experiments:
        unit_spks, Q_frac, total_T = load_unit_spks_for_experiment(data_dir, experiment)
        all_units.update(unit_spks)
        q_fracs[experiment] = Q_frac
        total_Ts[experiment] = total_T

    # Checked before truncating rather than after: an experiment whose whole
    # concatenated timeline is shorter than the window would silently
    # contribute units observed for less than every other experiment's,
    # which is the exact defect the common window exists to prevent.
    too_short = {e: T for e, T in total_Ts.items() if T < EQUAL_WINDOW_S}
    if too_short:
        raise ValueError(
            f"EQUAL_WINDOW_S={EQUAL_WINDOW_S:g} s exceeds the total concatenated "
            f"mag duration of {too_short} -- lower it to at most "
            f"{min(total_Ts.values()):.1f} s (the shortest pooled experiment)."
        )
    all_units = truncate_pseudopop_to_window(all_units)

    unique_q_fracs = set(q_fracs.values())
    if len(unique_q_fracs) > 1:
        raise ValueError(
            f"mag_Q_frac/Q_frac differs across pooled experiments -- "
            f"pooling only has a well-defined meaning when every pooled "
            f"experiment shares one Q_frac: {q_fracs}"
        )
    Q_frac = unique_q_fracs.pop()

    keys_sorted = sorted(all_units, key=lambda k: len(all_units[k]))
    spks = [all_units[k] for k in keys_sorted]
    # keys_sorted is returned alongside `spks` (index-for-index) only so a
    # caller can tell which EXPERIMENT a given pooled unit came from -- see
    # --rec-boundaries in main(), which needs the exemplar unit's own site to
    # look up that site's rec offsets. Nothing about the simulation uses it.
    print(f"  {len(spks)} pigeon-HP pseudopopulation units pooled from "
          f"{len(experiments)} experiments "
          f"(concatenated timelines: "
          f"{', '.join(f'{e}={T:.0f}s' for e, T in total_Ts.items())})")
    return spks, Q_frac, keys_sorted


def fourier_Q_from_frac(spks, freq, Q_frac, context=""):
    """Convert `Q_frac` (fraction of `freq`) into the raw off-frequency bin
    count `fourier_analysis` takes as `Q` -- same `bins_for_fraction` formula
    `fit_fourier_sig` uses for a real experiment's analysis, so Fig4's
    synthetic-modulation simulation is expressed in the same Q_frac units as
    every other figure instead of a literal bin count. `T` is computed the
    same way `fourier_analysis` computes it internally when `T` isn't passed
    explicitly (`ceil(latesttime - earliesttime)`), so the resulting M
    matches what `fourier_analysis` would derive on its own at this Q.
    """
    T = np.ceil(statistics.latesttime(spks) - statistics.earliesttime(spks))
    resolution = 1 / T
    return statistics.bins_for_fraction(freq, Q_frac, resolution, context=context)


# ---------------------------------------------------------------------------
# Parallel sweep machinery.
#
# Every grid cell below (one A for panel B, one (participation, amplitude)
# pair for panels C/D) is an independent call to statistics.fourier_analysis
# over the SAME pooled `spks` -- embarrassingly parallel. _init_worker
# stashes the shared, possibly-large `spks` list once per worker process
# (via Pool's initializer) instead of re-pickling it into every task, and
# the worker functions below read it back out of that per-process global.
# With --workers 1 (the default) _run_parallel skips Pool entirely and calls
# _init_worker/the worker function directly in this process, so the single-
# and multi-process code paths share one implementation of each sweep's
# actual math.
# ---------------------------------------------------------------------------
_worker_state = {}


def _init_worker(spks, freq, Q, extra=None):
    # Cleared, not merged into: with --workers 1 every sweep re-inits this
    # same module-level dict in this same process, so leftover keys from a
    # previous sweep's `extra` would otherwise still be visible to the next
    # one (which reads them by name and can't tell they're stale).
    _worker_state.clear()
    _worker_state["spks"] = spks
    _worker_state["freq"] = freq
    _worker_state["Q"] = Q
    _worker_state["eps"] = statistics.get_epsilon(Q)
    # Optional extra per-sweep payload (e.g. compute_responder_df's NFC
    # lookup table) that doesn't fit the spks/freq/Q shape every sweep
    # shares -- merged in verbatim so worker functions can pull additional
    # keys out of _worker_state without changing this function's signature
    # per sweep. None (the default) leaves _worker_state exactly as before,
    # so sweeps that don't need it (e.g. compute_fr_df's _fr_cell) are
    # unaffected.
    if extra:
        _worker_state.update(extra)
    # If this sweep pins a shared null-distribution support (see
    # compute_responder_df's `pvalue_upper`), build it now rather than
    # letting the first task pay for it: statistics.corrected_null_grid is
    # memoized per process, so this is one ~1s convolution per worker at
    # pool startup instead of a stall part-way into that worker's own
    # progress bar, which would otherwise make its first-iteration rate
    # look far worse than the sweep's real per-cell cost.
    if _worker_state.get("pvalue_upper") is not None:
        statistics.corrected_null_grid(_worker_state["eps"],
                                       _worker_state["pvalue_upper"])


def _init_worker_bars(spks, freq, Q, worker_fn, lock, extra=None):
    """Same as _init_worker, plus stashing worker_fn itself (so _run_chunk
    below can look it up per-process) and re-installing the shared tqdm
    lock -- tqdm's own recipe for rendering multiple bars from separate
    processes without their line-redraws stomping on each other.
    """
    _init_worker(spks, freq, Q, extra=extra)
    _worker_state["worker_fn"] = worker_fn
    tqdm.tqdm.set_lock(lock)


def _run_chunk(indexed_chunk):
    idx, chunk = indexed_chunk
    worker_fn = _worker_state["worker_fn"]
    bar = tqdm.tqdm(chunk, desc=f"worker {idx}", position=idx, leave=True)
    return idx, [worker_fn(t) for t in bar]


def _run_parallel(tasks, worker_fn, spks, freq, Q, workers, desc="", extra=None):
    """With workers<=1, runs every task in-process behind a single tqdm bar.
    With workers>1, splits tasks round-robin into `workers` chunks -- one
    per pool worker -- and has each worker render its OWN tqdm bar (stacked
    via `position=`) tracking just its own chunk, instead of one bar
    counting completions pooled across all of them. This makes load
    imbalance visible (useful once a grid this large, e.g. a 10x-finer
    AMPLITUDES_RESP/PARTICIPATION_RESP, takes long enough to want a progress
    read per-worker rather than an aggregate one). tqdm.auto resolves to
    plain-text bars inside each worker process automatically -- a spawned
    worker has no IPython kernel of its own even when the parent process is
    a notebook -- so this renders correctly both from a terminal and from a
    notebook cell; see tqdm's own parallel-bars recipe (tqdm/examples in the
    tqdm repo) for the set_lock/get_lock pattern this mirrors.

    `extra`, if given, is an additional dict merged into each worker
    process's _worker_state (see _init_worker) -- e.g. compute_responder_df
    passes its precomputed NFC lookup table this way instead of via the
    task tuples themselves, since it's shared read-only state common to
    every task rather than something that varies per task.
    """
    if workers <= 1:
        _init_worker(spks, freq, Q, extra=extra)
        return [worker_fn(t) for t in tqdm.tqdm(tasks, desc=desc)]
    workers = min(workers, len(tasks)) or 1
    chunks = [tasks[i::workers] for i in range(workers)]
    lock = RLock()
    with Pool(workers, initializer=_init_worker_bars,
              initargs=(spks, freq, Q, worker_fn, lock, extra)) as pool:
        chunk_results = pool.map(_run_chunk, list(enumerate(chunks)))
    chunk_results.sort(key=lambda ic: ic[0])
    return [r for _, chunk in chunk_results for r in chunk]


def _nfc_table_cell(task):
    """One amplitude's row of compute_responder_df's NFC lookup table:
    warp every unit at this amplitude, then one batched fourier_analysis
    over the whole population.

    `T` is read from _worker_state rather than recomputed, because it must
    be the value pinned by the caller's first (unmodulated) pass -- see
    compute_responder_df's docstring for why the table can't tolerate a
    per-call T.
    """
    (amplitude,) = task
    spks = _worker_state["spks"]
    freq = _worker_state["freq"]
    Q = _worker_state["Q"]
    T = _worker_state["T"]
    modulated = [statistics.warp_mod(spkt, amplitude, 1 / freq, 0) for spkt in spks]
    (_, _, _, _, _, _, _, _, _, NFC) = statistics.fourier_analysis(modulated, freq, Q=Q, T=T)
    return amplitude, NFC


def _fr_cell(task):
    (A,) = task
    spks = _worker_state["spks"]
    freq = _worker_state["freq"]
    Q = _worker_state["Q"]
    modulated = [statistics.modulate(spkt, freq, A) for spkt in spks]
    (C, _, spk_count, fff, i0, ff_alt, fou0, fou_alt, fou_alt_c, NFCs) = \
        statistics.fourier_analysis(modulated, freq, Q=Q)
    return A, NFCs


def unit_firing_rates(spks, window_s=EQUAL_WINDOW_S):
    """Each unit's spike count over the common observation window every
    pooled unit shares (see truncate_pseudopop_to_window).

    `window_s` is a real duration now. Before the recs were concatenated
    (see EQUAL_WINDOW_S) this same division was badly wrong: a unit's pooled
    array held all 6-10 of its recs OVERLAID on one ~60 s axis, so dividing
    by 60 s counted every rec's spikes against a single rec's worth of time
    and inflated every rate by roughly the number of recs the unit appeared
    in -- 6-13x, and by a different factor per site, so not even a constant
    that could be divided out afterwards. One unit came out at 556 Hz.

    Dividing by the window rather than by each unit's own first-to-last-spike
    span is deliberate and, on a concatenated timeline, unambiguous: the
    electrode was recording for the whole window whether or not a given unit
    fired across all of it, and fourier_analysis derives one
    population-wide T, so a span-based denominator would plot a unit against
    a duration the y axis doesn't use.
    """
    return np.array([len(spkt) / window_s for spkt in spks])


def example_unit_index(spks, keys=None):
    """Index of panel A's exemplar unit -- EXAMPLE_UNIT_KEY if it is in the
    pooled population, otherwise the unit whose spike count is closest to the
    population MEAN count.

    `keys` is load_pseudopopulation_spks' key list, index-for-index with
    `spks`; without it (or with a `keys` that doesn't contain
    EXAMPLE_UNIT_KEY, e.g. a --experiments subset that excludes its site) the
    spike-count fallback is used and a warning is printed, so a pinned
    exemplar can never silently become a different unit.

    History of the fallback rule, kept because it is still what runs whenever
    the pin doesn't apply: it was `len(spks) // 2` -- the MEDIAN by spike
    count, since `spks` is sorted ascending. Spike-count distributions here
    are strongly right-skewed, so the median sits well below the mean, and
    when min_spikes=0 admitted ~930 very-low-rate units (see
    load_unit_spks_for_experiment) the median unit became sparse enough that
    panel A's A=0 raster read as noise rather than as an unmodulated
    baseline. MIN_SPIKES=50 has since removed most of those again, but the
    mean rule is kept -- it is the one that survives either population. The mean is pulled up by the high-rate tail, which lands the
    exemplar on a unit whose modulation is legible at all three amplitudes.
    Ties break toward the lower index (np.argmin's own convention), which
    only matters when two units bracket the mean at equal distance.
    """
    if EXAMPLE_UNIT_KEY is not None:
        if keys is not None and EXAMPLE_UNIT_KEY in keys:
            return list(keys).index(EXAMPLE_UNIT_KEY)
        print(f"  WARNING: EXAMPLE_UNIT_KEY={EXAMPLE_UNIT_KEY!r} is not in this "
              f"pooled population -- falling back to the nearest-mean-spike-count "
              f"unit for panel A")
    counts = np.array([len(spkt) for spkt in spks])
    return int(np.argmin(np.abs(counts - counts.mean())))


def compute_fr_df(spks, FOURIER_Q, workers=1):
    """Panel B's data: each unit's NFC at each modulation amplitude, against
    its firing rate over the common window (see unit_firing_rates).
    """
    tasks = [(A,) for A in AMPLITUDES_FIG4B]
    results = _run_parallel(tasks, _fr_cell, spks, FREQ, FOURIER_Q, workers,
                             desc=f"FR vs NFC ({len(tasks)} cells)")
    rows = []
    for A, NFCs in results:
        rows.append(pd.DataFrame({
            "mod": A,
            "FR": unit_firing_rates(spks),
            "NFC": NFCs,
            "id": np.arange(len(spks)),
        }))
    return pd.concat(rows)


def compute_sensitivity(spks, FOURIER_Q, freq=FREQ):
    """Per-unit detectability proxy (spk_count / T / 2 / sigma) from a
    baseline (unmodulated) Fourier pass at this simulation's own freq/Q --
    the same formula compute_responder_df already computes internally to
    rank/pool units for its participation sweep, factored out here so
    "top decile of sensitive neurons" (panel C's reduced population, panel
    D's black-outlined scatter points) is defined the same way, from one
    shared per-unit ranking. This is a synthetic-baseline metric, NOT the
    REAL per-unit sens column in data/manuscript/all_fourier_df.parquet
    that fig4_pilot.py used to select its own population (computed at the
    real magnetic stimulus frequency) -- reusing that would pull in an
    aggregate.py/parquet dependency this file otherwise doesn't have.
    """
    (C, T, spk_count, fff, i0, ff_alt, fou0, fou_alt, fou_alt_c, NFC0) = \
        statistics.fourier_analysis(spks, freq, Q=FOURIER_Q)
    sigma = statistics.get_sgm(fou_alt_c)
    return spk_count / T / 2 / sigma


def compute_fig4b_df(recompute=False):
    """Panel B's data (2026-11-22): every pigeon hippocampus neuron of Fig 3,
    on the ONE spike train Fig 3 tests it on (fig3.one_recording_per_neuron,
    full analysed length; fig4s_fig3_populations.load_groups), time-warp
    modulated at AMPLITUDES_FIG4B at that recording's own stimulus frequency
    and tested there with the real analysis's T and off-frequency bin count
    -- the same trains, frequency and Q as panel C's bottom-left sub-plot. At
    A=0 the NFC is therefore exactly Fig 3's (load_groups checks this).

    Replaces the pigeon-HP pseudopopulation (350 s of concatenated recordings
    per unit, modulated at FREQ), which overstated how much data one real
    measurement had: Fig 3's pigeon HP recordings are 25-139 s (median 61 s).

    One row per (neuron, amplitude): `row` (index into
    fig4s_fig3_populations.fig3_populations()), spk_count, T, f, Q, NFC,
    null99 (99th percentile of that recording's eps-corrected null) and
    `top` (panel C bottom-right's top decile: the parquet's `sens` above the
    90th percentile of Fig 3's pigeon HP neurons). Cached in FIG4B_CACHE and
    recomputed if Fig 3's population has changed since."""
    import fig4s_fig3_populations as f4s  # here, not at the top: it imports this module
    pop = f4s.fig3_populations()
    hp = pop.loc[(pop.species == "Pigeon") & (pop.area == "HP")]
    ident = hp[f4s.NEURON_KEY + ["rec"]].astype(str).reset_index(drop=True)
    if FIG4B_CACHE.exists() and not recompute:
        df, cached_ident = pd.read_pickle(FIG4B_CACHE)
        if cached_ident.equals(ident):
            print(f"Loading cached panel B frame from {FIG4B_CACHE}")
            return df
        print(f"{FIG4B_CACHE} is stale (Fig 3 population changed); recomputing")
    groups = f4s.cap_groups(f4s.load_groups(hp), cap_s=None, stim_freq=True)
    frames = []
    for g in tqdm.tqdm(groups, desc="panel B recordings"):
        null99 = float(np.squeeze(statistics.inverse_Rayleigh_CDF(
            0.99, eps=statistics.get_epsilon(g["Q"]))))
        for A in AMPLITUDES_FIG4B:
            warped = [statistics.warp_mod(s, A, 1 / g["f"], 0) for s in g["spks"]]
            NFC = statistics.fourier_analysis(warped, g["f"], Q=g["Q"], T=g["T"])[-1]
            frames.append(pd.DataFrame({
                "mod": A, "row": g["rows"], "spk_count": [len(s) for s in g["spks"]],
                "T": g["T"], "f": g["f"], "Q": g["Q"], "NFC": np.atleast_1d(NFC),
                "null99": null99}))
    df = pd.concat(frames, ignore_index=True)
    top = f4s.fig3_quadrant_members(pop, np.sort(hp.index.to_numpy()))[3][1]
    df["top"] = df["row"].isin(top)
    FIG4B_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((df, ident), FIG4B_CACHE)
    print(f"Cached -> {FIG4B_CACHE}")
    return df


def _responder_cell(task):
    """Composes one grid cell's NFC vector from compute_responder_df's
    precomputed lookup table (_worker_state["nfc_table"]/["baseline_NFC"])
    instead of calling warp_mod/fourier_analysis directly -- see that
    function's docstring for why this is exact, not an approximation: a
    unit's NFC at a given amplitude doesn't depend on which OTHER units are
    simultaneously modulated, so the table already holds, for every unit,
    exactly the value it would have gotten from a direct per-cell
    computation. Only the FDR step below -- which genuinely does depend on
    the whole cell's composed vector -- still runs per cell.

    `upper=` pins corrected_pvalues onto the sweep's single shared null
    distribution (see compute_responder_df), so the per-cell cost here is
    an interpolation plus a sort rather than a fresh O(len(support)^2)
    convolution -- which, left per-cell, was ~1.5 s and accounted for
    essentially the entire runtime of this sweep.
    """
    participation, pool_tuple, amplitude, repeat = task
    Q = _worker_state["Q"]
    nfc_table = _worker_state["nfc_table"]
    baseline_NFC = _worker_state["baseline_NFC"]
    NFC = baseline_NFC.copy()
    if pool_tuple:
        pool_idx = np.array(pool_tuple, dtype=int)
        NFC[pool_idx] = nfc_table[amplitude][pool_idx]
    pvals = statistics.corrected_pvalues(NFC, Q, upper=_worker_state["pvalue_upper"])
    qvals, pi0 = statistics.storey_qvalues(pvals, lambda_=0.5)
    return {
        "amplitude": amplitude,
        "participation": participation,
        "repeat": repeat,
        "responders": int(np.sum(qvals < QVALUE_FDR)),
        "pi0": pi0,
    }


def detection_participation(resp_df, amplitude, level=DETECTION_RESPONDERS):
    """Fraction of the population that must be modulated at `amplitude` for
    the repeat-averaged responder count to reach `level` -- where panel C/D's
    dotted contour crosses that amplitude's column. Linear interpolation
    between the two participation grid points around the first crossing, as
    matplotlib's contour does. NaN if the column never reaches `level`.

    The averaged surface is not monotone in participation near the threshold
    (10 repeats), so this is the first crossing, and only good to a few
    percent: the participation grid steps by 2% and single repeats cross
    several percent earlier than the average does.
    """
    amps = np.unique(resp_df["amplitude"])
    a = amps[np.argmin(np.abs(amps - amplitude))]
    col = (resp_df.loc[resp_df["amplitude"] == a]
           .groupby("participation")["responders"].mean())
    p, n = col.index.to_numpy(), col.to_numpy()
    above = np.flatnonzero(n >= level)
    if len(above) == 0:
        return np.nan
    i = above[0]
    if i == 0:
        return float(p[0])
    return float(p[i - 1] + (level - n[i - 1]) / (n[i] - n[i - 1]) * (p[i] - p[i - 1]))


def detection_numbers(pops, level=DETECTION_RESPONDERS):
    """The panel C-F numbers quoted in the Results, for numbers.tex. `pops`
    is [(name, resp_df, n_units)], names all/pigeon/hp/top (panels C-F).
    Per population: its size (`n_units_fig4_<name>`) and, at each
    QUOTED_AMPLITUDES amplitude, the percentage (whole percent) and number of
    units that must be modulated to reach DETECTION_RESPONDERS responders
    (`pct_detect_<name>_A05`, `n_detect_<name>_A20`; "never" if the column
    never gets there). Also the top decile's floor: DETECTION_RESPONDERS as a
    percentage of it (`pct_detect_top_floor`).
    level: the responder count to reach. Any level other than
    DETECTION_RESPONDERS gets an `_r<level>` suffix on every name except
    n_units_fig4_* (`pct_detect_all_A10_r3`, 2026-11-23), so the
    10-responder numbers keep their names."""
    sfx = "" if level == DETECTION_RESPONDERS else f"_r{level:g}"
    numbers = {}
    for name, df, n in pops:
        numbers[f"n_units_fig4_{name}"] = n
        for a in QUOTED_AMPLITUDES:
            frac = detection_participation(df, a, level=level)
            tag = f"A{round(100 * a):02d}"
            numbers[f"pct_detect_{name}_{tag}{sfx}"] = "never" if np.isnan(frac) else f"{100 * frac:.0f}"
            numbers[f"n_detect_{name}_{tag}{sfx}"] = "never" if np.isnan(frac) else int(round(frac * n))
        if name == "top":
            numbers[f"pct_detect_top_floor{sfx}"] = f"{100 * level / n:.0f}"
    return numbers


def _sig2(x):
    """Two significant figures, plain decimal (8.7, 0.75, 12)."""
    return f"{float(f'{x:.2g}'):g}"


def spike_count_sensitivity_numbers(fig4b_df):
    """The panel B numbers quoted in the Results, for numbers.tex: how many of
    Fig 3's pigeon HP neurons have >= HIGH_SPIKE_COUNT spikes in their tested
    recording (`n_units_fig4b_high_count`), how many of those are in the top
    sensitivity decile (`n_units_fig4b_high_count_top`), and the median spike
    count of the top decile and of all of them (`median_count_fig4b_top`,
    `median_count_fig4b_all`, two significant figures), plus the N plotted."""
    d0 = fig4b_df.loc[fig4b_df["mod"] == 0]
    high = d0.spk_count.to_numpy() >= HIGH_SPIKE_COUNT
    top = d0.top.to_numpy()
    return {
        "high_count_fig4b": f"{HIGH_SPIKE_COUNT:g}",
        "n_units_fig4b": len(d0),
        "n_units_fig4b_high_count": int(high.sum()),
        "n_units_fig4b_high_count_top": int((high & top).sum()),
        "median_count_fig4b_top": _sig2(np.median(d0.spk_count[top])),
        "median_count_fig4b_all": _sig2(np.median(d0.spk_count)),
    }


def compute_responder_df(spks, FOURIER_Q, workers=1, freq=FREQ, n_repeats=N_REPEATS):
    """Ports fig4_pilot.py's compute_responder_df onto this file's own
    (full, un-subsampled) pseudopopulation -- see module docstring.

    Returns ALL `n_repeats` raw random-pool-draw rows per (participation,
    amplitude) cell, tagged by a `repeat` column -- NOT pre-averaged.
    Averaging over `repeat` is deliberately left to the caller (see
    plot_fig4's explicit groupby-mean step) so the load -> average -> plot
    data flow stays visible from the plotting code alone, rather than being
    baked silently into this function's return value.

    NFC lookup-table optimization: fourier_analysis's per-unit NFC value
    (see allfourier/get_sgm/get_NFC in magpyneto2/statistics.py) depends
    only on that unit's own (possibly warped) spike train, `freq`, `Q`, and
    `T` -- NOT on which other units are simultaneously in the modulated
    pool. So instead of re-running warp_mod+fourier_analysis once per grid
    cell (up to len(PARTICIPATION_RESP) * n_repeats * len(AMPLITUDES_RESP)
    times), we run it once per AMPLITUDES_RESP value -- warping EVERY unit
    at that amplitude in one batched call -- to build `nfc_table[amplitude]`,
    a length-n vector holding each unit's "if modulated at this amplitude"
    NFC. Composing a specific grid cell's NFC vector is then just a cheap
    array gather from this table (see _responder_cell), and only the
    genuinely cell-dependent FDR step (corrected_pvalues/storey_qvalues --
    Storey's FDR is a whole-vector order statistic, not cacheable) still
    runs per cell. That FDR step is only cheap because `pvalue_upper`
    below pins one shared null distribution across the sweep; see there.

    `T` (fourier_analysis's own latest-minus-earliest-spike-time span) is a
    population-wide quantity, so it's pinned once from the very first
    (fully unmodulated) call and passed explicitly (T=T) to every other
    table-building call -- otherwise fourier_analysis would implicitly
    recompute T per call from whichever specific subset happens to be
    warped, which the table's cross-amplitude composition can't tolerate
    (a unit's table entry at one amplitude must sit on the same frequency
    grid as its entry at every other amplitude, and as the baseline). In
    practice this pinning changes nothing: warp_mod only shifts a spike
    within its own stimulus period, so it essentially never moves the
    population's overall earliest/latest spike enough to change T's
    ceil()'d integer value.

    Pool membership is drawn randomly per repeat via one
    `np.random.default_rng(repeat)` Generator per repeat index (seeds
    0..n_repeats-1), each reused/advanced across ascending `participation`
    values within its own repeat (not re-seeded per participation, which
    would otherwise correlate pools across participation levels within the
    same repeat). This replaces the old deterministic evenly-rank-spaced
    pool selection, which produced a banding/staircase artifact in panels
    C/D; averaging over independently-drawn repeats (see plot_fig4) is what
    washes that artifact out.
    """
    n = len(spks)

    # NFC lookup table -- see docstring above. This first, unmodulated call
    # also pins T for every table entry built below.
    #
    # The table is where --workers earns its keep: one amplitude means
    # warping every unit and then a full-population fourier_analysis (~29 s
    # on the 1384-unit pigeon-HP pseudopopulation at FOURIER_Q=262), so the
    # ~100 amplitudes run ~50 min single-process and ~2.5 min at
    # --workers 24 -- while the responder sweep that consumes the table
    # takes seconds. The amplitudes are
    # mutually independent (each warps the same unmodulated `spks`, and its
    # NFC vector depends on nothing but its own amplitude), so they fan out
    # cleanly, each worker rendering its own progress bar.
    (C, T, spk_count, fff, i0, ff_alt, fou0, fou_alt, fou_alt_c, NFC0) = \
        statistics.fourier_analysis(spks, freq, Q=FOURIER_Q)
    # warp_mod at 0 is a no-op, so NFC0 above already covers that entry.
    table_tasks = [(float(amplitude),) for amplitude in AMPLITUDES_RESP if amplitude != 0.0]
    table_rows = _run_parallel(table_tasks, _nfc_table_cell, spks, freq, FOURIER_Q, workers,
                               desc=f"NFC lookup table ({len(table_tasks)} amplitudes)",
                               extra={"T": T})
    nfc_table = {0.0: NFC0}
    nfc_table.update(table_rows)
    baseline_NFC = NFC0

    # Shared null distribution for the whole sweep. corrected_pvalues would
    # otherwise re-derive its support from each cell's own max NFC and
    # rebuild the eps-corrected null from scratch every time -- a ~1.5 s
    # convolution per cell, i.e. essentially 100% of this function's
    # runtime, for a distribution that (eps being fixed by FOURIER_Q) is
    # the same one every cell needs. Pinning `upper` to cover the largest
    # NFC anywhere in the lookup table -- so no cell's units can be pushed
    # off the end of the grid -- lets statistics.corrected_null_grid's memo
    # hit on every call, and additionally makes every cell in the sweep
    # comparable against one identical null rather than each against its
    # own slightly-different grid.
    table_NFC = np.concatenate([np.asarray(v, dtype=float).ravel()
                                for v in nfc_table.values()])
    table_NFC = table_NFC[np.isfinite(table_NFC)]
    pvalue_upper = max(6.0, float(table_NFC.max()) * 1.05) if table_NFC.size else 6.0

    pvals0 = statistics.corrected_pvalues(baseline_NFC, FOURIER_Q, upper=pvalue_upper)
    qvals0, pi00 = statistics.storey_qvalues(pvals0, lambda_=0.5)
    baseline_responders = int(np.sum(qvals0 < QVALUE_FDR))

    tasks = []
    baseline_rows = []
    # One persistent Generator per repeat, seeded by its own repeat index and
    # advanced across ascending participation levels (not re-seeded per
    # participation) -- see docstring above.
    rngs = [np.random.default_rng(repeat) for repeat in range(n_repeats)]
    for participation in PARTICIPATION_RESP:
        pool_size = int(participation * n)  # truncate, matching the notebook
        for repeat in range(n_repeats):
            if pool_size == 0:
                pool = np.array([], dtype=int)
            else:
                pool = rngs[repeat].choice(n, size=pool_size, replace=False)
            # Baseline (amplitude=0.0) is bit-identical regardless of pool
            # composition (warp_mod at amplitude 0 is a no-op) -- replicated
            # flatly across repeats anyway so every (participation,
            # amplitude) pair, baseline included, has exactly n_repeats rows,
            # keeping the schema uniform for the downstream groupby-mean.
            baseline_rows.append({
                "amplitude": 0.0, "participation": participation,
                "repeat": repeat,
                "responders": baseline_responders, "pi0": pi00,
            })
            pool_tuple = tuple(pool.tolist())
            for amplitude in AMPLITUDES_RESP:
                if amplitude == 0.0:
                    # Already covered by baseline_rows above -- AMPLITUDES_RESP
                    # may or may not include a literal 0.0 entry itself, so
                    # guard against building a second, redundant row for the
                    # same (participation, 0.0, repeat), which would make the
                    # groupby/pivot() below raise on a duplicate index.
                    continue
                tasks.append((participation, pool_tuple, amplitude, repeat))

    # The sweep itself is ~0.1 ms/cell now that every cell shares one null
    # distribution (see _responder_cell), so at this grid resolution it
    # finishes in seconds in-process -- less than a Pool costs to spawn on
    # Windows, and every worker would need its own copy of the table on top
    # of that. Fan it out only once the grid is big enough to pay for it.
    sweep_workers = workers if len(tasks) >= _SWEEP_PARALLEL_MIN_CELLS else 1
    rows = _run_parallel(tasks, _responder_cell, spks, freq, FOURIER_Q, sweep_workers,
                          desc=f"responder sweep ({len(tasks)} cells, {n_repeats} repeats)",
                          extra={"nfc_table": nfc_table, "baseline_NFC": baseline_NFC,
                                 "pvalue_upper": pvalue_upper})
    return pd.DataFrame(baseline_rows + rows)


def draw_panel_A(spectra_axes, raster_axes, example_spk, FOURIER_Q,
                 rec_boundaries_s=None):
    """Draw panel A -- one exemplar unit's phase raster + PSTH + spectrum at
    each of three modulation amplitudes -- onto three already-created
    raster axes and three spectrum axes. Returns the PSTH twin axes it
    created (the caller needs them to exclude them from despining).

    Split out of plot_fig4 so the panel-A-only diagnostic pages
    (--rec-boundaries, see panel_A_page) are drawn by the SAME code as the
    real figure rather than a second copy of it -- the pages exist to be
    compared against panel A, which a divergent copy would quietly
    undermine.
    """
    # Phase-raster window, shared by all three mod conditions so their cycle
    # counts (and hence y-limits) match. Snapped OUT to whole stimulus
    # periods around the example unit's own span: the floor keeps phase
    # anchored to t=0, which is where warp_mod's phase-0 modulation is
    # anchored too (so the modulation trough lands at the phase it should),
    # while still dropping the ~150 empty leading cycles a literal (0, max)
    # window would raster. warp_mod only moves spikes WITHIN their own
    # period, so this window is identical for every A.
    period = 1 / FREQ
    raster_window = (np.floor(example_spk.min() / period) * period,
                     np.ceil(example_spk.max() / period) * period)

    spectra_max = 0
    psth_axes = []
    for mod_i, A in enumerate([0, 0.5, 1]):
        warped = statistics.warp_mod(example_spk, A, 1 / FREQ, 0)
        (C, T, spk_count, fff, i0, ff_alt, fou0, fou_alt, fou_alt_c, NFC) = \
            statistics.fourier_analysis([warped], freq=FREQ, Q=FOURIER_Q)

        # Same modulus-consistent spectrum panel Fig1 uses (see
        # statistics.plot_spectrum): off-frequency |c_n| scatter, a sgm_c
        # reference line, and a stem+marker at the stimulus frequency for
        # |c_s|. Replaces an older real-component-only scatter, which plotted
        # a quantity that isn't what NFC actually compares against.
        # Deliberately achromatic: this figure is a simulation, and the
        # manuscript's blue/orange are reserved for magnetic vs. visual
        # stimulation elsewhere -- coloring a simulated spectrum with either
        # would read as a stimulus contingency it doesn't have.
        statistics.plot_spectrum(spectra_axes[mod_i], fou_alt.flatten(), ff_alt, FREQ, fou0,
                                 legend=False, dot_color=SPECTRUM_DOT_COLOR, dot_alpha=SPECTRUM_DOT_ALPHA,
                                 stem_color="black", sigma_color=SIGMA_COLOR)
        spectra_axes[mod_i].set_xlabel("Hz")
        spectra_max = max(spectra_max, spectra_axes[mod_i].get_ylim()[1])
        if mod_i == 0:
            spectra_axes[mod_i].set_ylabel("Magnitude")
        else:
            spectra_axes[mod_i].set_yticks([])

        # Phase raster + smoothed-PSTH overlay, the same pair of helpers
        # Fig1's panels C/D use -- replaces a plain `warped % period`
        # histogram, which threw away the cycle-by-cycle structure the
        # modulation actually imposes. Both get the SAME (spks, window,
        # freq), so the curve summarizes exactly the ticks drawn under it.
        statistics.plot_phase_raster(raster_axes[mod_i], np.squeeze(warped), raster_window, FREQ,
                                     color=RASTER_COLOR, markersize=2, linewidth=0.5,
                                     pad_x=RASTER_PAD_X, pad_y=RASTER_PAD_Y)
        raster_axes[mod_i].set_title(f"A={A}", fontsize=FP.FS_TITLE)
        psth_axes.append(statistics.plot_smoothed_phase_psth(
            raster_axes[mod_i], np.squeeze(warped), raster_window, FREQ, color=PSTH_COLOR,
            n_bins=PSTH_N_BINS, smooth_bins=PSTH_SMOOTH_BINS, alpha=1.0))
        # After the PSTH overlay, not before: plot_smoothed_phase_psth
        # re-applies statistics._PHASE_TICKS to the same axes.
        raster_axes[mod_i].set_xticks(RASTER_PHASE_TICKS)
        raster_axes[mod_i].set_xticklabels(RASTER_PHASE_TICKLABELS)
        # Diagnostic overlay (opt-in, --rec-boundaries): where each of the
        # plotted unit's site's magnetic recordings begins on the
        # concatenated timeline, converted to this raster's own cycle
        # coordinate. phase_fold anchors cycle 0 at raster_window[0], so a
        # boundary at time b sits at cycle (b - raster_window[0]) * FREQ. Red
        # on purpose -- the panel is otherwise strictly achromatic (see the
        # palette comment above), so a colored line reads unmistakably as an
        # annotation rather than as data.
        #
        # Behind everything else (zorder below the raster ticks' and the
        # PSTH's default 2): the question these marks are here to answer is
        # whether a band in the RASTER lines up with one of them, and a line
        # drawn over the ticks hides the very ticks being judged.
        for boundary_s in (rec_boundaries_s or []):
            cycle = (boundary_s - raster_window[0]) * FREQ
            raster_axes[mod_i].axhline(cycle, color=REC_BOUNDARY_COLOR,
                                       linewidth=0.7, alpha=0.9, zorder=0.5)
        if mod_i != 0:
            raster_axes[mod_i].set_ylabel("")
            raster_axes[mod_i].set_yticks([])

    # Shared magnitude scale across the three mod conditions -- required for
    # the yticks-stripped panels 2/3 to be readable off panel 1's axis, and
    # it's the growth of |c_s| relative to a roughly fixed |c_n| cloud that
    # the row is there to show.
    for ax in spectra_axes:
        ax.set_ylim(-spectra_max * SPECTRUM_PAD_Y, spectra_max * 1.05)
        # The negative bottom limit is padding, not data -- drop any tick the
        # locator puts below 0, which would read as a negative magnitude.
        # (|c_n| is a modulus; it cannot be negative.)
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= spectra_max * 1.05])

    # Same treatment for the PSTH twin axes, mirrored: one shared rate scale,
    # but labelled on the RIGHTMOST panel (where a twinx' axis naturally
    # lives) rather than the leftmost, so the raster's "Cycle" axis and the
    # PSTH's rate axis bracket the row instead of stacking three twin axes
    # into the row's already-tight wspace.
    psth_max = max(ax.get_ylim()[1] for ax in psth_axes)
    for mod_i, psth_ax in enumerate(psth_axes):
        # Headroom above (as for the spectra) plus a matching gap below, so a
        # trough that reaches 0 Hz doesn't get drawn on top of the raster's
        # bottom spine.
        psth_ax.set_ylim(-psth_max * PSTH_PAD_Y, psth_max * 1.05)
        if mod_i != len(psth_axes) - 1:
            psth_ax.set_ylabel("")
            psth_ax.set_yticks([])
            psth_ax.spines["right"].set_visible(False)
        else:
            psth_ax.set_ylabel("PSTH (Hz)", color=PSTH_COLOR, fontsize=FP.FS_LEGEND, labelpad=1)
            psth_ax.tick_params(axis="y", labelsize=FP.FS_LEGEND, pad=1)
            # The negative bottom limit is padding, not data -- drop any tick
            # the locator puts below 0, which would read as a negative rate.
            psth_ax.set_yticks([t for t in psth_ax.get_yticks() if 0 <= t <= psth_max * 1.05])

    # Endpoint ticks plus one at FREQ itself, so each spectrum states the
    # frequency being driven rather than leaving it to be read off the
    # stem's position. The "Hz" label is deliberately NOT nestled back up
    # between the ticks the way it was before the FREQ tick existed -- a
    # nestled label sits at the axis center, which is exactly where the
    # FREQ tick label now lands (the window is symmetric about FREQ).
    for _ax in spectra_axes:
        statistics.boundary_ticks(_ax, y=False)
        statistics.stimulus_frequency_tick(_ax, FREQ)

    return psth_axes


def panel_A_page(spk, FOURIER_Q, rec_boundaries_s=None, title=None):
    """A standalone figure holding nothing but panel A, for one unit.

    Used only by --rec-boundaries, which appends a page per randomly drawn
    unit (see RANDOM_PANEL_A_UNITS) so the rec-boundary marks can be read
    against more than the single exemplar unit panel A itself shows -- a
    band that lines up with a boundary in one unit could be that unit's own
    firing, but the same band across independently drawn units would point
    at the concatenation.

    Sized as panel A's own share of FIGSIZE_FIG4 (its half-width band) so
    each page's sub-panels come out at roughly the aspect ratio they have
    in the real figure, and laid out with the same nested-gridspec
    proportions.
    """
    w, h = FP.FIGSIZE_FIG4
    fig = plt.figure(figsize=(w * 0.6, h * 0.5))
    gs_A = gridspec.GridSpec(2, 3, left=0.1, right=0.9, bottom=0.12, top=0.86,
                             hspace=0.4, wspace=0.3)
    raster_axes  = [fig.add_subplot(gs_A[0, c]) for c in range(3)]
    spectra_axes = [fig.add_subplot(gs_A[1, c]) for c in range(3)]

    psth_axes = draw_panel_A(spectra_axes, raster_axes, spk, FOURIER_Q,
                             rec_boundaries_s=rec_boundaries_s)
    if title:
        fig.suptitle(title, fontsize=FP.FS_TITLE, y=0.97)
    for _ax in fig.axes:
        if _ax in psth_axes:
            continue
        _ax.spines["top"].set_visible(False)
        _ax.spines["right"].set_visible(False)
    return fig


# Fixed-range log scales: --color-scale name -> colour-axis ceiling (responders),
# the same in every panel.
LOG_COLOR_VMAX = {"log100": 100.0, "log200": 200.0}
# Log scales start at LOG_COLOR_VMIN, not 1 (2026-11-19): the responder
# counts are means over 10 repeats, so the smallest non-zero value is 0.1;
# starting there gives 1 its own colour, and 0 (which a log scale cannot
# place) gets the colormap's bottom end, reserved for it (LOG_ZERO_CMAP_FRAC).
LOG_COLOR_VMIN = 0.1
LOG_ZERO_CMAP_FRAC = 0.1  # share of the colormap's low end kept for exactly 0
HEAT_HGAP_IN = 0.75      # panel C: vertical gap between its sub-plot rows (inches)
HEAT_WSPACE_FRAC = 0.75  # panel C: column gap, as a fraction of the old C-F gap
HEAT_WGAP_SHARED_IN = 0.2  # panel C: column gap (inches) with one shared colorbar
HEAT_CBAR_PAD_IN = 0.12    # shared colorbar: gap from the right column (inches)
HEAT_CBAR_W_IN = 0.15      # shared colorbar: width (inches)


def _cell_edges(centres):
    """[first edge, last edge] of an evenly spaced grid of cell centres."""
    c = np.asarray(centres, dtype=float)
    d = c[1] - c[0]
    return [c[0] - d / 2, c[-1] + d / 2]


HEAT_CMAP = "Spectral_r"  # C-F default (ColorBrewer), chosen 2026-11-17 with the log scale
COLOR_SCALES = ("log", "linear", "log100", "log200")
DEFAULT_COLOR_SCALE = "log200"  # chosen 2026-11-18: one 1-200 log scale shared by all of panel C


def plot_fig4(fig4b_df, quads, spks, FOURIER_Q,
              out_dir: Path, rec_boundaries_s=None, out_name="Fig4.pdf", pdf=None,
              keys=None, color_scale=DEFAULT_COLOR_SCALE, cmap_name=HEAT_CMAP,
              fig4b_x="count", fig4b_ylim=None):
    example_spk = spks[example_unit_index(spks, keys=keys)]

    font = {"family": FP.FONT_FAMILY, "size": FP.FS_BODY_XL}
    matplotlib.rc("font", **font)

    # Two row-bands, each with its own 1x2 column split, rather than one
    # 3x6 grid. The top band is panel A (three mod-condition columns, its
    # own nested gs_A below) beside panel B (the FR-vs-NFC scatter); the
    # bottom band is C and D side by side -- the SAME q-value
    # responder-count heatmap analysis, C on the full pseudopopulation, D
    # restricted to the top-decile-sensitivity subset (see
    # compute_sensitivity) -- given the whole band width (instead of half
    # the figure height each, stacked, as in an earlier layout) so each
    # comes out closer to square. Variable names still reflect what each
    # axis plots, not its current letter (e.g. ax_scatter is panel B here,
    # ax_heatmap is panel C, ax_heatmap_top is panel D).
    #
    # Separate per-band splits specifically so the two bands' column
    # boundaries can differ: A needs more width than B (three sub-panels
    # against one scatter), while C and D want an EVEN split. A single
    # shared 6-column grid couldn't express that -- A and C spanned the same
    # columns, so widening A necessarily widened C too. The cost is that the
    # panel letters no longer land on one rectangle (B's and D's sit at
    # different x); that's accepted deliberately.
    #
    # height_ratios/hspace here are the values that reproduce the previous
    # 3-row grid's vertical layout: that grid's top band spanned two rows
    # PLUS the gap between them, so its band-to-band proportion was
    # 1.04:1.00, not the 1.2:1.6 its raw height_ratios suggested.
    # 2026-11-12: the bottom band is now a 2x2 block (C-F, Fig 3's four
    # populations, see below) instead of C+D side by side, so it gets twice
    # the top band's height (FIGSIZE_FIG4 grew to match).
    # 2026-11-17: the top band is shortened (1.04 -> TOP_BAND) and the
    # height handed to C-F, keeping every vertical GAP the same in inches.
    # The outer gap is unaffected (hspace is a fraction of the MEAN band
    # height, and the ratios' sum is unchanged); the nested grids' hspace is
    # relative to their own band's height, so _same_gap_hspace rescales it.
    TOP_BAND = 0.88
    RATIO_SUM = 1.04 + 2.1

    def _same_gap_hspace(hspace, old_band, new_band, n=2):
        # gap / band height = hspace / (n + hspace * (n - 1)); hold the gap.
        r = hspace / (n + hspace * (n - 1)) * old_band / new_band
        return n * r / (1 - r * (n - 1))

    # 2026-11-17 (later): C-F shrunk to BOTTOM_SCALE of their size in BOTH
    # directions, centred, with A/B and every gap unchanged in inches; the
    # figure gets shorter by the height they give up. Band heights below are
    # in inches at FIGSIZE_FIG4's height (before save_main_figure rescales).
    BOTTOM_SCALE = 0.8
    OUTER_HSPACE = 0.25
    fig_w, fig_h0 = FP.FIGSIZE_FIG4
    ratio_in = fig_h0 / (2 + OUTER_HSPACE) / (RATIO_SUM / 2)  # inches per ratio unit
    outer_gap = OUTER_HSPACE * fig_h0 / (2 + OUTER_HSPACE)
    top_h = TOP_BAND * ratio_in
    bot_h_full = (RATIO_SUM - TOP_BAND) * ratio_in
    bot_h = BOTTOM_SCALE * bot_h_full
    fig = plt.figure(figsize=(fig_w, top_h + bot_h + outer_gap))
    gs = gridspec.GridSpec(2, 1, left=0, bottom=0, right=1, top=1,
                           hspace=outer_gap / ((top_h + bot_h) / 2),
                           height_ratios=[top_h, bot_h])

    # Top band. width_ratios tilt toward A; wspace is wider than the bottom
    # band's because this gap has to keep panel A's rightmost PSTH twin axis
    # (its "PSTH (Hz)" label and tick labels, which sit on the axis's RIGHT
    # side) clear of B's "NFR" -- without the extra room the two y-labels
    # end up collinear. Both are fixed point sizes that don't shrink with
    # the figure, so the room has to be taken from B's width rather than
    # scaled.
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0],
                                              wspace=0.45, width_ratios=[1.43, 1.0])  # 0.32 before the letters moved left of the y-labels
    # Bottom band: even split, so C is exactly as wide as D. wspace holds
    # C's colorbar tick labels + colorbar label against D's y tick labels
    # (D's y-label itself is dropped, see below).
    # Narrowed by BOTTOM_SCALE between two empty spacer columns; wspace and
    # hspace rescaled so the gaps (colorbar labels, titles) keep their size.
    gs_bot_outer = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=gs[1], wspace=0,
        width_ratios=[(1 - BOTTOM_SCALE) / 2, BOTTOM_SCALE, (1 - BOTTOM_SCALE) / 2])
    # A fixed colour range (LOG_COLOR_VMAX) is the same in every sub-plot, so
    # it gets ONE colorbar, right of the block (2026-11-19); the per-panel
    # scales ("log", "linear") keep a colorbar per sub-plot.
    shared_cbar = color_scale in LOG_COLOR_VMAX
    bot_w = BOTTOM_SCALE * fig_w
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_bot_outer[1],
        # 2026-11-17: one panel (C) of four sub-plots sharing x and y, so
        # only the left column has y tick labels and only the bottom row x
        # tick labels; the gaps hold just the colorbars (wspace) and the
        # two-line titles (hspace, HEAT_HGAP_IN inches).
        wspace=(HEAT_WGAP_SHARED_IN / ((bot_w - HEAT_WGAP_SHARED_IN) / 2) if shared_cbar
                else HEAT_WSPACE_FRAC * _same_gap_hspace(0.2, 1.0, BOTTOM_SCALE)),
        hspace=HEAT_HGAP_IN / ((bot_h - HEAT_HGAP_IN) / 2))
    # Panel A's raster/spectra rows get their own nested gridspec so their
    # vertical gap can be tightened independently of the outer hspace (which
    # still needs to separate this whole A/B band from C/D below).
    # Raster+PSTH on TOP, spectrum BELOW: the raster is the raw observation
    # and the spectrum is what the analysis makes of it, so reading the
    # column top-to-bottom now follows that order.
    # wspace here is well below the outer grid's: panel A packs three columns
    # into half the figure width, so at FIGSIZE_FIG4's 7.5 in each is about an
    # inch wide and a gap proportional to that width is mostly wasted space,
    # while the outer gaps still have to clear B's and C/D's y-axis labels.
    gs_A = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top[0], wspace=0.3,
                                            hspace=_same_gap_hspace(0.5, 1.04, TOP_BAND))

    ax_A2 = fig.add_subplot(gs_A[0, 0])  # raster+PSTH, A=0
    ax_A4 = fig.add_subplot(gs_A[0, 1])  # raster+PSTH, A=0.5
    ax_A6 = fig.add_subplot(gs_A[0, 2])  # raster+PSTH, A=1
    ax_A1 = fig.add_subplot(gs_A[1, 0])  # spectrum,    A=0
    ax_A3 = fig.add_subplot(gs_A[1, 1])  # spectrum,    A=0.5
    ax_A5 = fig.add_subplot(gs_A[1, 2])  # spectrum,    A=1
    ax_scatter     = fig.add_subplot(gs_top[1])  # FR-vs-NFC scatter, panel B
    heat_axes = [fig.add_subplot(gs_bot[0, 0])]  # panel C's four sub-plots, shared axes
    heat_axes += [fig.add_subplot(gs_bot[r, c], sharex=heat_axes[0], sharey=heat_axes[0])
                  for r, c in ((0, 1), (1, 0), (1, 1))]

    spectra_axes = [ax_A1, ax_A3, ax_A5]
    raster_axes  = [ax_A2, ax_A4, ax_A6]

    psth_axes = draw_panel_A(spectra_axes, raster_axes, example_spk, FOURIER_Q,
                             rec_boundaries_s=rec_boundaries_s)

    # Panels C-F (2026-11-12, replacing the pigeon-HP pseudopopulation's C/D):
    # the q-value responder-count heatmap run on Fig 3's four populations,
    # each neuron contributing the very spike train Fig 3 tests it on (its
    # one recording, full analysed length; see
    # fig4s_fig3_populations.quadrant_sweeps). Same sweep as before: a random
    # fraction of the population is modulated at A (time warp at each
    # recording's own stimulus frequency, since 2026-11-12), Storey
    # q-values over the whole population, repeat-averaged responder count;
    # dotted contour = DETECTION_RESPONDERS. With the default fixed scale
    # (LOG_COLOR_VMAX) all four share one colorbar, with a dotted line at
    # DETECTION_RESPONDERS; "log"/"linear" give each panel its own scale.
    cbar_label = f"Responders (q < {QVALUE_FDR:g})"

    def _contour_color(cmap, norm, level):
        """Black or white, whichever contrasts with the colour the map gives
        the contour's own level (Spectral_r's pale green-yellow at 10
        responders hides a white line)."""
        r, g, b = cmap(norm(level))[:3]
        return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "white"

    def _style_colorbar(cb, contour_colors):
        """Plain-number log ticks, "0" on the below-scale triangle, and a
        line at each RESPONDER_CONTOURS level matching the panels' contours."""
        norm = cb.mappable.norm
        if isinstance(norm, mcolors.LogNorm):
            # Plain numbers (1, 3, 10, ...) rather than 10^0, 10^1, ...; no
            # tick at LOG_COLOR_VMIN, whose label would collide with the "0".
            ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000)
                     if t <= norm.vmax]
            if color_scale in LOG_COLOR_VMAX and norm.vmax not in ticks:
                ticks.append(norm.vmax)  # label a fixed ceiling, e.g. 200
            cb.set_ticks(ticks)
            cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
            cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
            # The min-extension triangle is exactly 0 (see LOG_COLOR_VMIN);
            # label it like a tick. It spans cb.extendfrac (default 0.05) of
            # the bar's length below it.
            pad_pt = cb.ax.yaxis.get_major_ticks()[0].get_pad() + plt.rcParams["ytick.major.size"]
            cb.ax.annotate("0", xy=(1, -0.025), xycoords="axes fraction",
                           xytext=(pad_pt, 0), textcoords="offset points",
                           ha="left", va="center",
                           fontsize=cb.ax.yaxis.get_ticklabels()[0].get_fontsize())
        for level, style in RESPONDER_CONTOURS.items():
            cb.ax.axhline(level, color=contour_colors[level], linestyle=style,
                          linewidth=plt.rcParams["lines.linewidth"])

    heat_ims, heat_cbars = [], []
    for i, (ax, (title, members, resp)) in enumerate(zip(heat_axes, quads)):
        pivot = (resp.groupby(["participation", "amplitude"])["responders"].mean()
                 .reset_index().pivot(index="participation", columns="amplitude", values="responders"))
        # color_scale: "log" = logarithmic, 1 responder to the
        # panel's own maximum, so every decade gets the same share of the
        # colours; "log100"/"log200" = logarithmic, fixed 1-100 / 1-200 in
        # every panel (LOG_COLOR_VMAX); "linear" = 0 to max.
        # Log scales: cells below 1 (incl. 0, which LogNorm would mask) /
        # above the ceiling take the colormap's end colours.
        log_color = color_scale != "linear"
        vals, norm, cmap = pivot.values, None, plt.get_cmap(cmap_name)
        if log_color:
            # 0 sits below the scale (LOG_COLOR_VMIN) and is drawn in the
            # colormap's bottom end, which the scale itself no longer uses.
            base = cmap
            cmap = mcolors.ListedColormap(base(np.linspace(LOG_ZERO_CMAP_FRAC, 1, 256)))
            vals = np.where(vals <= 0, LOG_COLOR_VMIN / 2, vals)
            norm = mcolors.LogNorm(vmin=LOG_COLOR_VMIN,
                                   vmax=LOG_COLOR_VMAX.get(color_scale, pivot.values.max()))
            cmap.set_under(base(0.0))
            cmap.set_over(base(1.0))
        im = ax.imshow(
            vals, aspect="auto", origin="lower", norm=norm, cmap=cmap,
            # Cell-centred: each grid value is the middle of its cell.
            extent=_cell_edges(pivot.columns) + _cell_edges(pivot.index),
        )
        heat_ims.append(im)
        # One contour per RESPONDER_CONTOURS level, each in black or white
        # (see _contour_color).
        contour_colors = {level: _contour_color(cmap, im.norm, level)
                          for level in RESPONDER_CONTOURS}
        for level, style in RESPONDER_CONTOURS.items():
            ax.contour(pivot.columns, pivot.index, pivot.values, levels=[level],
                       colors=contour_colors[level], linestyles=style)
        cb_extend = ("min" if color_scale == "log" else
                     "both" if color_scale in LOG_COLOR_VMAX else "neither")
        if not shared_cbar:
            # Colorbar label on the right column only (same quantity throughout).
            heat_cbars.append(fig.colorbar(im, ax=ax, label=cbar_label if i % 2 else None,
                                           extend=cb_extend))
            _style_colorbar(heat_cbars[-1], contour_colors)
        # Shared axes, 0 to 1 with ticks at 1 (the grids stop at 0.99 / 0.98,
        # so the last cell ends half a step short of 1).
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.tick_params(labelbottom=i >= 2, labelleft=i % 2 == 0)
        # One x-label (on the bottom-left sub-plot) and one y-label (on the
        # top-left), each re-centred across the block further down.
        if i == 2:
            ax.set_xlabel("Modulation amplitude (A) at stimulus frequency")
        if i == 0:
            ax.set_ylabel("Fraction of population modulated")
        # F's title is too long for one line: break after "sensitive" and
        # keep N on the second line, so it is still two lines like C-E.
        if "most sensitive " in title:
            head, tail = title.split("most sensitive ", 1)
            ax.set_title(f"{head}most sensitive\n{tail} (N = {len(members)})", fontsize=FP.FS_TITLE)
        else:
            ax.set_title(f"{title}\n(N = {len(members)})", fontsize=FP.FS_TITLE)

    if shared_cbar:
        # One colorbar right of the block, spanning both rows (same norm and
        # colormap in all four sub-plots, so any of their images will do).
        tr, br_ = heat_axes[1].get_position(), heat_axes[3].get_position()
        fig_w_in, fig_h_in = fig.get_size_inches()
        cax = fig.add_axes([tr.x1 + HEAT_CBAR_PAD_IN / fig_w_in, br_.y0,
                            HEAT_CBAR_W_IN / fig_w_in, tr.y1 - br_.y0])
        heat_cbars.append(fig.colorbar(heat_ims[0], cax=cax, label=cbar_label,
                                       extend=cb_extend))
        _style_colorbar(heat_cbars[-1], contour_colors)

    # Panel B (2026-11-22): NFC against spike count for Fig 3's pigeon HP
    # neurons, each on the spike train Fig 3 tests it on (compute_fig4b_df).
    # Spike count rather than firing rate on x: the recordings differ in
    # length (25-139 s), and under modulation the NFC grows with the number
    # of spikes, not the rate. Top-decile neurons (panel C bottom-right's)
    # get a black outline, drawn over the same points.
    # fig4b_x="rate" (--fig4b-x rate): firing rate (spike count / recording
    # length T) on x instead, as the panel was before 2026-11-22.
    if fig4b_x == "rate":
        fig4b_df = fig4b_df.assign(FR=fig4b_df["spk_count"] / fig4b_df["T"])
    x_col, x_label = {"count": ("spk_count", "Spike count"),
                      "rate": ("FR", "Firing rate (Hz)")}[fig4b_x]
    sns.scatterplot(data=fig4b_df, x=x_col, y="NFC", hue="mod",
                    palette=PALETTE_FIG4B, s=5, linewidth=0, alpha=FP.ALPHA_SCATTER, ax=ax_scatter)
    sns.scatterplot(data=fig4b_df[fig4b_df["top"]], x=x_col, y="NFC", hue="mod",
                    palette=PALETTE_FIG4B, s=5, linewidth=0.6, edgecolor="black",
                    alpha=FP.ALPHA_SCATTER, ax=ax_scatter, legend=False)
    handles, labels = ax_scatter.get_legend_handles_labels()
    mod_vals = AMPLITUDES_FIG4B
    pairs = [(h, l) for h, l in zip(handles, labels)
             if any(abs(float(l) - v) < 1e-9 for v in mod_vals)]
    pairs = pairs[::-1]  # high-to-low top-to-bottom, instead of seaborn's ascending hue order
    ax_scatter.legend([h for h, _ in pairs],
                [f"A={l}" for _, l in pairs],
                title="modulation", ncol=1, markerscale=3,
                fontsize=FP.FS_LEGEND, title_fontsize=FP.FS_LEGEND)
    # Each recording has its own off-frequency bin count, hence its own
    # eps-corrected null; their 99th percentiles span only ~3.05-3.12, so one
    # line at the median stands for all of them.
    ax_scatter.hlines(np.median(fig4b_df["null99"]), *ax_scatter.get_xlim(), color="grey")
    ax_scatter.set_ylabel("NFR")
    ax_scatter.set_xscale("log")
    ax_scatter.set_xlabel(x_label)
    # Clip the top of the y axis rather than let the A=0.6 tail set it (a few
    # points exceed NFC_YLIM_TOP); only the view is limited, nothing is dropped.
    # fig4b_ylim (--fig4b-ylim, 2026-11-22) lowers the cap to show the bulk
    # of the cloud. Every point above the cap is drawn as an upward arrow at
    # its x, above the axis, in its amplitude's colour: one row of arrows per
    # amplitude (lowest amplitude nearest the axis), so the colours don't
    # hide each other where neurons of both amplitudes are off the chart.
    # Each arrow runs from xy (the axis top at its x, pulled y0 points up by
    # shrinkB) to its head ARROW_PT above that.
    ylim_top = NFC_YLIM_TOP if fig4b_ylim is None else fig4b_ylim
    ax_scatter.set_ylim(top=ylim_top)
    above = fig4b_df[fig4b_df["NFC"] > ylim_top]
    mod_colors = dict(zip(AMPLITUDES_FIG4B, sns.color_palette(PALETTE_FIG4B, len(AMPLITUDES_FIG4B))))
    ROW_PT, ARROW_PT, GAP_PT = 9.0, 7.0, 2.0  # row pitch, arrow length, gap above the axis
    for row, (A, grp) in enumerate(sorted(above.groupby("mod"))):
        y0 = GAP_PT + row * ROW_PT
        for x in grp[x_col]:
            ax_scatter.annotate(
                "", xy=(x, 1), xycoords=("data", "axes fraction"),
                xytext=(0, y0 + ARROW_PT), textcoords="offset points",
                arrowprops=dict(arrowstyle="<|-", color=mod_colors[A], lw=0.8,
                                shrinkA=0, shrinkB=y0, mutation_scale=6),
                annotation_clip=False)

    # Panel letters sit just outside each panel's top-left corner, INCLUDING
    # its decorations: right of the letter is the y-label/tick labels, below
    # it the title. Earlier they were offset by a fixed figure fraction from
    # the axes box itself, which put them above the y-labels -- i.e. over
    # the plot -- so it was unclear which panel each one named.
    # The offsets are measured once from the drawn decorations and applied in
    # POINTS from the axes corner: labels and titles are fixed point sizes,
    # so the letters stay put when save_main_figure rescales the canvas.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt_per_px = 72.0 / fig.dpi
    LETTER_GAP_PT = 7.0

    def panel_letter(ax, letter, top_ax=None):
        # top_ax: take the letter's height from another panel instead, so
        # letters in one row line up (B has no title, A does).
        top_ax = ax if top_ax is None else top_ax
        box = ax.get_window_extent(renderer)
        tight = ax.get_tightbbox(renderer)
        dx = (tight.x0 - box.x0) * pt_per_px - LETTER_GAP_PT
        dy = (top_ax.get_tightbbox(renderer).y1
              - top_ax.get_window_extent(renderer).y1) * pt_per_px
        ax.annotate(letter, xy=(0, 1), xycoords=(ax.transAxes, top_ax.transAxes),
                    xytext=(dx, dy), textcoords="offset points",
                    fontfamily="arial", fontsize=12, fontweight="normal",
                    ha="right", va="top", annotation_clip=False)

    # Centre panel C's x-label under its bottom row and its y-label beside
    # its left column (figure fractions scale with the canvas, so this
    # survives save_main_figure's rescaling).
    tl, bl, br = (heat_axes[i].get_position() for i in (0, 2, 3))
    heat_axes[2].xaxis.label.set_x(((bl.x0 + br.x1) / 2 - bl.x0) / bl.width)
    heat_axes[0].yaxis.label.set_y(((bl.y0 + tl.y1) / 2 - tl.y0) / tl.height)

    panel_letter(ax_A2, "A")
    panel_letter(ax_scatter, "B", top_ax=ax_A2)
    panel_letter(heat_axes[0], "C")

    # The raster row's "Phase (rad)" is deliberately NOT nestled. A nestled
    # label is placed at a fixed axes FRACTION below the axis, which pinned
    # it much closer to its tick labels than the spectra row's "Hz" sits to
    # its own -- matplotlib places an un-nestled label by a fixed point
    # offset from the tick labels instead. Leaving both rows un-nestled is
    # what makes the two label gaps equal.

    # Open (top/right-despined) boxes throughout, matching Fig1's style. Done
    # in one pass at the end so it also catches the heatmaps, whose top/right
    # spines just re-outlined the imshow extent. The PSTH twin axes are
    # excluded -- their data axis IS the right spine, and only the rightmost
    # of them still shows it (see the loop above); fig.axes' colorbar axes
    # are excluded for the same reason (a despined colorbar reads as broken).
    _cbar_axes = {cb.ax for cb in heat_cbars}
    for _ax in fig.axes:
        if _ax in psth_axes or _ax in _cbar_axes:
            continue
        _ax.spines["top"].set_visible(False)
        _ax.spines["right"].set_visible(False)

    if pdf is not None:
        # bbox_inches="tight" is deliberately NOT passed when writing into a
        # multi-page PDF: it crops each page to its own content, so pages
        # would come out at differing sizes.
        pdf.savefig(fig, dpi=FP.DPI)
    else:
        out_path = out_dir / out_name
        FP.save_main_figure(fig, out_path)
        print(f"Saved {out_path}")
    if not in_notebook:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate Fig 4 (modulation sensitivity simulation)")
    parser.add_argument("--out-dir", default=FP.OUT_DIR, help="Output directory for PDFs")
    parser.add_argument("--data-dir", default=FP.DATA_DIR, help="Directory containing pipeline output .nwb files")
    parser.add_argument("--experiments", nargs="*", default=None,
                        help="Explicit experiment names to pool (default: auto-discover "
                             "every experiment YAML with species=='Pigeon' and area=='HP')")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel workers for the panel B/C/D sweeps. Worth setting: it "
                             "fans out the per-amplitude NFC lookup table, which dominates "
                             "runtime (~50 min at --workers 1, ~2.5 min at --workers 24). Each "
                             "worker holds its own copy of the pooled spike trains")
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute simulation even if cached pickles exist")
    parser.add_argument("--rec-boundaries", action="store_true",
                        help="DIAGNOSTIC: mark on panel A's rasters where each of the "
                             "plotted unit's own site's magnetic recordings begins on "
                             "the concatenated timeline (see concat_mag_recs). Writes a "
                             f"multi-page Fig4_rec_boundaries.pdf -- the whole figure, "
                             f"then {RANDOM_PANEL_A_UNITS} panel-A-only pages for randomly "
                             "drawn units -- so the real Fig4.pdf is untouched")
    parser.add_argument("--panel-a-unit", default=None,
                        help="DIAGNOSTIC: draw a single-page panel A for ONE pooled unit, "
                             "named by its pseudopopulation key ('<experiment>:<unit id>', "
                             "as printed by --rec-boundaries), with that unit's own site's "
                             "rec-start marks. Writes Fig4A_<experiment>_<id>.pdf. Implies "
                             "--rec-boundaries' marks but not its 11-page output")
    parser.add_argument("--cmap", default=HEAT_CMAP,
                        help=f"Colormap for panels C-F (default {HEAT_CMAP}); any other "
                             "adds _<cmap> to the output name")
    parser.add_argument("--color-scale", choices=COLOR_SCALES, default=DEFAULT_COLOR_SCALE,
                        help="Panels C-F colour axis: log = 1 to each panel's max, "
                             "linear = 0 to max, log100/log200 = 1-100/1-200 in every panel (default log200); anything but "
                             "the default adds _<scale> to the output name")
    parser.add_argument("--fig4b-ylim", type=float, default=None,
                        help=f"Panel B y-axis cap (default {NFC_YLIM_TOP}); points above it are "
                             "drawn as upward arrows. Adds _ylim<N> to the output name")
    parser.add_argument("--fig4b-x", choices=("count", "rate"), default="count",
                        help="Panel B x axis: spike count (default) or firing rate "
                             "(spike count / recording length); rate adds _fr to the output name")
    args = parser.parse_args([] if in_notebook else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # --rec-boundaries / --panel-a-unit pages are diagnostics, not Fig4.pdf.
    diag_dir = Path(FP.DIAGNOSTIC_DIR)
    diag_dir.mkdir(parents=True, exist_ok=True)
    Path(FIG4B_CACHE).parent.mkdir(parents=True, exist_ok=True)

    experiments = args.experiments or discover_pigeon_hp_experiments(_EXPERIMENTS_DIR)
    print(f"Pooling pigeon-HP pseudopopulation from: {experiments}")
    spks, Q_frac, keys = load_pseudopopulation_spks(args.data_dir, experiments)

    FOURIER_Q = fourier_Q_from_frac(spks, FREQ, Q_frac, context=f"[fig4 sim @ {FREQ}Hz] ")
    print(f"  Q_frac={Q_frac} (shared mag_Q_frac across pooled experiments) -> FOURIER_Q={FOURIER_Q} bins at {FREQ} Hz")

    # Panel B: Fig 3's pigeon HP neurons on their own spike trains (see
    # compute_fig4b_df); the pseudopopulation above now feeds only panel A.
    fig4b_df = compute_fig4b_df(recompute=args.recompute)
    d0 = fig4b_df.loc[fig4b_df["mod"] == 0]
    print(f"  panel B: {len(d0)} pigeon HP neurons, {int(d0.top.sum())} in the top decile")

    # Panels C-F (2026-11-12): Fig 3's four populations on Fig 3's own spike
    # trains (no cap). They replace the pseudopopulation's responder sweeps
    # (RESP_DF_CACHE / RESP_DF_TOP_DECILE_CACHE, no longer computed).
    # Imported here, not at the top: fig4s_fig3_populations imports this module.
    import fig4s_fig3_populations as f4s
    # stim_freq (2026-11-12): each recording is modulated, and tested, at its
    # own stimulus frequency (the frequency Fig 3 tests it at), not FREQ.
    quads = f4s.quadrant_sweeps(cap_s=None, workers=args.workers, recompute=args.recompute,
                                stim_freq=True)
    for title, members, resp in quads:
        print(f"  {title} (N={len(members)}): fraction modulated for {DETECTION_RESPONDERS} "
              f"responders at " + ", ".join(f"A={a:g}: {detection_participation(resp, a):.2f}"
                                            for a in QUOTED_AMPLITUDES))
    # Cited in the Results via importnumber (see tex_numbers.py).
    tex_numbers.write_numbers("fig4", {
        # One set of detection numbers per contour level (10 keeps the
        # unsuffixed names, 3 gets "_r3"; see detection_numbers).
        **{k: v for level in RESPONDER_CONTOURS
           for k, v in detection_numbers([(name, resp, len(members)) for name, (_, members, resp)
                                          in zip(("all", "pigeon", "hp", "top"), quads)],
                                         level=level).items()},
        **spike_count_sensitivity_numbers(fig4b_df)})

    if not args.rec_boundaries and not args.panel_a_unit:
        plot_fig4(fig4b_df, quads, spks,
                  FOURIER_Q, out_dir, keys=keys, color_scale=args.color_scale,
                  cmap_name=args.cmap, fig4b_x=args.fig4b_x, fig4b_ylim=args.fig4b_ylim,
                  out_name="Fig4" + ("" if args.color_scale == DEFAULT_COLOR_SCALE else f"_{args.color_scale}")
                  + ("" if args.cmap == HEAT_CMAP else f"_{args.cmap}")
                  + ("" if args.fig4b_x == "count" else "_fr")
                  + ("" if args.fig4b_ylim is None else f"_ylim{args.fig4b_ylim:g}") + ".pdf")
        return

    # --rec-boundaries: the marks belong to whichever SITE the unit being
    # drawn came from (panel A shows one unit, and each site has its own rec
    # tiling), so every page resolves that site from its own unit's key
    # rather than assuming one. Offsets are looked up once per site, not once
    # per page -- each lookup reopens that site's NWB file.
    offsets_by_experiment = {}

    def boundaries_for(unit_key):
        experiment = unit_key.split(":")[0]
        if experiment not in offsets_by_experiment:
            offsets_by_experiment[experiment] = mag_rec_offsets(args.data_dir, experiment)
        offsets, total_T = offsets_by_experiment[experiment]
        return experiment, offsets, total_T

    if args.panel_a_unit:
        if args.panel_a_unit not in keys:
            raise SystemExit(
                f"--panel-a-unit {args.panel_a_unit!r} is not a pooled unit. Keys look "
                f"like {keys[0]!r}; run with --rec-boundaries to list ten of them."
            )
        unit_i = keys.index(args.panel_a_unit)
        experiment, rec_boundaries_s, _T = boundaries_for(args.panel_a_unit)
        spk = spks[unit_i]
        fr = len(spk) / EQUAL_WINDOW_S
        safe = args.panel_a_unit.replace(":", "_")
        out_path = diag_dir / f"Fig4A_{safe}.pdf"
        fig = panel_A_page(
            spk, FOURIER_Q, rec_boundaries_s=rec_boundaries_s,
            title=f"{args.panel_a_unit}  --  {len(spk)} spikes over "
                  f"{EQUAL_WINDOW_S:g} s ({fr:.2f} Hz), "
                  f"{len(rec_boundaries_s)} recs")
        # bbox_inches="tight" here but NOT on the multi-page pdf.savefig calls
        # below: this is a standalone one-page file, so there is no other page
        # for it to stay size-consistent with, and the long unit-key title
        # otherwise runs off the panel-A-sized canvas.
        fig.savefig(out_path, bbox_inches="tight", dpi=FP.DPI)
        if not in_notebook:
            plt.close(fig)
        print(f"Saved {out_path} -- {len(spk)} spikes ({fr:.2f} Hz), rec starts at "
              f"t = {', '.join(f'{o:.1f}' for o in rec_boundaries_s)} s")
        return

    out_path = diag_dir / "Fig4_rec_boundaries.pdf"
    example_i = example_unit_index(spks, keys=keys)
    # Page 1: the real figure, exemplar unit and all, with the marks added --
    # so the diagnostic pages that follow can be read against the panel A
    # actually published. Pages 2+: one panel A per randomly drawn unit.
    rng = np.random.default_rng(RANDOM_PANEL_A_SEED)
    counts = np.array([len(s) for s in spks])
    # Drawn from the units whose spike count is at least the exemplar's own,
    # not from the whole pseudopopulation. Uniform over every pooled unit,
    # most draws land on a unit far too sparse to read: even with MIN_SPIKES
    # at 50 the count distribution stays strongly right-skewed, and a raster
    # of ~50 ticks spread over ~1750 cycles cannot show banding either way --
    # such pages would answer nothing. Keyed to the exemplar's OWN count rather than a hardcoded
    # number, so every page is at least as legible as the panel A it is being
    # compared against however example_unit_index resolves.
    pool = np.where(counts >= counts[example_i])[0]
    n_random = min(RANDOM_PANEL_A_UNITS, len(pool))
    random_is = rng.choice(pool, size=n_random, replace=False)
    print(f"  drawing {n_random} random units for the extra panel-A pages from the "
          f"{len(pool)} / {len(spks)} units with >={counts[example_i]} spikes "
          f"(the exemplar's own count)")

    with PdfPages(out_path) as pdf:
        experiment, rec_boundaries_s, exemplar_T = boundaries_for(keys[example_i])
        print(f"  panel A exemplar is from {experiment} "
              f"({exemplar_T:.1f} s timeline); marking {len(rec_boundaries_s)} rec "
              f"starts at t = {', '.join(f'{o:.1f}' for o in rec_boundaries_s)} s")
        plot_fig4(fig4b_df, quads, spks,
                  FOURIER_Q, out_dir, rec_boundaries_s=rec_boundaries_s, pdf=pdf,
                  keys=keys)

        for page_i, unit_i in enumerate(random_is, start=2):
            experiment, rec_boundaries_s, _T = boundaries_for(keys[unit_i])
            spk = spks[unit_i]
            fr = len(spk) / EQUAL_WINDOW_S
            print(f"  page {page_i}: {keys[unit_i]} -- {len(spk)} spikes "
                  f"({fr:.2f} Hz), {len(rec_boundaries_s)} rec starts")
            fig = panel_A_page(
                spk, FOURIER_Q, rec_boundaries_s=rec_boundaries_s,
                title=f"{keys[unit_i]}  --  {len(spk)} spikes over "
                      f"{EQUAL_WINDOW_S:g} s ({fr:.2f} Hz), "
                      f"{len(rec_boundaries_s)} recs")
            pdf.savefig(fig, dpi=FP.DPI)
            if not in_notebook:
                plt.close(fig)

    print(f"Saved {out_path} ({1 + n_random} pages)")


if __name__ == "__main__":
    if in_notebook:
        get_ipython().run_line_magic("config", "InlineBackend.figure_format = 'retina'")
    main()

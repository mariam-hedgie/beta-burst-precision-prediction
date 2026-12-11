"""Score three causal phase estimators on simulated beta bursts with known phase.

Run from the repository root:  python examples/known_phase_benchmark.py
Writes figures to figures/known-phase/ and a table to results/.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phase_targeting.estimators import ESTIMATORS  # noqa: E402
from phase_targeting.metrics import phase_error, summarize  # noqa: E402
from phase_targeting.simulate import SEGMENTS, simulate  # noqa: E402

FIG = ROOT / "figures" / "known-phase"
RESULTS = ROOT / "results"
COLORS = {"Sine fit": "#257de0", "Causal Hilbert": "#f47230", "AR-Hilbert": "#00b894"}
SEGMENT_COLORS = {"onset": "#fbe3d6", "peak": "#d6e6f8", "decay": "#d7f2ea"}

F0 = 20.0
BAND = (F0 - 4, F0 + 4)
SNRS_DB = [-5, 0, 5, 10]
DRIFT_HZ = 1.5        # SD of the slow frequency wander in the "drifting" runs
SEEDS = [0, 1, 2]
DURATION = 60.0
STEP = 0.005          # score one estimate every 5 ms
WARMUP = 0.6          # first query needs a full 0.5 s window


def options(name):
    return {"Sine fit": dict(f0=F0), "Causal Hilbert": dict(band=BAND),
            "AR-Hilbert": dict(band=BAND)}[name]


def run(sim):
    """Estimate phase at regularly spaced samples with every estimator."""
    query = np.arange(int(WARMUP * sim.fs), len(sim.signal), int(STEP * sim.fs))
    errors = {name: phase_error(f(sim.signal, sim.fs, query, **options(name)), sim.phase[query])
              for name, f in ESTIMATORS.items()}
    return query, errors


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows, locked = [], {}
    pooled = {}  # (snr, condition) -> name -> (errors, segments)

    # Main runs: frequency fixed at F0, every SNR. Extra runs: drifting
    # frequency at 0 dB, to show what frequency mismatch alone does.
    plan = [(snr, cond, 0.0) for snr in SNRS_DB for cond in ("bursts", "steady")]
    plan += [(0, cond, DRIFT_HZ) for cond in ("bursts", "steady")]
    for snr, condition, drift in plan:
        store = pooled.setdefault((snr, condition, drift), {n: ([], []) for n in ESTIMATORS})
        for seed in SEEDS:
            kwargs = dict(duration=DURATION, f0=F0, snr_db=snr, seed=seed, freq_drift=drift)
            if condition == "steady":
                kwargs.update(baseline_amp=1.0, burst_rate=0.0)
            sim = simulate(**kwargs)
            query, errors = run(sim)
            for name, err in errors.items():
                store[name][0].append(err)
                store[name][1].append(sim.segment[query])
            if condition == "bursts" and snr == 0:
                collect_burst_locked(sim, query, errors, locked.setdefault(drift, {}))
                if seed == 0:
                    example_figure(sim, query, errors, drift)

    for (snr, condition, drift), store in pooled.items():
        for name, (errs, segs) in store.items():
            err, seg = np.concatenate(errs), np.concatenate(segs)
            groups = {"all": np.ones_like(seg, bool)}
            if condition == "bursts":
                groups.update({s: seg == i for i, s in enumerate(SEGMENTS)})
            for group, mask in groups.items():
                rows.append(dict(snr_db=snr, freq_drift_hz=drift, condition=condition, estimator=name,
                                 segment=group, **summarize(err[mask])))

    with open(RESULTS / "known_phase_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})

    segment_figure(rows)
    snr_figure(rows)
    burst_locked_figure(locked)
    for drift in (0.0, DRIFT_HZ):
        print_table(rows, snr=0, drift=drift)


def lookup(rows, **match):
    return next(r for r in rows if all(r[k] == v for k, v in match.items()))


def print_table(rows, snr, drift):
    print(f"\nMean absolute phase error (degrees), SNR {snr} dB, frequency drift SD {drift} Hz")
    print(f"{'':16}" + "".join(f"{s:>9}" for s in (*SEGMENTS, "steady")))
    for name in ESTIMATORS:
        vals = [lookup(rows, snr_db=snr, freq_drift_hz=drift, condition="bursts", estimator=name,
                       segment=s)["mean_abs_deg"] for s in SEGMENTS]
        vals.append(lookup(rows, snr_db=snr, freq_drift_hz=drift, condition="steady", estimator=name,
                           segment="all")["mean_abs_deg"])
        print(f"{name:16}" + "".join(f"{v:9.1f}" for v in vals))


def drift_label(drift, capital=False):
    text = "frequency fixed at 20 Hz" if drift == 0 else f"frequency drifting (SD {drift:g} Hz)"
    return text[0].upper() + text[1:] if capital else text


def example_figure(sim, query, errors, drift):
    """One stretch of signal with its segments, and each estimator's error."""
    # Pick a burst at least 300 ms wide whose nearest neighbour is farthest away.
    centres = sim.burst_peaks / sim.fs
    gaps = np.abs(centres[:, None] - centres[None, :]) + np.eye(len(centres)) * 1e9
    isolation = gaps.min(axis=1)
    isolation[(centres < 1) | (centres > sim.time[-1] - 1) | (sim.burst_durations < 0.3)] = 0
    peak = sim.burst_peaks[np.argmax(isolation)]
    lo, hi = peak - int(0.8 * sim.fs), peak + int(0.8 * sim.fs)
    t = sim.time[lo:hi] - sim.time[peak]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, layout="constrained")
    shade(top, sim, lo, hi, peak, labels=True)
    shade(bottom, sim, lo, hi, peak)
    top.plot(t, sim.signal[lo:hi], color="#9a9a9a", linewidth=0.8, label="Simulated signal (with noise)")
    top.plot(t, sim.clean[lo:hi], color="#0b0b0b", linewidth=1.2, label="Beta component")
    top.plot(t, sim.envelope[lo:hi], color="#0b0b0b", linewidth=1, linestyle="--", label="True envelope")
    span = np.abs(sim.signal[lo:hi]).max()
    top.set(ylabel="Amplitude (a.u.)", ylim=(-1.15 * span, 1.9 * span),
            title=f"One simulated burst (SNR 0 dB, {drift_label(drift)})")
    top.legend(frameon=False, loc="upper left", fontsize=8, ncol=3)
    keep = (query >= lo) & (query < hi)
    for name, err in errors.items():
        bottom.plot(sim.time[query[keep]] - sim.time[peak], np.degrees(err[keep]),
                    color=COLORS[name], linewidth=1.4, label=name)
    bottom.axhline(0, color="#c2c2c2", linewidth=1)
    bottom.set(xlabel="Time from burst peak (s)", ylabel="Phase error (deg)\n(estimate − truth)",
               ylim=(-180, 180), yticks=[-180, -90, 0, 90, 180])
    bottom.legend(frameon=False, loc="lower left", fontsize=8, ncol=3)
    for ax in (top, bottom):
        style(ax)
    suffix = "" if drift == 0 else "-drifting"
    fig.savefig(FIG / f"example-burst{suffix}.png", dpi=150)
    plt.close(fig)


def shade(ax, sim, lo, hi, peak, labels=False):
    seg = sim.segment[lo:hi]
    t = sim.time[lo:hi] - sim.time[peak]
    for name, color in SEGMENT_COLORS.items():
        ax.fill_between(t, 0, 1, where=seg == SEGMENTS.index(name), color=color,
                        transform=ax.get_xaxis_transform(), linewidth=0)
        idx = np.flatnonzero(seg == SEGMENTS.index(name))
        idx = idx[np.abs(t[idx]) < 0.5]
        if labels and idx.size:
            ax.text(t[idx].mean(), 0.03, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color="#555555")


def segment_figure(rows):
    """Mean absolute error by burst segment, plus the steady-rhythm control."""
    groups = (*SEGMENTS, "steady")
    drifts = (0.0, DRIFT_HZ)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    width = 0.26
    for ax, drift in zip(axes, drifts):
        for k, name in enumerate(ESTIMATORS):
            vals = [lookup(rows, snr_db=0, freq_drift_hz=drift,
                           condition="steady" if g == "steady" else "bursts", estimator=name,
                           segment="all" if g == "steady" else g)["mean_abs_deg"] for g in groups]
            x = np.arange(len(groups)) + (k - 1) * (width + 0.02)
            ax.bar(x, vals, width, color=COLORS[name], label=name)
            for xi, v in zip(x, vals):
                ax.text(xi, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="#444444")
        ax.axhline(90, color="#c2c2c2", linestyle=":", linewidth=1)
        ax.text(-0.45, 91, "chance (90°)", ha="left", va="bottom", fontsize=7, color="#777777")
        ax.set_xticks(np.arange(len(groups)), ["Between\nbursts", "Onset", "Peak", "Decay",
                                               "Steady\n(control)"])
        ax.set(ylim=(0, 115), title=drift_label(drift, capital=True))
        style(ax)
    axes[0].set_ylabel("Mean absolute phase error (deg)")
    axes[0].legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    fig.suptitle(f"Phase error by burst segment (simulated, SNR 0 dB, {len(SEEDS)} × {DURATION:.0f} s each)")
    fig.savefig(FIG / "error-by-segment.png", dpi=150)
    plt.close(fig)


def snr_figure(rows):
    """Error against noise level, one panel per segment (fixed frequency)."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, seg in zip(axes, SEGMENTS):
        for name in ESTIMATORS:
            vals = [lookup(rows, snr_db=s, freq_drift_hz=0.0, condition="bursts", estimator=name,
                           segment=seg)["mean_abs_deg"] for s in SNRS_DB]
            ax.plot(SNRS_DB, vals, color=COLORS[name], linewidth=2, marker="o", markersize=5, label=name)
        ax.set(title=seg.capitalize(), xlabel="SNR (dB)", xticks=SNRS_DB, ylim=(0, 100))
        style(ax)
    axes[0].set_ylabel("Mean absolute phase error (deg)")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Phase error against noise level (frequency fixed at 20 Hz)")
    fig.savefig(FIG / "error-vs-snr.png", dpi=150)
    plt.close(fig)


def collect_burst_locked(sim, query, errors, locked):
    """Absolute error against time from burst peak, in units of burst width.

    Only bursts with no other burst peak within 2 widths are used, so the
    curve is not blurred by overlapping events.
    """
    peaks_t = sim.burst_peaks / sim.fs
    for p, (peak_t, width) in enumerate(zip(peaks_t, sim.burst_durations)):
        others = np.delete(peaks_t, p)
        if others.size and np.min(np.abs(others - peak_t)) < 2 * width:
            continue
        rel = (sim.time[query] - peak_t) / width
        keep = np.abs(rel) <= 1.5
        if keep.sum() < 10:
            continue
        for name, err in errors.items():
            locked.setdefault(name, []).append((rel[keep], np.abs(err[keep])))
        env_rel = (sim.time - peak_t) / width
        mask = np.abs(env_rel) <= 1.5
        locked.setdefault("_envelope", []).append(
            (env_rel[mask], sim.envelope[mask] / sim.envelope[sim.burst_peaks[p]]))


def burst_locked_figure(locked):
    bins = np.linspace(-1.5, 1.5, 31)
    centres = (bins[:-1] + bins[1:]) / 2
    drifts = sorted(locked)
    fig, axes = plt.subplots(2, len(drifts), figsize=(11, 5), sharex=True, sharey="row",
                             height_ratios=[1, 2.2], layout="constrained", squeeze=False)
    for col, drift in enumerate(drifts):
        top, bottom = axes[:, col]
        data = locked[drift]
        rel, env = map(np.concatenate, zip(*data["_envelope"]))
        idx = np.digitize(rel, bins) - 1
        top.plot(centres, [env[idx == i].mean() for i in range(len(centres))], color="#0b0b0b", linewidth=2)
        top.set(ylim=(0, 1.05), title=f"{drift_label(drift, capital=True)} (n = {len(data['_envelope'])} bursts)")
        for name in ESTIMATORS:
            rel, err = map(np.concatenate, zip(*data[name]))
            idx = np.digitize(rel, bins) - 1
            mean = np.array([np.degrees(err[idx == i].mean()) for i in range(len(centres))])
            bottom.plot(centres, mean, color=COLORS[name], linewidth=2, label=name)
        bottom.axhline(90, color="#c2c2c2", linestyle=":", linewidth=1)
        bottom.set(xlabel="Time from burst peak (burst widths, FWHM)", ylim=(0, 100))
        for ax in (top, bottom):
            ax.axvline(0, color="#c2c2c2", linewidth=1)
            style(ax)
    axes[0, 0].set_ylabel("Envelope\n(÷ peak)")
    axes[1, 0].set_ylabel("Mean absolute error (deg)")
    axes[1, 0].legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    fig.suptitle("Phase error through an isolated burst (SNR 0 dB)")
    fig.savefig(FIG / "burst-locked-error.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

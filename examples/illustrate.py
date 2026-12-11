"""Draw a transient oscillation with known timing from an analytic signal."""

from pathlib import Path

import matplotlib.pyplot as plt

from beta_burst import synthetic_burst


def main():
    time, waveform, envelope, _ = synthetic_burst()
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.plot(time, waveform, color="#0d546c", label="Synthetic waveform")
    ax.plot(time, envelope, color="#b45123", label="Generating envelope")
    ax.set(xlabel="Time (s)", ylabel="Amplitude (arbitrary units)",
           title="A brief oscillation with a known envelope", xlim=(0, 2))
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "synthetic-burst.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

# Can we target the phase of a beta burst?

A brief rhythm in the motor system can rise and fade within a few cycles. A closed-loop system that waits for a particular point in that rhythm has a narrow window to act. This project asks **when that timing can be trusted in motor cortex and the subthalamic nucleus (STN)**.

## The research question

In Parkinson’s research, beta activity is often studied in bursts, or brief stretches of stronger rhythmic activity. A burst can be easy to see in a retrospective recording while still being hard to time from the samples available as it unfolds. The project is designed to test whether simulated pulses land closer to their intended phase during bursts, between bursts, or at particular parts of a burst.

Motor cortex and STN provide two views of the motor circuit. Evaluating both lets us ask whether the same timing limitations appear at both sites. Earlier work has measured burst characteristics and coupling between those regions. This project focuses on retrospective evaluation of **phase-targeting accuracy**. [Yao et al., *Movement Disorders*](https://doi.org/10.1002/mds.30163)

## Why timing gets difficult

![Synthetic 20 Hz waveform and its generating envelope](figures/synthetic-burst.png)

The blue trace is a synthetic 20 Hz oscillation. The orange trace is the envelope used to generate it. In the center, successive cycles are easy to distinguish. Toward either edge, the waveform becomes weak and noise can make its phase harder to estimate. Because the generating phase is known in this example, it gives us a test signal for checking whether an error is scored at the intended time.

## Project milestones

| Milestone | What it answers | Status |
|---|---|---|
| Known-phase simulation | Checks whether a phase forecast stays accurate as a simulated rhythm rises and fades. A first benchmark compares steady and burst-like signals with known timing. | Done |
| Recording and timing audit | Where are there uninterrupted signals and a defensible common clock? | In progress |
| Signal and event review | In which intervals can we identify sustained beta activity and define event boundaries? | In progress |
| Offline phase-targeting evaluation | How does timing error change across burst states and across the two recording sites? | Started: scoring stimulation cycle by cycle (pulses per beta cycle and the phase of each pulse) |

## Known-phase simulation

`phase_targeting/` simulates beta bursts whose phase is known at every sample and compares three causal phase estimators: a fixed-frequency sine fit, a causal band-pass filter followed by the Hilbert transform, and AR forward prediction followed by the Hilbert transform ([Zrenner et al., 2018](https://doi.org/10.1016/j.brs.2017.11.016)). Error is scored separately between bursts and at burst onset, peak and decay.

![Phase error through an isolated simulated burst](figures/known-phase/burst-locked-error.png)

```
pip install -r requirements.txt
python examples/known_phase_benchmark.py   # figures/known-phase/ and results/
python -m pytest tests                     # checks
```

## Repository layout

| Path | Contents |
|---|---|
| `src/beta_burst/` | Analysis package (synthetic signals with known phase) |
| `phase_targeting/` | Known-phase benchmark: causal phase estimators and scoring |
| `results/` | Benchmark summary tables |
| `examples/` | Scripts that reproduce the figures |
| `tests/` | Unit tests |
| `figures/` | Figures used in this overview |

This repository holds the project overview, synthetic benchmarks and general methods. Analysis of clinical recordings happens in a separate lab repository, and no recordings or results derived from them are published here.

## Getting started

```bash
pip install -e ".[dev]"
pytest
python examples/illustrate.py   # redraws figures/synthetic-burst.png
```

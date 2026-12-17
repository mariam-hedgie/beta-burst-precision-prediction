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
| Offline phase-targeting evaluation | How does timing error change across burst states and across the two recording sites? | Started |

## About this repository

This repository is a high-level overview of the project. Code, methods and analysis of clinical recordings are kept in a private lab repository.

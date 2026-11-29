# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13, standard library only) reads an irregularly sampled
vibration series (`{"timestamps": [...], "values": [...]}`) and classifies its
underlying trend, estimating the onset of any lasting or temporary change:

- `sustained_rise` — baseline keeps rising through the end
- `step_stable` — baseline moves to a persistent higher plateau
- `spike_recovery` — multi-day elevation that recovers toward baseline
- `no_change` — baseline essentially unchanged
- `insufficient_data` — rules A/B/C (too few active readings, span < 14 days, or a 2–5 reading elevated tail)

Method: inactive floor readings are cut via the largest log-gap below the
median; isolated glitches are dropped by a two-sided median test; onset is
found with an argmax jump scan (median of 5 readings after vs 5 before each
split) with sustained-elevation gates; slow rises are separated by segmented
log-linear regression.

Dev score: 7/8 public examples (reference checker).

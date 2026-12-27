# ot-zone-guard

Code and results for the manuscript *Behaviour-Based Anomaly Detection and Risk-Aware Network Segmentation for Securing Industrial OT/ICS Environments* (not yet peer reviewed).

Scores each process zone of the HAI testbed with virtual sensors and replays segmentation policies by expected cost.

| Expected cost per day | HAI 21.03 (development) | HAI 20.07 (confirmation) |
|---|---|---|
| No segmentation | 1,914 | 3,960 |
| Zone isolation, fixed threshold | 1,136 | 2,609 |
| Risk-aware, two actions | 1,109 | 1,472 |
| Risk-aware, three actions | 962 | 1,601 |

The replay result above does **not** carry over when isolation acts on a simulated plant:

| Unsafe minutes per attack run | Plant as calibrated |
|---|---|
| No action | 13.7 |
| Three actions, last value latched | 32.7 |
| Two actions, trusted fallback | 13.8 |
| Perfect detection, trusted fallback | 3.8 |

Replacing only the inconsistent signal, with the conduit left open, does help (third study, frozen code, new runs; `results/closed_loop3_frozen.sha256`):

| Unsafe minutes per attack run | Plant as calibrated | Aged plant | 20 altered plants |
|---|---|---|---|
| No action | 9.6 | 10.4 | 10.2 |
| Zone isolation, bounded | 11.0 | 11.7 | 10.9 |
| Selective gateway | 2.8 | 5.3 | 2.9 |
| Perfect detection | 2.4 | 3.3 | 2.5 |

On the Tennessee Eastman process, a plant model by other authors, with the same evidence for every policy (runs that end in a shutdown):

| Policy | Attack, 400 runs | Fault without attack, 200 runs | Attack, 200 runs (trained with disturbances) | Fault without attack, 200 runs (trained with disturbances) |
|---|---|---|---|---|
| No action | 172 | 6 | 76 | 4 |
| Zone isolation, trusted value | 110 | 62 | 34 | 58 |
| Single signal, replaced | 32 | 58 | 11 | 44 |
| Single signals, limited | 73 | 47 | 28 | 8 |

**Hazard:** replacing signals can shut down a healthy plant during an ordinary process fault. Limiting is the safer form, and only for disturbances of a kind seen in training (48 of 200 otherwise). This is research code on simulated plants; do not connect it to real equipment.

Model-aware attacker and takeover (`src/tep_extra.py`, 200 new runs each, hashed in `results/tep_extra_frozen.sha256`): an attacker who sends the gateway's own estimate plus 0.95 of the threshold causes 106/200 shutdowns without action, 86 with limiting and 68 with zone isolation, so the models must be protected. A latched virtual-sensor takeover did worse than replacement (57 vs 21 under attack, 52 vs 45 under faults). The gateway needs about 4 µs per value (`results/tep_timing.json`).

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh data
for v in hai-21.03 hai-20.07; do
  python src/detect.py data/hai $v results/scores_$v.npz
  python src/policy.py results/scores_$v.npz results/$v
done
python src/drift.py results
python src/cost_tables.py results
cd src && PYTHONPATH=. python closed_loop.py ../results 300        # about 20 minutes
for w in attack normal; do PYTHONPATH=. python closed_loop2.py ../results $w; done && cd ..
python src/closed_loop_summary.py results
cd src && export OMP_NUM_THREADS=1 && for w in base aged altered evade; do python closed_loop3.py ../results $w; done && cd ..   # about 2 hours
python src/closed_loop3_summary.py results
python src/setpoints_hai.py data/hai results
# Tennessee Eastman process (needs gcc; about 2.5 hours on 2 cores)
bash scripts/build_tep.sh data/tennessee-eastman-challenge && cd src && export OMP_NUM_THREADS=1
for w in attack normal fault_attack fault_normal; do python tep_confirm.py ../results $w; python tep_confirm2.py ../results $w all; done
python tep_confirm2.py ../results attack held; python tep_confirm2.py ../results fault_normal held
python tep_summary.py ../results; python tep_summary2.py ../results; python plant2_limit.py ../results; cd ..
python src/figures.py
```

The figures can be redrawn from the included result files without the data.

## Files

- `src/detect.py` zone models and baselines; `src/policy.py` evidence, actions, replay; `src/drift.py` calibration drift; `src/cost_tables.py` random cost tables
- `src/plant.py` simulated plant; `src/closed_loop.py`, `src/closed_loop2.py` closed-loop experiments. `plant.py` gained the trusted-fallback option after the first experiment; behaviour without it is unchanged
- `src/plant2.py` plant with operator changes and altered constants; `src/gateway.py` signal-selective gateway; `src/closed_loop3.py` its confirmation; `src/setpoints_hai.py` set-point estimation on real data
- `src/tep/wrap.c`, `src/tep/tep.py` closed-loop Tennessee Eastman process with conduits; `src/tep_study.py` policies; `src/tep_confirm.py`, `src/tep_confirm2.py` the two confirmations; `results/tep_frozen.sha256`, `results/tep2_frozen.sha256` hashes (the second lists `tep_study.py` after one more variant was added)
- `results/frozen_before_hai-20.07.sha256`: hashes of both scripts recorded before the confirmation run
- `results/` every number in the paper; `figures/` the paper figures; `scripts/fetch_data.sh` public data at fixed commits

## Limits

The gateway does not stop falsified sensors inside a zone. Some real set points cannot be estimated well enough. The replay assumes that isolation does not change the process. The simulated plant was written for this study and is not validated against a real one. Costs and consequences are assumptions.

## Data and licence

The data belong to their original projects and are not redistributed here. The code is under the MIT licence. Generative AI (Claude, Anthropic) was used to write the code.

The process model is compiled from camaramm/tennessee-eastman-challenge (MIT) and is not redistributed. The control scheme in `wrap.c` is written after `temain_mod.f`, Copyright (c) 1998-2002 The Board of Trustees of the University of Illinois (open licence; see jkitchin/tennessee-eastman-profBraatz).

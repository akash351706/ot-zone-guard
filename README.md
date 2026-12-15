# ot-zone-guard

Code and results for the manuscript *Behaviour-Based Anomaly Detection and Risk-Aware Network Segmentation for Securing Industrial OT/ICS Environments* (not yet peer reviewed).

Scores each process zone of the HAI testbed with virtual sensors and replays segmentation policies by expected cost.

| Expected cost per day | HAI 21.03 (development) | HAI 20.07 (confirmation) |
|---|---|---|
| No segmentation | 1,914 | 3,960 |
| Zone isolation, fixed threshold | 1,136 | 2,609 |
| Risk-aware, two actions | 1,109 | 1,472 |
| Risk-aware, three actions | 962 | 1,601 |

## Reproduce

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh data
for v in hai-21.03 hai-20.07; do
  python src/detect.py data/hai $v results/scores_$v.npz
  python src/policy.py results/scores_$v.npz results/$v
done
python src/drift.py results
python src/figures.py
```

The figures can be redrawn from the included result files without the data.

## Files

- `src/detect.py` zone models and baselines; `src/policy.py` evidence, actions, replay; `src/drift.py` calibration drift
- `results/frozen_before_hai-20.07.sha256`: hashes of both scripts recorded before the confirmation run
- `results/` every number in the paper; `figures/` the paper figures; `scripts/fetch_data.sh` public data at fixed commits

## Limits

Offline replay only: isolating a zone does not change the recorded process. Costs and consequences are assumptions.

## Data and licence

The data belong to their original projects and are not redistributed here. The code is under the MIT licence. Generative AI (Claude, Anthropic) was used to write the code.

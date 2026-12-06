# Flop-net label test (2026-11-23)

`curves.json`: held-out hand MAE (pots, 67 exact flop-end states) of flop-end nets trained on
noisy K=50 labels (arm a), K=400 labels (c) and exact labels (b), by training-set size. At matched
labelling cost (~40-54 A5000-h): a 0.0334, c 0.0592, b 0.0919; label noise made no difference at
N=150. Produced by `flopnet_curves` on branch `vn-flopnet` (plan `PLAN_flopnet_test.md`).

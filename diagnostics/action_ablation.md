# Zero-Retraining Action Ablation: Baseline A vs. Pair-Conditioned Candidate B

## Question & Verdict
- **Question**: Does preventing opposing movement buttons (`MOVE_FORWARD`/`MOVE_BACKWARD`, `MOVE_LEFT`/`MOVE_RIGHT`, `TURN_LEFT`/`TURN_RIGHT`) via exact pair conditioning improve gameplay without changing how `ATTACK`, `USE`, or `SELECT_NEXT_WEAPON` are sampled?
- **Verdict**: **Retain Baseline A** in `submission/agent.py` (original weights and `submission/agent.py` preserved). Although Candidate B raised overall exits from `9/36 (25.0%)` to `14/36 (38.9%)` (`only_B_exited = 7`, `only_A_exited = 2`) and achieved `9/9` exits on `heldout_key_backtrack`, it did **not** improve across all layout families: on the two non-backtracking combat/maze families (`heldout_cross_arena` and `heldout_s_maze`), exits stayed flat (`2/18` vs `2/18`), kills dropped (`19` -> `15`), deaths edged up (`12` -> `13`), and weapon-swap spamming remained unchanged (`43.59%` button presses; `17.62%` confirmed swaps/step).

## 1. Reconciled Summary of `diagnostics/episodes.csv`

| Mode | Map | N | Exits | Died | Timeout | Mean Keys | Mean Kills | Mean Cells | Mean Dmg | `r_total` | Sum of Components | Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | `train_arena_00` | 3 | 0 | 3 | 0 | 0.00 | 1.00 | 18.67 | 112.0 | -1.1353 | -1.1353 | 0.0e+00 |
| `sampled` | `train_arena_00` | 3 | 0 | 3 | 0 | 0.00 | 1.67 | 13.33 | 111.0 | -1.1903 | -1.1903 | 0.0e+00 |
| `random` | `train_arena_00` | 3 | 0 | 3 | 0 | 0.00 | 1.67 | 6.67 | 105.0 | -1.4643 | -1.4643 | 0.0e+00 |
| `greedy` | `heldout_backtrack_00` | 3 | 0 | 0 | 3 | 1.00 | 0.00 | 15.00 | 0.0 | 1.0000 | 1.0000 | 1.1e-16 |
| `sampled` | `heldout_backtrack_00` | 3 | 2 | 1 | 0 | 1.00 | 0.00 | 32.67 | 48.0 | 7.1987 | 7.1987 | 8.9e-16 |
| `random` | `heldout_backtrack_00` | 3 | 0 | 0 | 3 | 0.67 | 0.00 | 30.67 | 0.0 | 1.2833 | 1.2833 | 0.0e+00 |

### Reward Component Reconciliation by Mode (`diagnostics/episodes.csv`)

| Mode | N | `r_exit` | `r_death` | `r_keys` | `r_doors` | `r_locked_doors` | `r_novelty` | `r_kills` | `r_damage` | `r_step` | `r_total` | Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy` | 6 | 0.0000 | -0.7500 | 0.7500 | 0.0000 | 0.0000 | 0.7917 | 0.1250 | -0.2800 | -0.7043 | -0.0677 | 1.5e-16 |
| `sampled` | 6 | 1.8333 | -1.0000 | 0.7500 | 0.0000 | 1.0000 | 1.0750 | 0.2083 | -0.3975 | -0.4650 | 3.0042 | 0.0e+00 |
| `random` | 6 | 0.0000 | -0.7500 | 0.5000 | 0.0000 | 0.0000 | 0.8833 | 0.2083 | -0.2625 | -0.6697 | -0.0905 | 1.2e-16 |

## 2. Paired A/B Test Across 12 Held-Out Maps × 3 Seeds (36 Paired Episodes)

- **Paired exit outcomes (`N = 36` pairs)**: `both_exited = 7`, `only_B_exited = 7`, `only_A_exited = 2`, `neither_exited = 20`.

| Metric | Baseline A (`9x Bernoulli`) | Candidate B (`3x Pair Cat + 3x Bern`) |
| --- | ---: | ---: |
| Episodes | 36 | 36 |
| Exits (Rate) | 9 (25.0%) | 14 (38.9%) |
| Died / Survival Rate | 20 (44.4%) | 19 (47.2%) |
| Timeouts | 7 | 3 |
| Mean Keys / Doors Opened | 0.39 / 1.00 | 0.47 / 1.22 |
| Unlocks After Key (Locked-Door Families) | 8/14 | 9/17 |
| Mean Kills / Mean Damage | 0.583 / 76.4 | 0.583 / 71.6 |
| Mean Cells Explored | 29.97 | 31.58 |
| Mean `r_total` | 2.3952 | 3.6224 |
| Mean / p95 Step Latency (ms) | 1.399 / 1.793 | 1.714 / 2.141 |

## 3. Layout-Family Breakdown (Combat Survival & Key-Door Unlocks)

| Family (9 eps/mode) | Mode | Exits | Died | Keys | Locked Unlocks | Kills | Mean Dmg | Mean Cells |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `heldout_cross_arena` | `A_bernoulli` | 2/9 | 7 | 0 | 0 | 10 | 95.8 | 30.22 |
| `heldout_cross_arena` | `B_pair_cond` | 2/9 | 7 | 0 | 0 | 7 | 96.8 | 23.89 |
| `heldout_key_backtrack` | `A_bernoulli` | 5/9 | 1 | 9 | 8 | 0 | 33.7 | 39.11 |
| `heldout_key_backtrack` | `B_pair_cond` | 9/9 | 0 | 9 | 9 | 0 | 16.0 | 39.33 |
| `heldout_l_gauntlet` | `A_bernoulli` | 2/9 | 7 | 5 | 0 | 2 | 91.3 | 27.56 |
| `heldout_l_gauntlet` | `B_pair_cond` | 3/9 | 6 | 8 | 0 | 6 | 80.3 | 38.11 |
| `heldout_s_maze` | `A_bernoulli` | 0/9 | 5 | 0 | 0 | 9 | 85.0 | 23.00 |
| `heldout_s_maze` | `B_pair_cond` | 0/9 | 6 | 0 | 0 | 8 | 93.3 | 25.00 |

## 4. Mechanism Checks (Stalls, `P(forward)`, and Weapon Switching)

| Check | Baseline A | Candidate B |
| --- | ---: | ---: |
| Opposing-Button Conflict Rate (impl. check) | 6456/11756 (54.92%) | 0/10752 (0.00%) |
| Near-Wall Stalls (`front==wall & d<40 & speed<0.5`) | 1025/6307 (16.25%) | 894/6212 (14.39%) |
| Raw `P(forward)` Near Wall (`d<40`) vs Clear (`d>=128`) | 0.652 vs 0.735 | 0.666 vs 0.767 |
| Actual `MOVE_FORWARD==1` Near Wall vs Clear | 0.656 vs 0.721 | 0.607 vs 0.730 |
| `SELECT_NEXT_WEAPON` Button Presses | 5074/11756 (43.16%) | 4687/10752 (43.59%) |
| Confirmed Weapon Changes (`selected_weapon` delta) | 2095/11756 (17.82%) | 1894/10752 (17.62%) |

## 5. Reproduction & Artifacts
```bash
OMP_NUM_THREADS=1 uv run python diagnostics/run_action_ablation.py
uv run python diagnostics/write_ablation_report.py
uv run python validate.py
```

- Paired episode CSV (72 rows): `diagnostics/ablation_episodes.csv`
- Reconciled summary JSON: `diagnostics/prev_reconciled.json`
- Ablation summary JSON: `diagnostics/ablation_summary.json`
- Preserved submission weights & agent: `submission/weights/model.pt`, `submission/agent.py`

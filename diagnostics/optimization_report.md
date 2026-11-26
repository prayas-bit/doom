**RECOMMEND CANDIDATE** — Across 60 paired cases (120 episodes: 24 primary pairs in `diagnostics/opt_episodes.csv` plus 36 fresh-seed confirmation pairs in `diagnostics/opt_confirm_episodes.csv`) on the `122,880`-decision checkpoint, Candidate B improved exits from `13/60 (21.7%)` to `19/60 (31.7%)` (`B_only=10, A_only=4, both=9, neither=37`), held overall combat survival equal (`25/60` vs `25/60`), improved arena kills (`9 -> 15`) and arena survival (`2/15 -> 3/15`), improved key-to-door unlocks (`15/27` vs `14/27`), and passed `validate.py` on an isolated copy. Per your constraint, repository `submission/agent.py` and `submission/weights/model.pt` were NOT overwritten.

*Caveats*: On the initial 24-pair split alone, primary survival was `7/24` (B) vs `9/24` (A) and `heldout_cross_arena` was `0/6` (B) vs `1/6` (A) before reversing to `3/9` vs `1/9` on the 36 fresh confirmation pairs. `heldout_s_maze` remained `0/15` exits for both variants, and `SELECT_NEXT_WEAPON` remained noisy (`~42.4%` press rate) without retraining.

## 1. Checkpoint, Config & Implementation Verification
- **Checkpoint**: `/home/shivam/Documents/Doommaxxing/training/runs/gru_baseline/best.pt` (step `122880`, `sha256: d8adae7db4024977a1c22f5e8528a0cc91467911435d059b0e00a81302525bbe`)
- **Button Order (`doom_env.spaces.BUTTONS`)**: `['MOVE_FORWARD', 'MOVE_BACKWARD', 'MOVE_LEFT', 'MOVE_RIGHT', 'TURN_LEFT', 'TURN_RIGHT', 'ATTACK', 'USE', 'SELECT_NEXT_WEAPON']`
- **Opposing Pairs (Candidate B)**: `[['MOVE_FORWARD', 'MOVE_BACKWARD'], ['MOVE_LEFT', 'MOVE_RIGHT'], ['TURN_LEFT', 'TURN_RIGHT']]`
- **Primary Schedule**: `12` held-out maps × `env_seeds=[0, 1]` (`seed_offset=7000`) -> `24` paired cases (`48` episodes)
- **Fresh Confirmation Schedule**: `12` held-out maps × `env_seeds=[2, 3, 4]` (`seed_offset=8000`) -> `36` paired cases (`72` episodes)
- **Unit Tests**: `zero_logit_pair_freqs_9000_draws = {'MOVE_FORWARD/MOVE_BACKWARD': [0.3262, 0.3344, 0.3393], 'MOVE_LEFT/MOVE_RIGHT': [0.3388, 0.3256, 0.3357], 'TURN_LEFT/TURN_RIGHT': [0.3271, 0.3389, 0.334]}`, `opposing_conflicts_in_9500_draws = 0`, `move_turn_fire_together_observed = True`

## 2. Paired Exit Breakdown by Layout

### Primary 24 Pairs (`diagnostics/opt_episodes.csv`, 48 episodes)
- Overall pairs: `A_only=2`, `B_only=4`, `both=2`, `neither=16` | Exits: A=`4/24`, B=`6/24`

| Layout Family (6 pairs each) | `A_only` | `B_only` | `both` | `neither` | A Exits / Surv / Kills | B Exits / Surv / Kills |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `heldout_cross_arena` | 1 | 0 | 0 | 5 | 1/6 / 1 / 4 | 0/6 / 0 / 7 |
| `heldout_key_backtrack` | 0 | 3 | 2 | 1 | 2/6 / 5 / 0 | 5/6 / 6 / 0 |
| `heldout_l_gauntlet` | 1 | 1 | 0 | 4 | 1/6 / 1 / 3 | 1/6 / 1 / 3 |
| `heldout_s_maze` | 0 | 0 | 0 | 6 | 0/6 / 2 / 2 | 0/6 / 0 / 3 |

### Fresh-Seed Confirmation (36 Pairs) + Combined (60 Pairs / 120 Episodes)
- Fresh 36 pairs (`opt_confirm_episodes.csv`): `A_only=2`, `B_only=6`, `both=7`, `neither=21` | Exits: A=`9/36`, B=`13/36`
- Combined 60 pairs: `A_only=4`, `B_only=10`, `both=9`, `neither=37` | Exits: A=`13/60`, B=`19/60`

| Combined Layout (15 pairs each) | `A_only` | `B_only` | `both` | `neither` | A Exits / Surv / Kills | B Exits / Surv / Kills |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `heldout_cross_arena` | 1 | 2 | 1 | 11 | 2/15 / 2 / 9 | 3/15 / 3 / 15 |
| `heldout_key_backtrack` | 2 | 4 | 7 | 2 | 9/15 / 14 / 0 | 11/15 / 14 / 0 |
| `heldout_l_gauntlet` | 1 | 4 | 1 | 9 | 2/15 / 3 / 12 | 5/15 / 6 / 12 |
| `heldout_s_maze` | 0 | 0 | 0 | 15 | 0/15 / 6 / 10 | 0/15 / 2 / 8 |

## 3. Progression & Behavioral Diagnosis

| Metric | Primary A (24 eps) | Primary B (24 eps) | Combined A (60 eps) | Combined B (60 eps) |
| --- | ---: | ---: | ---: | ---: |
| Matching-door unlocks after key pickup | 5/11 | 6/12 | 14/27 | 15/27 |
| Opposing-button conflict rate | 4109/7750 (53.02%) | 0/6987 (0.00%) | 11589/21635 (53.57%) | 0/19516 (0.00%) |
| Near-wall stall rate (`wall & d<40 & v<0.5`) | 547/4086 (13.39%) | 541/4183 (12.93%) | 1807/11699 (15.45%) | 1539/11363 (13.54%) |
| Forward rate: near wall (`d<40`) vs clear (`d>=128`) | 0.612 vs 0.722 | 0.600 vs 0.716 | 0.649 vs 0.729 | 0.614 vs 0.714 |
| Weapon-switch presses (`SELECT_NEXT_WEAPON`) | 3315/7750 (42.77%) | 2979/6987 (42.64%) | 9147/21635 (42.28%) | 8274/19516 (42.40%) |

- **Wall-pushing hypothesis answered**: Removing opposing conflicts did **not** cause the agent to push walls harder (forward rate near walls stayed slightly lower: `0.600` in B vs `0.612` in A on primary; `0.614` vs `0.649` combined), and near-wall stalls dropped slightly (`13.39% -> 12.93%` primary; `15.45% -> 13.54%` combined).
- **Failure trace (`diagnostics/opt_failure_trace.csv`, Candidate B on `heldout_arena_00`, `env_seed=0`, `steps 107–186`)**: With `conflict=0`, the agent strafed around walls cleanly (`speed=4–8 u/tic`), but when an enemy appeared ahead at steps `126–135` (`front_ray_type=enemy, dist=16.7–163.6`), it pressed `SELECT_NEXT_WEAPON` without `ATTACK` on 5 of 10 steps (`hp: 59 -> 44 -> 29 -> 26`), leading to death.

## 4. Isolated Candidate B Validator Output
```text
Validating /tmp/doom_cand_b  (contract 1.0.0-draft)

 [33m![0m Repository size: not a git repository; measuring all files (excluding .venv)
 [32m✓[0m Repository size (tracked files): 619.1 KB of 1.0 GB
 [32m✓[0m requirements.txt: no extra packages
 [32m✓[0m DoomAgent interface: __init__, reset, act
 [32m✓[0m CPU limit: agent pinned to 1 CPU (core 15), like the evaluation sandbox
 [32m✓[0m Initialization: 1.7s (limit 60s) on device 'cpu'
 [32m✓[0m Episode on 'two_rooms.wad:MAP01': 525 steps, tick cap, agent time 3.6s of 21.0s budget, 4.6s wall-clock
 [32m✓[0m Step latency 'two_rooms.wad:MAP01': first 20 ms, p50 6.6 ms, p99 15.1 ms, max 20 ms
 [32m✓[0m Peak RAM: 246 MB resident (limit 8192 MB, including files written to /tmp)

[32mPASSED[0m with 1 warning(s).
```

## 5. Unrun Tests, Missing Data & Reproduction
- **Step 5 retraining**: **Not run** (local retraining budget = `0` minutes).
- **GPU / Docker checks**: `--docker` sandbox and RTX 3090 2 GB VRAM limit were not run on this CPU-only host (Docker daemon not running).

### Reproduction Commands
```bash
OMP_NUM_THREADS=1 .venv/bin/python diagnostics/run_opt_ab.py
.venv/bin/python diagnostics/write_opt_report.py
```

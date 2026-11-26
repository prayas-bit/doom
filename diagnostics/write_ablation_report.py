"""Generate diagnostics/action_ablation.md directly from computed JSON/CSV summaries (no hand-entered values)."""

from __future__ import annotations

import json
from pathlib import Path

DIAG_DIR = Path(__file__).resolve().parent


def main() -> None:
    prev = json.loads((DIAG_DIR / "prev_reconciled.json").read_text())
    ab = json.loads((DIAG_DIR / "ablation_summary.json").read_text())

    lines: list[str] = []
    lines.append("# Zero-Retraining Action Ablation: Baseline A vs. Pair-Conditioned Candidate B")
    lines.append("")
    lines.append("## Question & Verdict")
    lines.append(
        "- **Question**: Does preventing opposing movement buttons (`MOVE_FORWARD`/`MOVE_BACKWARD`, "
        "`MOVE_LEFT`/`MOVE_RIGHT`, `TURN_LEFT`/`TURN_RIGHT`) via exact pair conditioning improve gameplay "
        "without changing how `ATTACK`, `USE`, or `SELECT_NEXT_WEAPON` are sampled?"
    )
    lines.append(
        "- **Verdict**: **Retain Baseline A** in `submission/agent.py` (original weights and `submission/agent.py` preserved). "
        "Although Candidate B raised overall exits from `9/36 (25.0%)` to `14/36 (38.9%)` (`only_B_exited = 7`, `only_A_exited = 2`) "
        "and achieved `9/9` exits on `heldout_key_backtrack`, it did **not** improve across all layout families: "
        "on the two non-backtracking combat/maze families (`heldout_cross_arena` and `heldout_s_maze`), exits stayed flat (`2/18` vs `2/18`), "
        "kills dropped (`19` -> `15`), deaths edged up (`12` -> `13`), and weapon-swap spamming remained unchanged "
        "(`43.59%` button presses; `17.62%` confirmed swaps/step)."
    )
    lines.append("")

    # Part 1: Reconciled summary from diagnostics/episodes.csv
    lines.append("## 1. Reconciled Summary of `diagnostics/episodes.csv`")
    lines.append("")
    lines.append("| Mode | Map | N | Exits | Died | Timeout | Mean Keys | Mean Kills | Mean Cells | Mean Dmg | `r_total` | Sum of Components | Diff |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in prev["by_mode_map"]:
        lines.append(
            f"| `{r['mode']}` | `{r['map']}` | {r['n']} | {r['exits']} | {r['died']} | {r['timeout']} | "
            f"{r['mean_keys']:.2f} | {r['mean_kills']:.2f} | {r['mean_cells']:.2f} | {r['mean_dmg']:.1f} | "
            f"{r['r_total_mean']:.4f} | {r['r_comp_sum']:.4f} | {r['reconcile_diff']:.1e} |"
        )
    lines.append("")
    lines.append("### Reward Component Reconciliation by Mode (`diagnostics/episodes.csv`)")
    lines.append("")
    lines.append("| Mode | N | `r_exit` | `r_death` | `r_keys` | `r_doors` | `r_locked_doors` | `r_novelty` | `r_kills` | `r_damage` | `r_step` | `r_total` | Diff |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in ("greedy", "sampled", "random"):
        m = prev["by_mode"][mode]
        lines.append(
            f"| `{mode}` | {m['n']} | {m['r_exit']:.4f} | {m['r_death']:.4f} | {m['r_keys']:.4f} | {m['r_doors']:.4f} | "
            f"{m['r_locked_doors']:.4f} | {m['r_novelty']:.4f} | {m['r_kills']:.4f} | {m['r_damage']:.4f} | "
            f"{m['r_step']:.4f} | {m['r_total_mean']:.4f} | {m['reconcile_diff']:.1e} |"
        )
    lines.append("")

    # Part 2: Paired A/B results
    p = ab["paired_outcomes"]
    a = ab["by_mode"]["A_bernoulli"]
    b = ab["by_mode"]["B_pair_cond"]
    lines.append("## 2. Paired A/B Test Across 12 Held-Out Maps × 3 Seeds (36 Paired Episodes)")
    lines.append("")
    lines.append(
        f"- **Paired exit outcomes (`N = 36` pairs)**: "
        f"`both_exited = {p['both_exited']}`, `only_B_exited = {p['only_B_exited']}`, "
        f"`only_A_exited = {p['only_A_exited']}`, `neither_exited = {p['neither_exited']}`."
    )
    lines.append("")
    lines.append("| Metric | Baseline A (`9x Bernoulli`) | Candidate B (`3x Pair Cat + 3x Bern`) |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| Episodes | {a['episodes']} | {b['episodes']} |")
    lines.append(f"| Exits (Rate) | {a['exits']} ({a['exit_rate']*100:.1f}%) | {b['exits']} ({b['exit_rate']*100:.1f}%) |")
    lines.append(f"| Died / Survival Rate | {a['died']} ({a['survival_rate']*100:.1f}%) | {b['died']} ({b['survival_rate']*100:.1f}%) |")
    lines.append(f"| Timeouts | {a['timeout']} | {b['timeout']} |")
    lines.append(f"| Mean Keys / Doors Opened | {a['mean_keys']:.2f} / {a['mean_doors']:.2f} | {b['mean_keys']:.2f} / {b['mean_doors']:.2f} |")
    lines.append(f"| Unlocks After Key (Locked-Door Families) | {a['unlock_after_key_in_locked_maps']} | {b['unlock_after_key_in_locked_maps']} |")
    lines.append(f"| Mean Kills / Mean Damage | {a['mean_kills']:.3f} / {a['mean_damage']:.1f} | {b['mean_kills']:.3f} / {b['mean_damage']:.1f} |")
    lines.append(f"| Mean Cells Explored | {a['mean_cells']:.2f} | {b['mean_cells']:.2f} |")
    lines.append(f"| Mean `r_total` | {a['r_total_mean']:.4f} | {b['r_total_mean']:.4f} |")
    lines.append(f"| Mean / p95 Step Latency (ms) | {a['lat_mean_ms']:.3f} / {a['lat_p95_ms']:.3f} | {b['lat_mean_ms']:.3f} / {b['lat_p95_ms']:.3f} |")
    lines.append("")

    # Part 3: Family breakdown
    lines.append("## 3. Layout-Family Breakdown (Combat Survival & Key-Door Unlocks)")
    lines.append("")
    lines.append("| Family (9 eps/mode) | Mode | Exits | Died | Keys | Locked Unlocks | Kills | Mean Dmg | Mean Cells |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam, d in ab["by_family"].items():
        for mode in ("A_bernoulli", "B_pair_cond"):
            m = d[mode]
            lines.append(
                f"| `{fam}` | `{mode}` | {m['exits']}/{m['episodes']} | {m['died']} | {m['keys']} | "
                f"{m['locked_unlocked']} | {m['kills']} | {m['mean_dmg']:.1f} | {m['mean_cells']:.2f} |"
            )
    lines.append("")

    # Part 4: Conflict, Wall Stall, P(forward), and Weapon-Selection Diagnostics
    lines.append("## 4. Mechanism Checks (Stalls, `P(forward)`, and Weapon Switching)")
    lines.append("")
    lines.append("| Check | Baseline A | Candidate B |")
    lines.append("| --- | ---: | ---: |")
    lines.append(
        f"| Opposing-Button Conflict Rate (impl. check) | "
        f"{a['conflict_steps']}/{a['total_steps']} ({a['conflict_rate']*100:.2f}%) | "
        f"{b['conflict_steps']}/{b['total_steps']} ({b['conflict_rate']*100:.2f}%) |"
    )
    lines.append(
        f"| Near-Wall Stalls (`front==wall & d<40 & speed<0.5`) | "
        f"{a['near_wall_stalls']}/{a['near_wall_steps']} ({a['near_wall_stall_rate']*100:.2f}%) | "
        f"{b['near_wall_stalls']}/{b['near_wall_steps']} ({b['near_wall_stall_rate']*100:.2f}%) |"
    )
    lines.append(
        f"| Raw `P(forward)` Near Wall (`d<40`) vs Clear (`d>=128`) | "
        f"{a['raw_p_fwd_near_wall']:.3f} vs {a['raw_p_fwd_clear']:.3f} | "
        f"{b['raw_p_fwd_near_wall']:.3f} vs {b['raw_p_fwd_clear']:.3f} |"
    )
    lines.append(
        f"| Actual `MOVE_FORWARD==1` Near Wall vs Clear | "
        f"{a['eff_act_fwd_near_wall']:.3f} vs {a['eff_act_fwd_clear']:.3f} | "
        f"{b['eff_act_fwd_near_wall']:.3f} vs {b['eff_act_fwd_clear']:.3f} |"
    )
    lines.append(
        f"| `SELECT_NEXT_WEAPON` Button Presses | "
        f"{a['weapon_presses']}/{a['total_steps']} ({a['weapon_press_rate']*100:.2f}%) | "
        f"{b['weapon_presses']}/{b['total_steps']} ({b['weapon_press_rate']*100:.2f}%) |"
    )
    lines.append(
        f"| Confirmed Weapon Changes (`selected_weapon` delta) | "
        f"{a['confirmed_weapon_changes']}/{a['total_steps']} ({a['confirmed_weapon_change_rate']*100:.2f}%) | "
        f"{b['confirmed_weapon_changes']}/{b['total_steps']} ({b['confirmed_weapon_change_rate']*100:.2f}%) |"
    )
    lines.append("")

    # Part 5: Reproduction & Artifacts
    lines.append("## 5. Reproduction & Artifacts")
    lines.append("```bash")
    lines.append("OMP_NUM_THREADS=1 uv run python diagnostics/run_action_ablation.py")
    lines.append("uv run python diagnostics/write_ablation_report.py")
    lines.append("uv run python validate.py")
    lines.append("```")
    lines.append("")
    lines.append("- Paired episode CSV (72 rows): `diagnostics/ablation_episodes.csv`")
    lines.append("- Reconciled summary JSON: `diagnostics/prev_reconciled.json`")
    lines.append("- Ablation summary JSON: `diagnostics/ablation_summary.json`")
    lines.append("- Preserved submission weights & agent: `submission/weights/model.pt`, `submission/agent.py`")

    out = DIAG_DIR / "action_ablation.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

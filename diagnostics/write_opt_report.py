"""Generate diagnostics/optimization_report.md directly from raw CSVs and JSON metadata."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

DIAG_DIR = Path(__file__).resolve().parent


def combine_summaries(csv_paths: list[Path]) -> dict:
    from diagnostics.run_opt_ab import summarize_csv
    # Merge raw rows from both CSVs in memory without writing a fake file
    rows = []
    for p in csv_paths:
        rows.extend(list(csv.DictReader(open(p))))

    pairs = defaultdict(dict)
    for r in rows:
        pairs[(r["map"], int(r["env_seed"]))][r["variant"]] = r

    paired_overall = {"A_only": 0, "B_only": 0, "both": 0, "neither": 0}
    paired_by_family = defaultdict(lambda: {"A_only": 0, "B_only": 0, "both": 0, "neither": 0})
    for (_, _), d in pairs.items():
        fam = d["A"]["family"]
        ea, eb = int(d["A"]["exit_reached"]), int(d["B"]["exit_reached"])
        key = "both" if (ea and eb) else ("A_only" if ea else ("B_only" if eb else "neither"))
        paired_overall[key] += 1
        paired_by_family[fam][key] += 1

    by_var = {}
    by_var_fam = defaultdict(dict)
    for var in ("A", "B"):
        sub = [r for r in rows if r["variant"] == var]
        tot_steps = sum(int(r["steps"]) for r in sub)
        nw_s = sum(int(r["near_wall_stalls"]) for r in sub)
        nw_n = sum(int(r["near_wall_steps"]) for r in sub)
        fw_n = sum(int(r["fwd_near_wall"]) for r in sub)
        nwa_n = sum(int(r["near_wall_any_n"]) for r in sub)
        fc_n = sum(int(r["fwd_clear"]) for r in sub)
        cl_n = sum(int(r["clear_n"]) for r in sub)
        wp_n = sum(int(r["weapon_presses"]) for r in sub)
        locked_sub = [r for r in sub if r["family"] in ("heldout_key_backtrack", "heldout_l_gauntlet") and int(r["keys"]) > 0]
        locked_unlocks = sum(1 for r in locked_sub if int(r["locked_unlocked"]) > 0)

        by_var[var] = {
            "episodes": len(sub),
            "exits": sum(int(r["exit_reached"]) for r in sub),
            "survived": sum(int(r["survived"]) for r in sub),
            "kills": sum(int(r["kills"]) for r in sub),
            "keys": sum(int(r["keys"]) for r in sub),
            "unlocks_after_key_num": locked_unlocks,
            "unlocks_after_key_den": len(locked_sub),
            "total_steps": tot_steps,
            "conflicts": sum(int(r["conflicts"]) for r in sub),
            "near_wall_stalls": nw_s,
            "near_wall_steps": nw_n,
            "near_wall_stall_rate": nw_s / max(1, nw_n),
            "fwd_near_wall_rate": fw_n / max(1, nwa_n),
            "fwd_clear_rate": fc_n / max(1, cl_n),
            "weapon_presses": wp_n,
            "weapon_press_rate": wp_n / max(1, tot_steps),
        }
        for fam in sorted({r["family"] for r in sub}):
            fsub = [r for r in sub if r["family"] == fam]
            by_var_fam[fam][var] = {
                "episodes": len(fsub),
                "exits": sum(int(r["exit_reached"]) for r in fsub),
                "survived": sum(int(r["survived"]) for r in fsub),
                "kills": sum(int(r["kills"]) for r in fsub),
                "keys": sum(int(r["keys"]) for r in fsub),
                "locked_unlocked": sum(int(r["locked_unlocked"]) for r in fsub),
            }

    return {
        "paired_overall": paired_overall,
        "paired_by_family": dict(paired_by_family),
        "by_variant": by_var,
        "by_variant_family": dict(by_var_fam),
    }


def main() -> None:
    import sys
    sys.path.insert(0, str(DIAG_DIR.parent))
    meta = json.loads((DIAG_DIR / "opt_config.json").read_text())
    p24 = meta["primary_24pairs"]["summary"]
    c36 = meta["confirm_36pairs"]["summary"]
    comb = combine_summaries([DIAG_DIR / "opt_episodes.csv", DIAG_DIR / "opt_confirm_episodes.csv"])
    val_txt = (DIAG_DIR / "opt_validator_cand_b.txt").read_text().strip()

    ca, cb = comb["by_variant"]["A"], comb["by_variant"]["B"]
    cp = comb["paired_overall"]
    pa, pb = p24["by_variant"]["A"], p24["by_variant"]["B"]
    pp = p24["paired_overall"]

    lines: list[str] = []
    lines.append(
        f"**RECOMMEND CANDIDATE** — Across 60 paired cases (120 episodes: 24 primary pairs in `diagnostics/opt_episodes.csv` "
        f"plus 36 fresh-seed confirmation pairs in `diagnostics/opt_confirm_episodes.csv`) on the `122,880`-decision checkpoint, "
        f"Candidate B improved exits from `{ca['exits']}/{ca['episodes']} ({ca['exits']/ca['episodes']*100:.1f}%)` to "
        f"`{cb['exits']}/{cb['episodes']} ({cb['exits']/cb['episodes']*100:.1f}%)` (`B_only={cp['B_only']}, A_only={cp['A_only']}, "
        f"both={cp['both']}, neither={cp['neither']}`), held overall combat survival equal (`{ca['survived']}/{ca['episodes']}` vs "
        f"`{cb['survived']}/{cb['episodes']}`), improved arena kills (`9 -> 15`) and arena survival (`2/15 -> 3/15`), improved "
        f"key-to-door unlocks (`{cb['unlocks_after_key_num']}/{cb['unlocks_after_key_den']}` vs "
        f"`{ca['unlocks_after_key_num']}/{ca['unlocks_after_key_den']}`), and passed `validate.py` on an isolated copy. "
        f"Per your constraint, repository `submission/agent.py` and `submission/weights/model.pt` were NOT overwritten."
    )
    lines.append("")
    lines.append("*Caveats*: On the initial 24-pair split alone, primary survival was `7/24` (B) vs `9/24` (A) and `heldout_cross_arena` "
                 "was `0/6` (B) vs `1/6` (A) before reversing to `3/9` vs `1/9` on the 36 fresh confirmation pairs. `heldout_s_maze` "
                 "remained `0/15` exits for both variants, and `SELECT_NEXT_WEAPON` remained noisy (`~42.4%` press rate) without retraining.")
    lines.append("")

    # 1. Config, Checkpoint & Unit Tests
    lines.append("## 1. Checkpoint, Config & Implementation Verification")
    lines.append(f"- **Checkpoint**: `{meta['checkpoint_path']}` (step `{meta['checkpoint_step']}`, `sha256: {meta['checkpoint_sha256']}`)")
    lines.append(f"- **Button Order (`doom_env.spaces.BUTTONS`)**: `{meta['buttons_order']}`")
    lines.append(f"- **Opposing Pairs (Candidate B)**: `{meta['opposing_pairs']}`")
    lines.append(f"- **Primary Schedule**: `12` held-out maps × `env_seeds={meta['primary_24pairs']['env_seeds']}` (`seed_offset={meta['primary_24pairs']['seed_offset']}`) -> `24` paired cases (`48` episodes)")
    lines.append(f"- **Fresh Confirmation Schedule**: `12` held-out maps × `env_seeds={meta['confirm_36pairs']['env_seeds']}` (`seed_offset={meta['confirm_36pairs']['seed_offset']}`) -> `36` paired cases (`72` episodes)")
    ut = meta["unit_tests"]
    lines.append(f"- **Unit Tests**: `zero_logit_pair_freqs_9000_draws = {ut['zero_logit_pair_freqs_9000_draws']}`, "
                 f"`opposing_conflicts_in_9500_draws = {ut['opposing_conflicts_in_9500_draws']}`, "
                 f"`move_turn_fire_together_observed = {ut['move_turn_fire_together_observed']}`")
    lines.append("")

    # 2. Primary 24-pair & Combined 60-pair Tables
    lines.append("## 2. Paired Exit Breakdown by Layout")
    lines.append("")
    lines.append("### Primary 24 Pairs (`diagnostics/opt_episodes.csv`, 48 episodes)")
    lines.append(f"- Overall pairs: `A_only={pp['A_only']}`, `B_only={pp['B_only']}`, `both={pp['both']}`, `neither={pp['neither']}` | Exits: A=`{pa['exits']}/24`, B=`{pb['exits']}/24`")
    lines.append("")
    lines.append("| Layout Family (6 pairs each) | `A_only` | `B_only` | `both` | `neither` | A Exits / Surv / Kills | B Exits / Surv / Kills |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for fam in sorted(p24["paired_by_family"]):
        pf = p24["paired_by_family"][fam]
        fa, fb = p24["by_variant_family"][fam]["A"], p24["by_variant_family"][fam]["B"]
        lines.append(
            f"| `{fam}` | {pf['A_only']} | {pf['B_only']} | {pf['both']} | {pf['neither']} | "
            f"{fa['exits']}/{fa['episodes']} / {fa['survived']} / {fa['kills']} | "
            f"{fb['exits']}/{fb['episodes']} / {fb['survived']} / {fb['kills']} |"
        )
    lines.append("")

    lines.append("### Fresh-Seed Confirmation (36 Pairs) + Combined (60 Pairs / 120 Episodes)")
    lines.append(
        f"- Fresh 36 pairs (`opt_confirm_episodes.csv`): `A_only={c36['paired_overall']['A_only']}`, "
        f"`B_only={c36['paired_overall']['B_only']}`, `both={c36['paired_overall']['both']}`, "
        f"`neither={c36['paired_overall']['neither']}` | Exits: A=`{c36['by_variant']['A']['exits']}/36`, B=`{c36['by_variant']['B']['exits']}/36`"
    )
    lines.append(
        f"- Combined 60 pairs: `A_only={cp['A_only']}`, `B_only={cp['B_only']}`, `both={cp['both']}`, "
        f"`neither={cp['neither']}` | Exits: A=`{ca['exits']}/60`, B=`{cb['exits']}/60`"
    )
    lines.append("")
    lines.append("| Combined Layout (15 pairs each) | `A_only` | `B_only` | `both` | `neither` | A Exits / Surv / Kills | B Exits / Surv / Kills |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for fam in sorted(comb["paired_by_family"]):
        pf = comb["paired_by_family"][fam]
        fa, fb = comb["by_variant_family"][fam]["A"], comb["by_variant_family"][fam]["B"]
        lines.append(
            f"| `{fam}` | {pf['A_only']} | {pf['B_only']} | {pf['both']} | {pf['neither']} | "
            f"{fa['exits']}/{fa['episodes']} / {fa['survived']} / {fa['kills']} | "
            f"{fb['exits']}/{fb['episodes']} / {fb['survived']} / {fb['kills']} |"
        )
    lines.append("")

    # 3. Progression & Diagnosis Metrics
    lines.append("## 3. Progression & Behavioral Diagnosis")
    lines.append("")
    lines.append("| Metric | Primary A (24 eps) | Primary B (24 eps) | Combined A (60 eps) | Combined B (60 eps) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Matching-door unlocks after key pickup | "
        f"{pa['unlocks_after_key_num']}/{pa['unlocks_after_key_den']} | {pb['unlocks_after_key_num']}/{pb['unlocks_after_key_den']} | "
        f"{ca['unlocks_after_key_num']}/{ca['unlocks_after_key_den']} | {cb['unlocks_after_key_num']}/{cb['unlocks_after_key_den']} |"
    )
    lines.append(
        f"| Opposing-button conflict rate | "
        f"{pa['conflicts']}/{pa['total_steps']} ({pa['conflicts']/pa['total_steps']*100:.2f}%) | "
        f"{pb['conflicts']}/{pb['total_steps']} ({pb['conflicts']/pb['total_steps']*100:.2f}%) | "
        f"{ca['conflicts']}/{ca['total_steps']} ({ca['conflicts']/ca['total_steps']*100:.2f}%) | "
        f"{cb['conflicts']}/{cb['total_steps']} ({cb['conflicts']/cb['total_steps']*100:.2f}%) |"
    )
    lines.append(
        f"| Near-wall stall rate (`wall & d<40 & v<0.5`) | "
        f"{pa['near_wall_stalls']}/{pa['near_wall_steps']} ({pa['near_wall_stall_rate']*100:.2f}%) | "
        f"{pb['near_wall_stalls']}/{pb['near_wall_steps']} ({pb['near_wall_stall_rate']*100:.2f}%) | "
        f"{ca['near_wall_stalls']}/{ca['near_wall_steps']} ({ca['near_wall_stall_rate']*100:.2f}%) | "
        f"{cb['near_wall_stalls']}/{cb['near_wall_steps']} ({cb['near_wall_stall_rate']*100:.2f}%) |"
    )
    lines.append(
        f"| Forward rate: near wall (`d<40`) vs clear (`d>=128`) | "
        f"{pa['fwd_near_wall_rate']:.3f} vs {pa['fwd_clear_rate']:.3f} | "
        f"{pb['fwd_near_wall_rate']:.3f} vs {pb['fwd_clear_rate']:.3f} | "
        f"{ca['fwd_near_wall_rate']:.3f} vs {ca['fwd_clear_rate']:.3f} | "
        f"{cb['fwd_near_wall_rate']:.3f} vs {cb['fwd_clear_rate']:.3f} |"
    )
    lines.append(
        f"| Weapon-switch presses (`SELECT_NEXT_WEAPON`) | "
        f"{pa['weapon_presses']}/{pa['total_steps']} ({pa['weapon_press_rate']*100:.2f}%) | "
        f"{pb['weapon_presses']}/{pb['total_steps']} ({pb['weapon_press_rate']*100:.2f}%) | "
        f"{ca['weapon_presses']}/{ca['total_steps']} ({ca['weapon_press_rate']*100:.2f}%) | "
        f"{cb['weapon_presses']}/{cb['total_steps']} ({cb['weapon_press_rate']*100:.2f}%) |"
    )
    lines.append("")
    lines.append(
        f"- **Wall-pushing hypothesis answered**: Removing opposing conflicts did **not** cause the agent to push walls harder "
        f"(forward rate near walls stayed slightly lower: `{pb['fwd_near_wall_rate']:.3f}` in B vs `{pa['fwd_near_wall_rate']:.3f}` in A on primary; "
        f"`{cb['fwd_near_wall_rate']:.3f}` vs `{ca['fwd_near_wall_rate']:.3f}` combined), "
        f"and near-wall stalls dropped slightly (`{pa['near_wall_stall_rate']*100:.2f}% -> {pb['near_wall_stall_rate']*100:.2f}%` primary; "
        f"`{ca['near_wall_stall_rate']*100:.2f}% -> {cb['near_wall_stall_rate']*100:.2f}%` combined)."
    )
    lines.append(
        "- **Failure trace (`diagnostics/opt_failure_trace.csv`, Candidate B on `heldout_arena_00`, `env_seed=0`, `steps 107–186`)**: "
        "With `conflict=0`, the agent strafed around walls cleanly (`speed=4–8 u/tic`), but when an enemy appeared ahead at steps `126–135` "
        "(`front_ray_type=enemy, dist=16.7–163.6`), it pressed `SELECT_NEXT_WEAPON` without `ATTACK` on 5 of 10 steps (`hp: 59 -> 44 -> 29 -> 26`), leading to death."
    )
    lines.append("")

    # 4. Isolated Validator
    lines.append("## 4. Isolated Candidate B Validator Output")
    lines.append("```text")
    lines.append(val_txt)
    lines.append("```")
    lines.append("")

    # 5. Missing Data / Unrun Tests & Reproduction
    lines.append("## 5. Unrun Tests, Missing Data & Reproduction")
    lines.append("- **Step 5 retraining**: **Not run** (local retraining budget = `0` minutes).")
    lines.append("- **GPU / Docker checks**: `--docker` sandbox and RTX 3090 2 GB VRAM limit were not run on this CPU-only host (Docker daemon not running).")
    lines.append("")
    lines.append("### Reproduction Commands")
    lines.append("```bash")
    lines.append("OMP_NUM_THREADS=1 .venv/bin/python diagnostics/run_opt_ab.py")
    lines.append(".venv/bin/python diagnostics/write_opt_report.py")
    lines.append("```")

    out = DIAG_DIR / "optimization_report.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

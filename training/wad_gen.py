"""Procedural UDMF WAD generator for DoomEnv training and held-out evaluation.

Generates valid UDMF (namespace = "zdoom") PWADs from 2D grid layouts, split by
distinct layout families (not just random seeds) to test generalization.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from doom_env.wad import Lump, write_wad

CELL = 64.0

# Thing DoomEdNums
THINGS = {
    "P": 1,     # Player 1 start
    "z": 3004,  # Zombieman
    "s": 9,     # ShotgunGuy
    "i": 3001,  # Imp
    "h": 2011,  # Stimpack
    "H": 2012,  # Medikit
    "a": 2018,  # GreenArmor
    "c": 2007,  # Clip
    "g": 2001,  # Shotgun
    "r": 13,    # RedCard
    "b": 5,     # BlueCard
    "y": 6,     # YellowCard
}

DOOR_LOCKS = {
    "D": None,  # normal door (special 12)
    "R": 129,   # Any red key (special 13, arg3=129)
    "B": 130,   # Any blue key (special 13, arg3=130)
    "Y": 131,   # Any yellow key (special 13, arg3=131)
}


@dataclass
class MapSpec:
    name: str
    family: str
    split: str  # "train" or "heldout"
    grid: list[str]
    player_angle: int = 0
    episode_ticks: int = 2100


def grid_to_udmf(grid: list[str], player_angle: int = 0) -> str:
    """Convert a 2D ASCII grid into a valid UDMF TEXTMAP string."""
    h = len(grid)
    w = max(len(row) for row in grid)
    g = [row.ljust(w, "#") for row in grid]

    # Assign sector IDs: 0 = main floor, 1..K = individual doors / exits
    sec_grid = [[-1] * w for _ in range(h)]
    sectors: list[dict] = [
        {"floor": "FLOOR0_1", "ceil": "CEIL1_1", "hf": 0, "hc": 128, "light": 192}
    ]
    things: list[tuple[float, float, int, int]] = []

    for r in range(h):
        for c in range(w):
            ch = g[r][c]
            if ch == "#":
                continue
            cx = (c + 0.5) * CELL
            cy = (h - 1 - r + 0.5) * CELL
            if ch in DOOR_LOCKS:
                sid = len(sectors)
                sectors.append({"floor": "FLAT5_4", "ceil": "CEIL1_1", "hf": 0, "hc": 0, "light": 192})
                sec_grid[r][c] = sid
            elif ch == "E":
                sid = len(sectors)
                sectors.append({"floor": "GATE3", "ceil": "CEIL1_1", "hf": 0, "hc": 128, "light": 208})
                sec_grid[r][c] = sid
            else:
                sec_grid[r][c] = 0
                if ch in THINGS:
                    ang = player_angle if ch == "P" else 180
                    things.append((cx, cy, ang, THINGS[ch]))

    # Vertex deduplication
    v_map: dict[tuple[int, int], int] = {}
    vertices: list[tuple[float, float]] = []

    def get_v(gx: int, gy: int) -> int:
        key = (gx, gy)
        if key not in v_map:
            v_map[key] = len(vertices)
            vertices.append((gx * CELL, gy * CELL))
        return v_map[key]

    sidedefs: list[dict] = []
    linedefs: list[dict] = []

    def add_side(sec: int, top: str = "-", mid: str = "STARTAN2", bot: str = "-") -> int:
        idx = len(sidedefs)
        sidedefs.append({"sector": sec, "top": top, "mid": mid, "bot": bot})
        return idx

    def emit_edge(gx1: int, gy1: int, gx2: int, gy2: int, s_right: int, s_left: int, ch_right: str, ch_left: str) -> None:
        if s_right == s_left:
            return
        if s_right < 0:
            # Flip so front (right) is the valid sector
            gx1, gy1, gx2, gy2 = gx2, gy2, gx1, gy1
            s_right, s_left = s_left, s_right
            ch_right, ch_left = ch_left, ch_right

        v1 = get_v(gx1, gy1)
        v2 = get_v(gx2, gy2)

        if s_left < 0:
            # One-sided solid wall
            tex = "DOORTRAK" if ch_right in DOOR_LOCKS else ("GRAY1" if ch_right == "E" else "STARTAN2")
            sf = add_side(s_right, "-", tex, "-")
            linedefs.append({"v1": v1, "v2": v2, "sf": sf, "sb": -1, "blocking": True})
            return

        # Two-sided line: ensure door/exit is on the back side so special triggers work cleanly
        if ch_right in DOOR_LOCKS or ch_right == "E":
            v1, v2 = v2, v1
            s_right, s_left = s_left, s_right
            ch_right, ch_left = ch_left, ch_right

        if ch_left in DOOR_LOCKS:
            lock = DOOR_LOCKS[ch_left]
            door_tex = "BIGDOOR2" if lock is None else {129: "DOORRED", 130: "DOORBLU", 131: "DOORYEL"}[lock]
            sf = add_side(s_right, door_tex, "-", "-")
            sb = add_side(s_left, "-", "-", "-")
            if lock is None:
                linedefs.append({
                    "v1": v1, "v2": v2, "sf": sf, "sb": sb, "twosided": True,
                    "special": 12, "arg0": 0, "arg1": 16, "arg2": 150,
                    "playeruse": True, "monsteruse": True, "repeatspecial": True,
                })
            else:
                linedefs.append({
                    "v1": v1, "v2": v2, "sf": sf, "sb": sb, "twosided": True,
                    "special": 13, "arg0": 0, "arg1": 16, "arg2": 0, "arg3": lock,
                    "playeruse": True, "monsteruse": False, "repeatspecial": True,
                })
        elif ch_left == "E":
            sf = add_side(s_right, "-", "-", "-")
            sb = add_side(s_left, "-", "-", "-")
            linedefs.append({
                "v1": v1, "v2": v2, "sf": sf, "sb": sb, "twosided": True,
                "special": 243, "playercross": True,
            })
        else:
            sf = add_side(s_right, "-", "-", "-")
            sb = add_side(s_left, "-", "-", "-")
            linedefs.append({"v1": v1, "v2": v2, "sf": sf, "sb": sb, "twosided": True})

    # Horizontal edges (between row r-1 and row r, at grid y = h - r)
    for r in range(h + 1):
        gy = h - r
        for c in range(w):
            s_up = sec_grid[r - 1][c] if r > 0 else -1
            ch_up = g[r - 1][c] if r > 0 else "#"
            s_dn = sec_grid[r][c] if r < h else -1
            ch_dn = g[r][c] if r < h else "#"
            # Going East (c -> c+1): right side is South (s_dn), left side is North (s_up)
            emit_edge(c, gy, c + 1, gy, s_dn, s_up, ch_dn, ch_up)

    # Vertical edges (between col c-1 and col c, at grid x = c)
    for c in range(w + 1):
        for r in range(h):
            gy_bot = h - 1 - r
            gy_top = h - r
            s_lt = sec_grid[r][c - 1] if c > 0 else -1
            ch_lt = g[r][c - 1] if c > 0 else "#"
            s_rt = sec_grid[r][c] if c < w else -1
            ch_rt = g[r][c] if c < w else "#"
            # Going North (gy_bot -> gy_top): right side is East (s_rt), left side is West (s_lt)
            emit_edge(c, gy_bot, c, gy_top, s_rt, s_lt, ch_rt, ch_lt)

    lines = ['namespace = "zdoom";']
    for x, y in vertices:
        lines.append(f"vertex {{ x = {x:.1f}; y = {y:.1f}; }}")
    for s in sectors:
        lines.append(
            f'sector {{ texturefloor = "{s["floor"]}"; textureceiling = "{s["ceil"]}"; '
            f'heightfloor = {s["hf"]}; heightceiling = {s["hc"]}; lightlevel = {s["light"]}; }}'
        )
    for sd in sidedefs:
        lines.append(
            f'sidedef {{ sector = {sd["sector"]}; texturetop = "{sd["top"]}"; '
            f'texturemiddle = "{sd["mid"]}"; texturebottom = "{sd["bot"]}"; }}'
        )
    for ld in linedefs:
        parts = [f"v1 = {ld['v1']}; v2 = {ld['v2']}; sidefront = {ld['sf']};"]
        if ld["sb"] >= 0:
            parts.append(f"sideback = {ld['sb']};")
        for flag in ("blocking", "twosided", "playeruse", "monsteruse", "playercross", "repeatspecial"):
            if ld.get(flag):
                parts.append(f"{flag} = true;")
        if ld.get("blocking"):
            parts.append("dontpegbottom = true;")
        if "special" in ld:
            parts.append(f"special = {ld['special']};")
            for k in ("arg0", "arg1", "arg2", "arg3"):
                if k in ld:
                    parts.append(f"{k} = {ld[k]};")
        lines.append("linedef { " + " ".join(parts) + " }")
    for x, y, ang, tid in things:
        lines.append(
            f"thing {{ x = {x:.1f}; y = {y:.1f}; angle = {ang}; type = {tid}; "
            "skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }"
        )
    return "\n".join(lines) + "\n"


def write_map_wad(path: Path, spec: MapSpec) -> None:
    textmap = grid_to_udmf(spec.grid, player_angle=spec.player_angle).encode("ascii")
    write_wad(path, [Lump("MAP01", b""), Lump("TEXTMAP", textmap), Lump("ENDMAP", b"")])


# --------------------------------------------------------------------------- Layout families

def _arena_combat(rng: random.Random, idx: int) -> MapSpec:
    """Train Family 1: Pillared arena with enemies, pickups, and door to exit."""
    w, h = rng.randint(9, 11), rng.randint(7, 9)
    g = [["#" if (r == 0 or r == h - 1 or c == 0 or c == w - 1) else "." for c in range(w)] for r in range(h)]
    # Add 1-2 interior pillars
    g[h // 2][w // 2] = "#"
    if w >= 10:
        g[h // 2 - 1][w // 2 - 2] = "#"
    g[h // 2][1] = "P"
    # Door + Exit on right wall
    er = rng.randint(1, h - 2)
    g[er][w - 2] = "D"
    g[er][w - 1] = "E"
    # Enemies & pickups
    placed = {(h // 2, 1), (er, w - 2), (er, w - 1)}
    for ch in rng.choices(["z", "z", "s", "i"], k=rng.randint(2, 4)) + ["h", "c"]:
        for _ in range(20):
            r, c = rng.randint(1, h - 2), rng.randint(3, w - 3)
            if g[r][c] == "." and (r, c) not in placed:
                g[r][c] = ch
                placed.add((r, c))
                break
    return MapSpec(f"train_arena_{idx:02d}", "arena_combat", "train", ["".join(r) for r in g], player_angle=0, episode_ticks=2100)


def _corridor_branch(rng: random.Random, idx: int) -> MapSpec:
    """Train Family 2: Multi-room corridor with dead-end rooms and normal doors."""
    # 13x9 layout with top/bottom side rooms and a door to exit
    g = [list(row) for row in [
        "#############",
        "#...#...#...#",
        "#.h.#.z.#.a.#",
        "##D###.###D##",
        "#P..........#",
        "##.###D###.##",
        "#...#...#...#",
        "#...#...#..E#",
        "#############",
    ]]
    # Randomly block one dead-end or swap exit between bottom-right and top-right
    if rng.random() < 0.5:
        g[7][11] = "."
        g[1][11] = "E"
    if rng.random() < 0.5:
        g[4][7] = "z"
    return MapSpec(f"train_branch_{idx:02d}", "corridor_branch", "train", ["".join(r) for r in g], player_angle=0, episode_ticks=2100)


def _key_door_t_junction(rng: random.Random, idx: int) -> MapSpec:
    """Train Family 3: T-junction where key is in one arm and locked door+exit in the other."""
    key_ch, door_ch = rng.choice([("r", "R"), ("b", "B"), ("y", "Y")])
    key_top = rng.random() < 0.5
    g = [list(row) for row in [
        "###########",
        "#.........#",
        "#.........#",
        "####...####",
        "#P........#",
        "####...####",
        "#.........#",
        "#.........#",
        "###########",
    ]]
    if key_top:
        g[1][5] = key_ch
        g[1][2] = "h"
        g[6][5] = door_ch
        g[7][5] = "E"
        g[7][4] = "#"
        g[7][6] = "#"
    else:
        g[7][5] = key_ch
        g[7][2] = "h"
        g[2][5] = door_ch
        g[1][5] = "E"
        g[1][4] = "#"
        g[1][6] = "#"
    if rng.random() < 0.6:
        g[4][8] = "z"
    return MapSpec(f"train_key_t_{idx:02d}", "key_door_t", "train", ["".join(r) for r in g], player_angle=0, episode_ticks=2400)


def _gauntlet_loop(rng: random.Random, idx: int) -> MapSpec:
    """Train Family 4: Combined combat + normal door + key + locked door + exit."""
    key_ch, door_ch = rng.choice([("r", "R"), ("b", "B")])
    g = [list(row) for row in [
        "###############",
        "#P..h.#...#...#",
        "#.....D.z.#.E.#",
        "#..z..#...#.R.#",
        "###.###...#...#",
        "#...#.........#",
        "#.....z..c....#",
        "###############",
    ]]
    g[3][12] = door_ch
    g[6][2] = key_ch
    if rng.random() < 0.5:
        g[5][12] = "s"
    return MapSpec(f"train_gauntlet_{idx:02d}", "gauntlet_loop", "train", ["".join(r) for r in g], player_angle=0, episode_ticks=2800)


# --- Held-out families (distinct topologies from train!) ---

def _heldout_arena(rng: random.Random, idx: int) -> MapSpec:
    """Held-out Family 1: Cross-shaped combat room with exit at North."""
    g = [list(row) for row in [
        "####.#E#.####",
        "#...#...#...#",
        "#.h...z...c.#",
        "#...#...#...#",
        "#.z...P...s.#",
        "#...#...#...#",
        "#.....a.....#",
        "#############",
    ]]
    if rng.random() < 0.5:
        g[4][6] = "."
        g[6][6] = "P"
    return MapSpec(f"heldout_arena_{idx:02d}", "heldout_cross_arena", "heldout", ["".join(r) for r in g], player_angle=90, episode_ticks=2100)


def _heldout_branch_maze(rng: random.Random, idx: int) -> MapSpec:
    """Held-out Family 2: S-bend multi-room maze with doors and dead-ends."""
    g = [list(row) for row in [
        "###############",
        "#P..#...#....E#",
        "#...D.z.#.D.###",
        "###.#...#.#...#",
        "#...#...D.#.h.#",
        "#.c.D...#.#...#",
        "#...#...#.....#",
        "###############",
    ]]
    if rng.random() < 0.5:
        g[4][3] = "z"
    return MapSpec(f"heldout_maze_{idx:02d}", "heldout_s_maze", "heldout", ["".join(r) for r in g], player_angle=0, episode_ticks=2400)


def _heldout_key_backtrack(rng: random.Random, idx: int) -> MapSpec:
    """Held-out Family 3 (Diagnostic): Player sees locked door ahead BEFORE finding key in side wing."""
    key_ch, door_ch = rng.choice([("r", "R"), ("b", "B"), ("y", "Y")])
    # Player starts at (3, 1) facing East (angle=0).
    # Directly ahead at (3, 5) is the locked door (visible immediately at step 0!).
    # Key is tucked in the West-South or North-West wing, requiring exploration + backtracking.
    g = [list(row) for row in [
        "#############",
        "#.....#.....#",
        "#.....#..h..#",
        "#P....R....E#",
        "#.....#.....#",
        "#.....#..z..#",
        "#.....#######",
        "#...........#",
        "#############",
    ]]
    g[3][6] = door_ch
    if rng.random() < 0.5:
        g[7][11] = key_ch
    else:
        g[1][2] = key_ch
        g[7][11] = "c"
    return MapSpec(f"heldout_backtrack_{idx:02d}", "heldout_key_backtrack", "heldout", ["".join(r) for r in g], player_angle=0, episode_ticks=2400)


def _heldout_gauntlet(rng: random.Random, idx: int) -> MapSpec:
    """Held-out Family 4: L-shaped gauntlet with normal door, enemies, key, locked door, exit."""
    key_ch, door_ch = rng.choice([("r", "R"), ("b", "B")])
    g = [list(row) for row in [
        "###############",
        "#P....D...z...#",
        "#..h..#.......#",
        "#####.#..###.##",
        "#.....#..#....#",
        "#.z......D..E.#",
        "#.....#..#..R.#",
        "#..c..#..###.##",
        "###############",
    ]]
    g[6][12] = door_ch
    g[7][1] = key_ch
    return MapSpec(f"heldout_gauntlet_{idx:02d}", "heldout_l_gauntlet", "heldout", ["".join(r) for r in g], player_angle=0, episode_ticks=2800)


def generate_dataset(out_dir: Path, seed: int = 42) -> list[dict]:
    """Generate train and held-out WADs split by layout family; return manifest entries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    specs: list[MapSpec] = []
    for i in range(6):
        specs.append(_arena_combat(rng, i))
        specs.append(_corridor_branch(rng, i))
        specs.append(_key_door_t_junction(rng, i))
        specs.append(_gauntlet_loop(rng, i))
    for i in range(3):
        specs.append(_heldout_arena(rng, i))
        specs.append(_heldout_branch_maze(rng, i))
        specs.append(_heldout_key_backtrack(rng, i))
        specs.append(_heldout_gauntlet(rng, i))

    manifest = []
    for s in specs:
        wad_path = out_dir / f"{s.name}.wad"
        write_map_wad(wad_path, s)
        manifest.append({
            "name": s.name,
            "family": s.family,
            "split": s.split,
            "wad": str(wad_path),
            "map_name": "MAP01",
            "episode_ticks": s.episode_ticks,
        })
    return manifest


if __name__ == "__main__":
    import json
    manifest = generate_dataset(Path(__file__).resolve().parent / "wads", seed=42)
    (Path(__file__).resolve().parent / "wads" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Generated {len(manifest)} WADs ({sum(1 for m in manifest if m['split']=='train')} train, {sum(1 for m in manifest if m['split']=='heldout')} heldout)")

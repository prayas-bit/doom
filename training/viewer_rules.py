"""Rule-based local viewer agent for training/watch.py (--rules).

Implements:
- Memory: map_graph, explored_cells, keys_held, switches_pressed, failed_attempts,
  last_cleared_room, progress_timer.
- Priority Rules 1-9: Low Health -> Enemies -> Items -> Unexplored Room Areas ->
  Locked Doors (with key) -> Exit -> Unexplored Doors (backtracking allowed) ->
  Switches & Lifts -> Secrets.
- Door Attempt Protocol & Stuck Escalation (30s / 1050 tics).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from doom_env import spaces as S
from doom_env.mapinfo import LOCK_ALL, LOCK_ANY, LOCK_BLUE, LOCK_RED, LOCK_YELLOW, parse_udmf
from doom_env.sensors import _segments_blocked
from doom_env.wad import map_lumps, read_wad

_BTN = {name: i for i, name in enumerate(S.BUTTONS)}
_ENEMY_TYPES = {
    S.ENTITY_TYPES.index("enemy_melee"),
    S.ENTITY_TYPES.index("enemy_hitscan"),
    S.ENTITY_TYPES.index("enemy_projectile"),
}
_HEALTH_TYPE = S.ENTITY_TYPES.index("health")
_ARMOR_TYPE = S.ENTITY_TYPES.index("armor")
_KEY_TYPE = S.ENTITY_TYPES.index("key")
_ITEM_TYPES = {
    S.ENTITY_TYPES.index("key"),
    S.ENTITY_TYPES.index("health"),
    S.ENTITY_TYPES.index("armor"),
    S.ENTITY_TYPES.index("ammo"),
    S.ENTITY_TYPES.index("weapon"),
}

_GRID = 32.0
_DIRS_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KEY_LABELS = ("blue-card", "yellow-card", "red-card", "blue-skull", "yellow-skull", "red-skull")
_STUCK_THRESHOLD_TICS = 30 * 35  # 30 seconds of game time = 1050 tics


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _to_cell(x: float, y: float) -> tuple[int, int]:
    return int(math.floor(x / _GRID)), int(math.floor(y / _GRID))


def _cell_center(cell: tuple[int, int]) -> tuple[float, float]:
    return (cell[0] + 0.5) * _GRID, (cell[1] + 0.5) * _GRID


def _lock_to_kind(lock: int) -> str:
    if lock == LOCK_RED:
        return "locked-red"
    if lock == LOCK_BLUE:
        return "locked-blue"
    if lock == LOCK_YELLOW:
        return "locked-yellow"
    if lock in (LOCK_ANY, LOCK_ALL):
        return "locked-skull"
    return "closed" if lock == 0 else "unknown"


def _lock_color(lock: int) -> str:
    return {LOCK_RED: "red", LOCK_BLUE: "blue", LOCK_YELLOW: "yellow", LOCK_ANY: "any", LOCK_ALL: "all"}.get(
        lock, "unknown"
    )


def _has_key_for_lock(lock: int, keys_held: set[str]) -> bool:
    if lock <= 0:
        return True
    has_red = "red-card" in keys_held or "red-skull" in keys_held
    has_blue = "blue-card" in keys_held or "blue-skull" in keys_held
    has_yellow = "yellow-card" in keys_held or "yellow-skull" in keys_held
    if lock == LOCK_RED:
        return has_red
    if lock == LOCK_BLUE:
        return has_blue
    if lock == LOCK_YELLOW:
        return has_yellow
    if lock == LOCK_ANY:
        return has_red or has_blue or has_yellow
    if lock == LOCK_ALL:
        return has_red and has_blue and has_yellow
    return bool(keys_held)


def _format_action(act: np.ndarray) -> str:
    pressed = [S.BUTTONS[i] for i, v in enumerate(act) if int(v) == 1]
    return "+".join(pressed) if pressed else "WAIT"


@dataclass
class MapEdge:
    edge_id: int
    kind: str  # open, locked-red, locked-blue, locked-yellow, locked-skull, switch-door, walk-over, lift, secret, unknown
    state: str  # unexplored, open, closed, needs:<color>, failed:<reason>
    cx: float
    cy: float
    lock: int = 0
    cells: list[tuple[int, int]] = field(default_factory=list)
    rooms: set[int] = field(default_factory=set)


@dataclass
class MapGraph:
    nodes: dict[int, list[tuple[int, int]]] = field(default_factory=dict)  # room_id -> cells
    edges: dict[int, MapEdge] = field(default_factory=dict)  # edge_id -> MapEdge


@dataclass
class FailedAttempt:
    reason: str
    consecutive: int
    state_sig: tuple[frozenset[str], int, int]


@dataclass
class DoorAttempt:
    edge_id: int
    phase: str = "approach"  # approach, wait_result
    pressed_step: int = 0
    ceil_before: float = 0.0


@dataclass
class RuleTracker:
    map_graph: MapGraph = field(default_factory=MapGraph)
    explored_cells: set[tuple[int, int]] = field(default_factory=set)
    keys_held: set[str] = field(default_factory=set)
    switches_pressed: set[int] = field(default_factory=set)
    failed_attempts: dict[int, FailedAttempt] = field(default_factory=dict)
    last_cleared_room: int | None = None
    progress_timer: int = 0

    # Internal spatial & protocol state
    room_grid: dict[tuple[int, int], int] = field(default_factory=dict)
    door_grid: dict[tuple[int, int], int] = field(default_factory=dict)
    adj_edges: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)
    wall_p1: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    wall_p2: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    exit_cells: list[tuple[int, int]] = field(default_factory=list)
    known_exit: tuple[int, int] | None = None
    dead_ends: list[tuple[int, int]] = field(default_factory=list)
    secrets_checked: set[tuple[int, int]] = field(default_factory=set)

    current_room: int = 0
    prev_kills: int = 0
    prev_tic: int = 0
    prev_pos: tuple[float, float] | None = None
    stuck_steps: int = 0
    door_attempt: DoorAttempt | None = None
    active_target_edge: int | None = None
    escalated_at_tic: int = -10000

    def _state_sig(self) -> tuple[frozenset[str], int, int]:
        return (frozenset(self.keys_held), len(self.switches_pressed), len(self.explored_cells))

    def init_from_env(self, env, priv: dict) -> None:
        px, py = float(priv["x"]), float(priv["y"])
        geo = getattr(env, "_geometry", None)
        mapinfo = getattr(env, "mapinfo", None)
        if geo is None or mapinfo is None:
            return

        floor = geo.floor
        b = np.where(geo.one_sided, geo.sec_a, geo.sec_b)
        step_block = (~geo.one_sided) & (np.abs(floor[geo.sec_a] - floor[b]) > 24.0)
        wall_mask = (geo.one_sided & ~geo.passable_same_sector) | geo.flag_blocking | step_block
        self.wall_p1 = geo.p1[wall_mask].copy()
        self.wall_p2 = geo.p2[wall_mask].copy()

        all_pts = np.concatenate([geo.p1, geo.p2], axis=0) if len(geo.p1) else np.array([[px, py]], np.float64)
        map_xmin, map_ymin = float(all_pts[:, 0].min()) - _GRID, float(all_pts[:, 1].min()) - _GRID
        map_xmax, map_ymax = float(all_pts[:, 0].max()) + _GRID, float(all_pts[:, 1].max()) + _GRID
        if len(self.wall_p1):
            w_xmin = np.minimum(self.wall_p1[:, 0], self.wall_p2[:, 0])
            w_xmax = np.maximum(self.wall_p1[:, 0], self.wall_p2[:, 0])
            w_ymin = np.minimum(self.wall_p1[:, 1], self.wall_p2[:, 1])
            w_ymax = np.maximum(self.wall_p1[:, 1], self.wall_p2[:, 1])

        sec_lines = mapinfo.sector_lines()
        for sid, lock in mapinfo.door_sectors.items():
            segs = sec_lines.get(sid)
            if segs is None or len(segs) == 0:
                continue
            xs = np.concatenate([segs[:, 0], segs[:, 2]])
            ys = np.concatenate([segs[:, 1], segs[:, 3]])
            xmin, xmax = float(xs.min()), float(xs.max())
            ymin, ymax = float(ys.min()), float(ys.max())
            kind = _lock_to_kind(int(lock)) if int(lock) > 0 else "unknown"
            self.map_graph.edges[sid] = MapEdge(
                edge_id=sid,
                kind="unknown" if kind == "unknown" else kind,
                state="unexplored",
                cx=0.5 * (xmin + xmax),
                cy=0.5 * (ymin + ymax),
                lock=int(lock),
            )

        start = _to_cell(px, py)
        walkable: set[tuple[int, int]] = {start}
        q = deque([start])
        max_cells = 15000
        while q:
            c = q.popleft()
            cx, cy = _cell_center(c)
            origin = np.array([cx, cy], np.float64)
            nbrs = [
                (c[0] + dx, c[1] + dy)
                for dx, dy in _DIRS_4
                if map_xmin <= (c[0] + dx + 0.5) * _GRID <= map_xmax
                and map_ymin <= (c[1] + dy + 0.5) * _GRID <= map_ymax
            ]
            if not nbrs:
                self.adj_edges[c] = []
                continue
            targets = np.array([_cell_center(n) for n in nbrs], np.float64)
            if len(self.wall_p1):
                local = (w_xmax >= cx - _GRID) & (w_xmin <= cx + _GRID) & (w_ymax >= cy - _GRID) & (w_ymin <= cy + _GRID)
                blocked = (
                    _segments_blocked(origin, targets, self.wall_p1[local], self.wall_p2[local])
                    if np.any(local)
                    else np.zeros(len(nbrs), dtype=bool)
                )
            else:
                blocked = np.zeros(len(nbrs), dtype=bool)
            adj: list[tuple[int, int]] = []
            for n, is_blk in zip(nbrs, blocked):
                if is_blk:
                    continue
                adj.append(n)
                if n not in walkable and len(walkable) < max_cells:
                    walkable.add(n)
                    q.append(n)
            self.adj_edges[c] = adj
            if len(adj) == 1:
                self.dead_ends.append(c)

        for sid, edge in self.map_graph.edges.items():
            segs = sec_lines[sid]
            xs = np.concatenate([segs[:, 0], segs[:, 2]])
            ys = np.concatenate([segs[:, 1], segs[:, 3]])
            xmin, xmax = float(xs.min()), float(xs.max())
            ymin, ymax = float(ys.min()), float(ys.max())
            for c in walkable:
                cx, cy = _cell_center(c)
                if xmin < cx < xmax and ymin < cy < ymax:
                    self.door_grid[c] = sid
                    edge.cells.append(c)

        rid = 0
        for c in sorted(walkable):
            if c in self.door_grid or c in self.room_grid:
                continue
            comp: list[tuple[int, int]] = []
            rq = deque([c])
            self.room_grid[c] = rid
            while rq:
                cur = rq.popleft()
                comp.append(cur)
                for n in self.adj_edges.get(cur, ()):
                    if n in self.door_grid or n in self.room_grid:
                        continue
                    self.room_grid[n] = rid
                    rq.append(n)
            self.map_graph.nodes[rid] = comp
            rid += 1

        for sid, edge in self.map_graph.edges.items():
            for dc in edge.cells:
                for n in self.adj_edges.get(dc, ()):
                    if n in self.room_grid:
                        edge.rooms.add(self.room_grid[n])

        self.current_room = self.room_grid.get(start, 0)
        self.prev_tic = int(priv.get("tic", 0))
        self.prev_kills = int(priv.get("kills", 0))

        # Parse UDMF exits, switches, and lifts
        try:
            lumps = map_lumps(read_wad(env.wad), env.map_name)
            if "TEXTMAP" in lumps:
                b_udmf = parse_udmf(lumps["TEXTMAP"].decode("utf-8", "replace"))
                verts = b_udmf.get("vertex", [])
                next_eid = max(self.map_graph.edges.keys(), default=0) + 1000
                for ld in b_udmf.get("linedef", []):
                    sp = int(ld.get("special", 0) or 0)
                    v1 = verts[int(ld["v1"])]
                    v2 = verts[int(ld["v2"])]
                    x1, y1 = float(v1["x"]), float(v1["y"])
                    x2, y2 = float(v2["x"]), float(v2["y"])
                    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    dx, dy = x2 - x1, y2 - y1
                    ln = math.hypot(dx, dy) or 1.0
                    if sp in (243, 244):
                        ex, ey = mx - 16.0 * dy / ln, my + 16.0 * dx / ln
                        ec = _to_cell(ex, ey)
                        if ec not in self.adj_edges:
                            ec = _to_cell(mx, my)
                        if ec in self.adj_edges and ec not in self.exit_cells:
                            self.exit_cells.append(ec)
                    elif sp in (62, 63, 64) and bool(ld.get("playeruse", False)):
                        lc = self.cell_for_pos(mx, my)
                        self.map_graph.edges[next_eid] = MapEdge(
                            edge_id=next_eid, kind="lift", state="unexplored", cx=mx, cy=my, cells=[lc]
                        )
                        next_eid += 1
                    elif sp in (11, 12) and bool(ld.get("playeruse", False)) and int(ld.get("arg0", 0) or 0) > 0:
                        sc = self.cell_for_pos(mx, my)
                        self.map_graph.edges[next_eid] = MapEdge(
                            edge_id=next_eid, kind="switch-door", state="unexplored", cx=mx, cy=my, cells=[sc]
                        )
                        next_eid += 1
        except Exception:
            pass

    def cell_for_pos(self, x: float, y: float) -> tuple[int, int]:
        c = _to_cell(x, y)
        if c in self.adj_edges or not self.adj_edges:
            return c
        return min(self.adj_edges, key=lambda k: (k[0] - c[0]) ** 2 + (k[1] - c[1]) ** 2)

    def room_for_pos(self, x: float, y: float) -> int | None:
        c = self.cell_for_pos(x, y)
        if c in self.room_grid:
            return self.room_grid[c]
        for n in self.adj_edges.get(c, ()):
            if n in self.room_grid:
                return self.room_grid[n]
        return None

    def update(self, env, obs: dict, priv: dict, step: int) -> list[str]:
        """Update all memory structures every tick; return human-readable delta notes."""
        deltas: list[str] = []
        if not self.adj_edges:
            self.init_from_env(env, priv)
            deltas.append(f"init_map(rooms={len(self.map_graph.nodes)},edges={len(self.map_graph.edges)})")

        px, py = float(priv["x"]), float(priv["y"])
        cell = self.cell_for_pos(px, py)

        # 1. explored_cells
        new_cells = 0
        for c in (cell, *self.adj_edges.get(cell, ())):
            if c in self.room_grid and self.room_grid[c] == self.current_room and c not in self.explored_cells:
                self.explored_cells.add(c)
                new_cells += 1
        if new_cells:
            deltas.append(f"+{new_cells}_cells")

        # 2. keys_held
        new_keys = {_KEY_LABELS[i] for i in range(6) if float(obs["vitals"][8 + i]) > 0.5}
        if new_keys != self.keys_held:
            added = sorted(new_keys - self.keys_held)
            self.keys_held = new_keys
            if added:
                deltas.append(f"keys+={added}")
                # Re-enable edges that needed this key
                for eid, edge in self.map_graph.edges.items():
                    if edge.state.startswith("needs:") and _has_key_for_lock(edge.lock, self.keys_held):
                        edge.state = "closed"
                        self.failed_attempts.pop(eid, None)

        # 3. current_room & open doors in map_graph
        if cell in self.room_grid:
            self.current_room = self.room_grid[cell]

        ceil = priv.get("sector_ceiling")
        if ceil is not None:
            for sid, edge in self.map_graph.edges.items():
                if sid < len(ceil) and float(ceil[sid]) >= 56.0 and edge.state != "open":
                    edge.state = "open"
                    if edge.kind == "unknown":
                        edge.kind = "open"
                    self.failed_attempts.pop(sid, None)
                    deltas.append(f"edge[{sid}]=open")

        # 4. last_cleared_room
        room_has_enemy = False
        try:
            st = env._game.get_state()
            if st is not None:
                for o in st.objects:
                    if o.category == "Monster":
                        if self.room_for_pos(float(o.position_x), float(o.position_y)) == self.current_room:
                            room_has_enemy = True
                            break
        except Exception:
            pass
        if not room_has_enemy and self.last_cleared_room != self.current_room:
            self.last_cleared_room = self.current_room
            deltas.append(f"cleared_room={self.current_room}")

        # 5. progress_timer (in game tics)
        tic = int(priv.get("tic", self.prev_tic + 4))
        dt = max(1, tic - self.prev_tic)
        self.prev_tic = tic
        kills = int(priv.get("kills", self.prev_kills))
        if new_cells > 0 or kills > self.prev_kills:
            self.progress_timer = 0
        else:
            self.progress_timer += dt
        self.prev_kills = kills

        # Physical movement check for stuck_steps
        if self.prev_pos is not None and math.hypot(px - self.prev_pos[0], py - self.prev_pos[1]) < 1.5:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
        self.prev_pos = (px, py)

        # 6. Exit discovery
        if self.known_exit is None and self.exit_cells:
            origin = np.array([px, py], np.float64)
            geo = getattr(env, "_geometry", None)
            for ec in self.exit_cells:
                if self.room_grid.get(ec) == self.current_room:
                    self.known_exit = ec
                    deltas.append(f"exit_known={ec}")
                    break
                ex, ey = _cell_center(ec)
                if not _segments_blocked(origin, np.array([[ex, ey]], np.float64), self.wall_p1, self.wall_p2)[0]:
                    if geo is None or not _segments_blocked(
                        origin, np.array([[ex, ey]], np.float64), geo.p1[geo.sight_block], geo.p2[geo.sight_block]
                    )[0]:
                        self.known_exit = ec
                        deltas.append(f"exit_known={ec}")
                        break

        # 7. Door Attempt Protocol result check
        if self.door_attempt is not None and self.door_attempt.phase == "wait_result":
            da = self.door_attempt
            edge = self.map_graph.edges.get(da.edge_id)
            if edge is not None and ceil is not None and da.edge_id < len(ceil):
                c_now = float(ceil[da.edge_id])
                if c_now >= 56.0 or c_now > da.ceil_before + 8.0:
                    edge.state = "open"
                    self.failed_attempts.pop(da.edge_id, None)
                    self.door_attempt = None
                    deltas.append(f"door[{da.edge_id}]:opened")
                elif step - da.pressed_step >= 5:
                    # Classify failure
                    if edge.lock > 0 and not _has_key_for_lock(edge.lock, self.keys_held):
                        color = _lock_color(edge.lock)
                        reason = f"needs:{color}"
                        edge.state = reason
                    elif edge.kind in ("switch-door", "walk-over"):
                        reason = edge.kind
                        edge.state = "closed"
                    else:
                        reason = "unknown"
                        edge.state = "failed:unknown"
                    prev_f = self.failed_attempts.get(da.edge_id)
                    consec = (prev_f.consecutive + 1) if (prev_f and prev_f.reason == reason) else 1
                    self.failed_attempts[da.edge_id] = FailedAttempt(reason, consec, self._state_sig())
                    self.door_attempt = None
                    deltas.append(f"door[{da.edge_id}]:{reason}(x{consec})")

        # 8. Stuck Escalation (30s / 1050 tics without progress)
        if self.progress_timer >= _STUCK_THRESHOLD_TICS and tic - self.escalated_at_tic >= 140:
            self.escalated_at_tic = tic
            sig_now = self._state_sig()
            cleared_f = [eid for eid, fa in self.failed_attempts.items() if fa.state_sig != sig_now]
            for eid in cleared_f:
                del self.failed_attempts[eid]
                if eid in self.map_graph.edges:
                    self.map_graph.edges[eid].state = "closed"
            self.active_target_edge = None
            deltas.append(f"stuck_escalation(cleared_failures={len(cleared_f)})")

        return deltas

    def can_attempt_edge(self, eid: int) -> bool:
        edge = self.map_graph.edges.get(eid)
        if edge is None or edge.state == "open":
            return False
        if edge.lock > 0 and not _has_key_for_lock(edge.lock, self.keys_held):
            return False
        fa = self.failed_attempts.get(eid)
        if fa is not None and fa.consecutive >= 2 and fa.state_sig == self._state_sig():
            return False
        return True

    def bfs_path(self, start: tuple[int, int], goal_fn, *, stay_in_room: int | None = None) -> list[tuple[int, int]] | None:
        if goal_fn(start):
            return [start]
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            for n in self.adj_edges.get(cur, ()):
                if n in parent:
                    continue
                if n in self.door_grid:
                    sid = self.door_grid[n]
                    edge = self.map_graph.edges.get(sid)
                    if edge is not None and edge.lock > 0 and not _has_key_for_lock(edge.lock, self.keys_held):
                        continue
                    if stay_in_room is not None and not goal_fn(n):
                        continue
                elif stay_in_room is not None and self.room_grid.get(n) != stay_in_room:
                    continue
                parent[n] = cur
                if goal_fn(n):
                    path = [n]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                q.append(n)
        return None

    def steer_along(self, path: list[tuple[int, int]], px: float, py: float, heading: float, step: int) -> np.ndarray:
        idx = min(2, len(path) - 1)
        wx, wy = _cell_center(path[idx])
        if len(path) > 2:
            if _segments_blocked(
                np.array([px, py], np.float64),
                np.array([[wx, wy]], np.float64),
                self.wall_p1,
                self.wall_p2,
            )[0]:
                wx, wy = _cell_center(path[1])
        diff = _wrap_pi(math.atan2(wy - py, wx - px) - heading)
        act = np.zeros(len(S.BUTTONS), dtype=np.int8)
        if diff > 0.14:
            act[_BTN["TURN_LEFT"]] = 1
        elif diff < -0.14:
            act[_BTN["TURN_RIGHT"]] = 1
        if abs(diff) < 0.75:
            act[_BTN["MOVE_FORWARD"]] = 1
        if self.stuck_steps >= 8:
            act[_BTN["MOVE_RIGHT"] if (step // 6) % 2 == 0 else _BTN["MOVE_LEFT"]] = 1
        return act


def _steer_entity(ents: dict, idx: int, *, attack: bool = False, close_dist: float = 180.0) -> np.ndarray:
    dist = float(ents["features"][idx, 0]) * S.RAY_RANGE
    sin_a = float(ents["features"][idx, 1])
    cos_a = float(ents["features"][idx, 2])
    act = np.zeros(len(S.BUTTONS), dtype=np.int8)
    if sin_a > 0.08:
        act[_BTN["TURN_LEFT"]] = 1
    elif sin_a < -0.08:
        act[_BTN["TURN_RIGHT"]] = 1
    if attack:
        if cos_a > 0.0 and abs(sin_a) <= 0.20:
            act[_BTN["ATTACK"]] = 1
        if dist > close_dist and cos_a > 0.25:
            act[_BTN["MOVE_FORWARD"]] = 1
    else:
        if cos_a > 0.2:
            act[_BTN["MOVE_FORWARD"]] = 1
    return act


def _run_door_protocol(
    tracker: RuleTracker,
    edge: MapEdge,
    path: list[tuple[int, int]],
    px: float,
    py: float,
    heading: float,
    step: int,
    priv: dict,
) -> np.ndarray:
    act = tracker.steer_along(path, px, py, heading, step)
    dist_door = math.hypot(edge.cx - px, edge.cy - py)
    ang_door = _wrap_pi(math.atan2(edge.cy - py, edge.cx - px) - heading)
    ceil = priv.get("sector_ceiling")
    c_now = float(ceil[edge.edge_id]) if (ceil is not None and edge.edge_id < len(ceil)) else 0.0

    if c_now >= 56.0:
        edge.state = "open"
        return act

    if tracker.door_attempt is not None and tracker.door_attempt.edge_id == edge.edge_id:
        if tracker.door_attempt.phase == "wait_result":
            # Hold position briefly while checking if door opens
            return np.zeros(len(S.BUTTONS), dtype=np.int8)

    if edge.kind in ("switch-door", "walk-over"):
        return act

    if dist_door <= 88.0 and abs(ang_door) <= 0.65:
        act[_BTN["USE"]] = 1
        tracker.door_attempt = DoorAttempt(
            edge_id=edge.edge_id, phase="wait_result", pressed_step=step, ceil_before=c_now
        )
    return act


def apply_viewer_rules(
    obs: dict,
    policy_act: np.ndarray,
    step: int,
    priv: dict | None = None,
    tracker: RuleTracker | None = None,
    env=None,
    verbose: bool = True,
) -> tuple[np.ndarray, str]:
    """Evaluate Rules 1-9 in strict priority order and emit per-tick rule/action/memory output."""
    if tracker is None or priv is None or env is None:
        return policy_act, "POLICY"

    deltas = tracker.update(env, obs, priv, step)
    ents = obs["visible_entities"]
    vitals = obs["vitals"]
    health = float(vitals[0])
    armor = float(vitals[1])
    px, py = float(priv["x"]), float(priv["y"])
    heading = math.radians(float(priv["angle"]))
    start = tracker.cell_for_pos(px, py)

    def _emit(rule_num: int, rule_name: str, act: np.ndarray) -> tuple[np.ndarray, str]:
        if verbose:
            d_str = f" | Δ: {'; '.join(deltas)}" if deltas else ""
            print(f"[tick {priv.get('tic', step * 4)}] R{rule_num} ({rule_name}) | {_format_action(act)}{d_str}", flush=True)
        return act, f"R{rule_num}:{rule_name}"

    # Rule 1: LOW HEALTH
    if health <= 40.0:
        h_idx = [i for i in range(len(ents["mask"])) if int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) == _HEALTH_TYPE]
        if h_idx:
            return _emit(1, "LOW_HEALTH", _steer_entity(ents, h_idx[0]))
        has_enemy = any(int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) in _ENEMY_TYPES for i in range(len(ents["mask"])))
        if has_enemy and tracker.last_cleared_room is not None and tracker.last_cleared_room != tracker.current_room:
            r_cells = set(tracker.map_graph.nodes.get(tracker.last_cleared_room, ()))
            path = tracker.bfs_path(start, lambda c: c in r_cells)
            if path is not None:
                return _emit(1, "RETREAT", tracker.steer_along(path, px, py, heading, step))

    # Rule 2: ENEMIES
    e_idx = [i for i in range(len(ents["mask"])) if int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) in _ENEMY_TYPES]
    if e_idx:
        return _emit(2, "ENEMIES", _steer_entity(ents, e_idx[0], attack=True, close_dist=180.0))

    # Rule 3: ITEMS (keys first)
    key_idx = [i for i in range(len(ents["mask"])) if int(ents["mask"][i]) == 1 and int(ents["entity_type"][i]) == _KEY_TYPE]
    if key_idx:
        return _emit(3, "ITEMS_KEY", _steer_entity(ents, key_idx[0]))
    item_idx = [
        i for i in range(len(ents["mask"]))
        if int(ents["mask"][i]) == 1
        and int(ents["entity_type"][i]) in _ITEM_TYPES
        and not (int(ents["entity_type"][i]) == _HEALTH_TYPE and health >= 100.0)
        and not (int(ents["entity_type"][i]) == _ARMOR_TYPE and armor >= 100.0)
    ]
    if item_idx:
        return _emit(3, "ITEMS", _steer_entity(ents, item_idx[0]))

    # Rule 4: UNEXPLORED ROOM AREAS
    path = tracker.bfs_path(start, lambda c: c not in tracker.explored_cells, stay_in_room=tracker.current_room)
    if path is not None:
        return _emit(4, "UNEXPLORED_ROOM", tracker.steer_along(path, px, py, heading, step))

    # Rule 5: LOCKED DOORS WITH MATCHING KEY
    locked_candidates = [
        e for e in tracker.map_graph.edges.values()
        if e.lock > 0 and _has_key_for_lock(e.lock, tracker.keys_held) and tracker.can_attempt_edge(e.edge_id)
    ]
    if locked_candidates:
        chosen = min(locked_candidates, key=lambda e: math.hypot(e.cx - px, e.cy - py))
        cset = set(chosen.cells)
        path = tracker.bfs_path(start, lambda c: c in cset)
        if path is not None:
            return _emit(5, "LOCKED_DOOR", _run_door_protocol(tracker, chosen, path, px, py, heading, step, priv))

    # Rule 6: EXIT
    if tracker.known_exit is not None:
        path = tracker.bfs_path(start, lambda c: c == tracker.known_exit)
        if path is not None:
            act = tracker.steer_along(path, px, py, heading, step)
            ex, ey = _cell_center(tracker.known_exit)
            if math.hypot(ex - px, ey - py) <= 80.0 and step % 2 == 0:
                act[_BTN["USE"]] = 1
            return _emit(6, "EXIT", act)

    # Rule 7: UNEXPLORED DOORS (backtracking allowed)
    unexplored_doors = [
        e for e in tracker.map_graph.edges.values()
        if e.kind not in ("switch-door", "lift")
        and e.state in ("unexplored", "closed")
        and tracker.can_attempt_edge(e.edge_id)
    ]
    if unexplored_doors:
        chosen = min(unexplored_doors, key=lambda e: math.hypot(e.cx - px, e.cy - py))
        cset = set(chosen.cells)
        path = tracker.bfs_path(start, lambda c: c in cset)
        if path is not None:
            return _emit(7, "UNEXPLORED_DOOR", _run_door_protocol(tracker, chosen, path, px, py, heading, step, priv))

    # Rule 8: SWITCHES AND LIFTS
    sw_candidates = [
        e for e in tracker.map_graph.edges.values()
        if e.kind in ("switch-door", "lift") and e.edge_id not in tracker.switches_pressed
    ]
    if sw_candidates:
        chosen = min(sw_candidates, key=lambda e: math.hypot(e.cx - px, e.cy - py))
        cset = set(chosen.cells)
        path = tracker.bfs_path(start, lambda c: c in cset)
        if path is not None:
            act = tracker.steer_along(path, px, py, heading, step)
            if math.hypot(chosen.cx - px, chosen.cy - py) <= 88.0 and step % 2 == 0:
                act[_BTN["USE"]] = 1
                tracker.switches_pressed.add(chosen.edge_id)
                deltas.append(f"switch[{chosen.edge_id}]=pressed")
            return _emit(8, "SWITCH_LIFT", act)

    # Rule 9: SECRETS (check dead-end corridors and press USE)
    unchecked = [c for c in tracker.dead_ends if c not in tracker.secrets_checked]
    if unchecked:
        target_c = min(unchecked, key=lambda c: (c[0] - start[0]) ** 2 + (c[1] - start[1]) ** 2)
        path = tracker.bfs_path(start, lambda c: c == target_c)
        if path is not None:
            act = tracker.steer_along(path, px, py, heading, step)
            tx, ty = _cell_center(target_c)
            if math.hypot(tx - px, ty - py) <= 48.0:
                act[_BTN["USE"]] = 1
                tracker.secrets_checked.add(target_c)
                deltas.append(f"secret_checked={target_c}")
            return _emit(9, "SECRETS", act)

    # Fallback: explore any remaining unvisited cell globally
    path = tracker.bfs_path(start, lambda c: c not in tracker.explored_cells)
    if path is not None:
        return _emit(4, "EXPLORE_GLOBAL", tracker.steer_along(path, px, py, heading, step))

    return _emit(9, "IDLE_DONE", np.zeros(len(S.BUTTONS), dtype=np.int8))

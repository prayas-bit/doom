"""Multiprocessing vectorized DoomEnv for fast CPU/GPU rollout collection."""

from __future__ import annotations

import multiprocessing as mp
import random

import numpy as np

from doom_env import make_env
from training.rewards import EpisodeRewardShaper


def _pack_obs(obs: dict) -> dict[str, np.ndarray]:
    return {
        "rays_dist": np.asarray(obs["rays"]["distance"], dtype=np.float32),
        "rays_type": np.asarray(obs["rays"]["hit_type"], dtype=np.int64),
        "ent_feat": np.asarray(obs["visible_entities"]["features"], dtype=np.float32),
        "ent_type": np.asarray(obs["visible_entities"]["entity_type"], dtype=np.int64),
        "ent_mask": np.asarray(obs["visible_entities"]["mask"], dtype=np.float32),
        "vitals": np.asarray(obs["vitals"], dtype=np.float32),
    }


def _worker(pipe, map_entries: list[dict], seed: int) -> None:
    rng = random.Random(seed)
    envs: dict[str, object] = {}
    shaper = EpisodeRewardShaper()
    cur_env = None
    cur_entry = None
    cur_obs_packed = None

    def pick_env():
        nonlocal cur_env, cur_entry, cur_obs_packed
        cur_entry = rng.choice(map_entries)
        key = cur_entry["wad"]
        if key not in envs:
            envs[key] = make_env(
                cur_entry["wad"],
                cur_entry["map_name"],
                episode_ticks=cur_entry["episode_ticks"],
                render_buffers=False,
            )
        cur_env = envs[key]
        obs, _ = cur_env.reset(seed=rng.randint(0, 2**30))
        shaper.reset(cur_env.privileged_state())
        cur_obs_packed = _pack_obs(obs)
        return cur_obs_packed

    try:
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                pipe.send(pick_env())
            elif cmd == "step":
                obs, _, term, trunc, info = cur_env.step(data)
                priv = cur_env.privileged_state()
                rew, _ = shaper.shape(priv, term, trunc, obs_before=cur_obs_packed, action=data)
                done = bool(term or trunc)
                ep_info = None
                if done:
                    ep_info = {
                        "exit_reached": bool(priv["exit_reached"]),
                        "dead": bool(priv["dead"]),
                        "kills": int(priv["kills"]),
                        "keys": int(np.sum(priv["keys"])),
                        "doors": len(shaper.opened_doors),
                        "cells": len(shaper.visited),
                        "family": cur_entry["family"],
                    }
                    obs_packed = pick_env()
                else:
                    obs_packed = _pack_obs(obs)
                    cur_obs_packed = obs_packed
                pipe.send((obs_packed, rew, done, ep_info))
            elif cmd == "close":
                for e in envs.values():
                    e.close()
                pipe.close()
                break
    except EOFError:
        for e in envs.values():
            e.close()


class SubprocVecDoomEnv:
    def __init__(self, map_entries: list[dict], num_envs: int = 8, seed: int = 0):
        ctx = mp.get_context("spawn")
        self.num_envs = num_envs
        self.parents, children = zip(*[ctx.Pipe() for _ in range(num_envs)])
        self.procs = []
        for i, child in enumerate(children):
            p = ctx.Process(target=_worker, args=(child, map_entries, seed + i * 101), daemon=True)
            p.start()
            child.close()
            self.procs.append(p)

    def reset(self) -> dict[str, np.ndarray]:
        for p in self.parents:
            p.send(("reset", None))
        obs_list = [p.recv() for p in self.parents]
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0]}

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict]]:
        for p, a in zip(self.parents, actions):
            p.send(("step", a))
        results = [p.recv() for p in self.parents]
        obs_list, rews, dones, infos = zip(*results)
        obs_batch = {k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0]}
        ep_infos = [inf for inf in infos if inf is not None]
        return obs_batch, np.asarray(rews, dtype=np.float32), np.asarray(dones, dtype=np.float32), ep_infos

    def close(self) -> None:
        for p in self.parents:
            try:
                p.send(("close", None))
            except BrokenPipeError:
                pass
        for proc in self.procs:
            proc.join(timeout=3)

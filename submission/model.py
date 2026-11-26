"""Compact spatial actor-critic policy with optional 16-slot learned landmark memory."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_RAYS = 64
NUM_RAY_HIT_TYPES = 6
MAX_ENTITIES = 32
ENTITY_FEAT_DIM = 5
NUM_ENTITY_TYPES = 12
VITALS_DIM = 17
NUM_ACTIONS = 9
NUM_KEY_FLAGS = 6
KEY_SLICE = slice(8, 14)

# Fixed per-field scale for vitals (health, armor, weapon, ammo x5, keys x6, vel x3)
VITALS_SCALE = (
    100.0, 100.0, 7.0, 50.0,
    50.0, 20.0, 10.0, 50.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    15.0, 15.0, 15.0,
)


@dataclass
class PolicyState:
    h: torch.Tensor          # (B, hidden_dim)
    mem_keys: torch.Tensor   # (B, num_slots, mem_dim)
    mem_vals: torch.Tensor   # (B, num_slots, mem_dim)

    def detach(self) -> PolicyState:
        return PolicyState(self.h.detach(), self.mem_keys.detach(), self.mem_vals.detach())

    def mask_done(self, done: torch.Tensor) -> PolicyState:
        """Zero out recurrent and memory states where done == 1."""
        keep = (1.0 - done.float()).unsqueeze(-1)
        return PolicyState(
            self.h * keep,
            self.mem_keys * keep.unsqueeze(-1),
            self.mem_vals * keep.unsqueeze(-1),
        )


def obs_to_tensors(obs: dict, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Convert a single observation dict (from DoomEnv) to batched (1, ...) tensors."""
    rays = obs["rays"]
    ents = obs["visible_entities"]
    return {
        "rays_dist": torch.as_tensor(np.asarray(rays["distance"], dtype=np.float32), device=device).unsqueeze(0),
        "rays_type": torch.as_tensor(np.asarray(rays["hit_type"], dtype=np.int64), device=device).unsqueeze(0),
        "ent_feat": torch.as_tensor(np.asarray(ents["features"], dtype=np.float32), device=device).unsqueeze(0),
        "ent_type": torch.as_tensor(np.asarray(ents["entity_type"], dtype=np.int64), device=device).unsqueeze(0),
        "ent_mask": torch.as_tensor(np.asarray(ents["mask"], dtype=np.float32), device=device).unsqueeze(0),
        "vitals": torch.as_tensor(np.asarray(obs["vitals"], dtype=np.float32), device=device).unsqueeze(0),
    }


class LandmarkMemory(nn.Module):
    """16-slot differentiable landmark memory with learned write gates and key-conditioned retrieval."""

    def __init__(self, hidden_dim: int, scene_dim: int, num_slots: int = 16, mem_dim: int = 64):
        super().__init__()
        self.num_slots = num_slots
        self.mem_dim = mem_dim
        self.scale = math.sqrt(mem_dim)

        in_dim = hidden_dim + scene_dim
        self.write_gate = nn.Linear(in_dim, 1)
        self.slot_logits = nn.Linear(in_dim, num_slots)
        self.key_proj = nn.Linear(in_dim, mem_dim)
        self.val_proj = nn.Linear(in_dim, mem_dim)

        self.query_proj = nn.Linear(hidden_dim + NUM_KEY_FLAGS, mem_dim)
        self.out_proj = nn.Linear(mem_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        scene_emb: torch.Tensor,
        keys_inv: torch.Tensor,
        mem_keys: torch.Tensor,
        mem_vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Retrieve using current GRU state + key inventory
        q = self.query_proj(torch.cat([h, keys_inv], dim=-1))  # (B, mem_dim)
        scores = torch.bmm(mem_keys, q.unsqueeze(-1)).squeeze(-1) / self.scale  # (B, num_slots)
        attn = F.softmax(scores, dim=-1)
        read = torch.bmm(attn.unsqueeze(1), mem_vals).squeeze(1)  # (B, mem_dim)

        # Write local scene embedding into slots using learned write gate + soft slot selection
        ws_in = torch.cat([h, scene_emb], dim=-1)
        g = torch.sigmoid(self.write_gate(ws_in))  # (B, 1)
        slot_w = F.softmax(self.slot_logits(ws_in), dim=-1)  # (B, num_slots)
        w = (g * slot_w).unsqueeze(-1)  # (B, num_slots, 1)

        k_new = self.key_proj(ws_in).unsqueeze(1)  # (B, 1, mem_dim)
        v_new = self.val_proj(ws_in).unsqueeze(1)  # (B, 1, mem_dim)
        next_keys = (1.0 - w) * mem_keys + w * k_new
        next_vals = (1.0 - w) * mem_vals + w * v_new

        return self.out_proj(read), next_keys, next_vals


class DoomPolicy(nn.Module):
    """Spatial actor-critic: angular-preserving 1D-CNN rays + masked entity attention + vitals MLP + GRU."""

    def __init__(
        self,
        hidden_dim: int = 128,
        scene_dim: int = 128,
        num_slots: int = 16,
        mem_dim: int = 64,
        use_memory: bool = True,
        angular_rays: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scene_dim = scene_dim
        self.num_slots = num_slots
        self.mem_dim = mem_dim
        self.use_memory = use_memory
        self.angular_rays = angular_rays

        self.register_buffer("vitals_scale", torch.tensor(VITALS_SCALE, dtype=torch.float32))

        # 1. Rays encoder: hit_type embedding + distance -> circular 1D CNN
        self.ray_type_emb = nn.Embedding(NUM_RAY_HIT_TYPES, 12)
        if self.angular_rays:
            # Preserve 8 angular sectors around 360 deg + 3 front-center rays for aiming/door alignment
            self.ray_cnn = nn.Sequential(
                nn.Conv1d(13, 24, kernel_size=5, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2, padding_mode="circular"),  # -> 32
                nn.SiLU(),
                nn.Conv1d(32, 24, kernel_size=3, stride=2, padding=1, padding_mode="circular"),  # -> 16
                nn.SiLU(),
                nn.Conv1d(24, 16, kernel_size=3, stride=2, padding=1, padding_mode="circular"),  # -> 8
                nn.SiLU(),
            )
            self.ray_proj = nn.Linear(16 * 8 + 13 * 3, 80)
            ray_out_dim = 80
        else:
            self.ray_cnn = nn.Sequential(
                nn.Conv1d(13, 32, kernel_size=5, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
                nn.SiLU(),
                nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
                nn.SiLU(),
            )
            self.ray_proj = nn.Linear(128, 64)  # mean + max pool -> 64
            ray_out_dim = 64

        # 2. Visible entities encoder: masked attention handling zero entities
        self.ent_type_emb = nn.Embedding(NUM_ENTITY_TYPES, 12)
        self.ent_mlp = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM + 12, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        self.ent_attn = nn.Linear(48, 2 if self.angular_rays else 1)
        ent_out_dim = 96 + (ENTITY_FEAT_DIM + 12) if self.angular_rays else 48

        # 3. Vitals encoder
        self.vitals_mlp = nn.Sequential(
            nn.Linear(VITALS_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )

        # 4. Scene fusion + GRU
        self.scene_fuse = nn.Sequential(
            nn.Linear(ray_out_dim + ent_out_dim + 32, scene_dim),
            nn.LayerNorm(scene_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(scene_dim, hidden_dim)

        # 5. Optional learned landmark memory
        if self.use_memory:
            self.memory = LandmarkMemory(hidden_dim, scene_dim, num_slots=num_slots, mem_dim=mem_dim)
            head_in = hidden_dim * 2
        else:
            self.memory = None
            head_in = hidden_dim

        # 6. Actor & Critic heads
        self.actor = nn.Linear(head_in, NUM_ACTIONS)
        self.critic = nn.Linear(head_in, 1)

    @staticmethod
    def _pair_cat_logits(logits: torch.Tensor, i1: int, i2: int) -> torch.Tensor:
        zero = torch.zeros_like(logits[..., :1])
        return torch.cat([zero, logits[..., i1 : i1 + 1], logits[..., i2 : i2 + 1]], dim=-1)

    @classmethod
    def action_log_prob_and_entropy(
        cls,
        logits: torch.Tensor,
        actions: torch.Tensor,
        action_mode: str = "bernoulli",
        weapon_switch_allowed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total log_prob (...,), total entropy (...,), and per-head entropy (..., H)."""
        if action_mode == "bernoulli":
            dist = torch.distributions.Bernoulli(logits=logits)
            lp = dist.log_prob(actions).sum(dim=-1)
            ent_h = dist.entropy()
            return lp, ent_h.sum(dim=-1), ent_h

        if action_mode == "factored":
            lps = []
            ents = []
            for i1, i2 in ((0, 1), (2, 3), (4, 5)):
                cat_dist = torch.distributions.Categorical(logits=cls._pair_cat_logits(logits, i1, i2))
                a1 = actions[..., i1] > 0.5
                a2 = actions[..., i2] > 0.5
                choice = torch.where(a1, 1, torch.where(a2, 2, 0))
                lps.append(cat_dist.log_prob(choice))
                ents.append(cat_dist.entropy())
            b_dist = torch.distributions.Bernoulli(logits=logits[..., 6:9])
            b_lp = b_dist.log_prob(actions[..., 6:9])
            b_ent = b_dist.entropy()
            if weapon_switch_allowed is not None:
                m = weapon_switch_allowed.to(b_lp.dtype)
                b_lp = torch.cat([b_lp[..., :2], b_lp[..., 2:3] * m.unsqueeze(-1)], dim=-1)
                b_ent = torch.cat([b_ent[..., :2], b_ent[..., 2:3] * m.unsqueeze(-1)], dim=-1)
            total_lp = torch.stack(lps, dim=-1).sum(dim=-1) + b_lp.sum(dim=-1)
            per_head_ent = torch.cat([torch.stack(ents, dim=-1), b_ent], dim=-1)
            return total_lp, per_head_ent.sum(dim=-1), per_head_ent

        raise ValueError(f"Unknown action_mode: {action_mode}")

    @classmethod
    def sample_action(
        cls,
        logits: torch.Tensor,
        action_mode: str = "bernoulli",
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        weapon_switch_allowed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (..., 9) binary actions + log_prob + greedy_match_frac from logits (..., 9)."""
        if action_mode == "bernoulli":
            probs = torch.sigmoid(logits)
            greedy = (probs > 0.5).to(torch.float32)
            if deterministic:
                act = greedy
            else:
                act = torch.bernoulli(probs, generator=generator)
            dist = torch.distributions.Bernoulli(logits=logits)
            lp = dist.log_prob(act).sum(dim=-1)
            match = (act == greedy).to(torch.float32).mean(dim=-1)
            return act, lp, match

        if action_mode == "factored":
            act = torch.zeros_like(logits, dtype=torch.float32)
            matches = []
            for i1, i2 in ((0, 1), (2, 3), (4, 5)):
                cat_logits = cls._pair_cat_logits(logits, i1, i2)
                cat_probs = F.softmax(cat_logits, dim=-1)
                greedy_c = cat_probs.argmax(dim=-1)
                if deterministic:
                    choice = greedy_c
                else:
                    flat_probs = cat_probs.reshape(-1, 3)
                    choice = torch.multinomial(flat_probs, num_samples=1, generator=generator).reshape(cat_probs.shape[:-1])
                act[..., i1] = (choice == 1).to(torch.float32)
                act[..., i2] = (choice == 2).to(torch.float32)
                matches.append((choice == greedy_c).to(torch.float32))
            b_probs = torch.sigmoid(logits[..., 6:9])
            b_greedy = (b_probs > 0.5).to(torch.float32)
            b_act = b_greedy if deterministic else torch.bernoulli(b_probs, generator=generator)
            if weapon_switch_allowed is not None:
                m = weapon_switch_allowed.to(b_act.dtype)
                b_act[..., 2] = b_act[..., 2] * m
                b_greedy[..., 2] = b_greedy[..., 2] * m
            act[..., 6:9] = b_act
            for j in range(3):
                matches.append((b_act[..., j] == b_greedy[..., j]).to(torch.float32))
            lp, _, _ = cls.action_log_prob_and_entropy(
                logits, act, action_mode="factored", weapon_switch_allowed=weapon_switch_allowed
            )
            match = torch.stack(matches, dim=-1).mean(dim=-1)
            return act, lp, match

        raise ValueError(f"Unknown action_mode: {action_mode}")

    def init_state(self, batch_size: int, device: torch.device | str) -> PolicyState:
        return PolicyState(
            h=torch.zeros(batch_size, self.hidden_dim, device=device),
            mem_keys=torch.zeros(batch_size, self.num_slots, self.mem_dim, device=device),
            mem_vals=torch.zeros(batch_size, self.num_slots, self.mem_dim, device=device),
        )

    def encode_scene(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode flattened/batched observations (N, ...) -> (scene_emb, key_inventory)."""
        # Rays: (N, 64)
        r_emb = self.ray_type_emb(obs["rays_type"])  # (N, 64, 12)
        r_cat = torch.cat([obs["rays_dist"].unsqueeze(-1), r_emb], dim=-1)  # (N, 64, 13)
        r_in = r_cat.transpose(1, 2)  # (N, 13, 64)
        r_feat = self.ray_cnn(r_in)
        if self.angular_rays:
            # Keep 8 angular bins + exact front 3 rays (-1, 0, +1)
            front_rays = torch.cat([r_cat[:, 63:64, :], r_cat[:, 0:2, :]], dim=1).reshape(r_cat.size(0), -1)
            r_pool = torch.cat([r_feat.reshape(r_feat.size(0), -1), front_rays], dim=-1)
        else:
            r_pool = torch.cat([r_feat.mean(dim=-1), r_feat.amax(dim=-1)], dim=-1)  # (N, 128)
        ray_vec = F.silu(self.ray_proj(r_pool))

        # Entities: (N, 32, 5), mask: (N, 32)
        e_emb = self.ent_type_emb(obs["ent_type"])  # (N, 32, 12)
        e_in = torch.cat([obs["ent_feat"], e_emb], dim=-1)
        e_h = self.ent_mlp(e_in)  # (N, 32, 48)
        mask = obs["ent_mask"]  # (N, 32)
        has_ent = (mask.sum(dim=-1, keepdim=True) > 0.5).float()
        if self.angular_rays:
            logits = self.ent_attn(e_h).transpose(1, 2)  # (N, 2, 32)
            logits = logits.masked_fill(mask.unsqueeze(1) <= 0.5, -1e9)
            attn = F.softmax(logits, dim=-1) * mask.unsqueeze(1)
            pooled = torch.bmm(attn, e_h).reshape(e_h.size(0), -1) * has_ent  # (N, 96)
            nearest = e_in[:, 0, :] * mask[:, 0:1]  # (N, 17)
            ent_vec = torch.cat([pooled, nearest], dim=-1)
        else:
            logits = self.ent_attn(e_h).squeeze(-1)  # (N, 32)
            logits = logits.masked_fill(mask <= 0.5, -1e9)
            attn = F.softmax(logits, dim=-1) * mask
            ent_vec = torch.bmm(attn.unsqueeze(1), e_h).squeeze(1) * has_ent  # (N, 48)

        # Vitals: (N, 17)
        v_raw = obs["vitals"]
        v_scaled = v_raw / self.vitals_scale
        vit_vec = self.vitals_mlp(v_scaled)  # (N, 32)
        keys_inv = v_raw[..., KEY_SLICE]  # (N, 6)

        scene = self.scene_fuse(torch.cat([ray_vec, ent_vec, vit_vec], dim=-1))
        return scene, keys_inv

    def step_from_scene(
        self,
        scene: torch.Tensor,
        keys_inv: torch.Tensor,
        state: PolicyState,
    ) -> tuple[torch.Tensor, torch.Tensor, PolicyState]:
        h_next = self.gru(scene, state.h)
        if self.use_memory and self.memory is not None:
            mem_out, mk_next, mv_next = self.memory(h_next, scene, keys_inv, state.mem_keys, state.mem_vals)
            feat = torch.cat([h_next, mem_out], dim=-1)
        else:
            mk_next, mv_next = state.mem_keys, state.mem_vals
            feat = h_next
        logits = self.actor(feat)
        value = self.critic(feat).squeeze(-1)
        return logits, value, PolicyState(h_next, mk_next, mv_next)

    def forward_step(
        self,
        obs: dict[str, torch.Tensor],
        state: PolicyState,
    ) -> tuple[torch.Tensor, torch.Tensor, PolicyState]:
        scene, keys_inv = self.encode_scene(obs)
        return self.step_from_scene(scene, keys_inv, state)

    def forward_sequence(
        self,
        obs_seq: dict[str, torch.Tensor],
        done_seq: torch.Tensor,
        init_state: PolicyState,
    ) -> tuple[torch.Tensor, torch.Tensor, PolicyState]:
        """Run over (B, T, ...) sequences with per-step episode boundary masks."""
        B, T = done_seq.shape
        flat_obs = {k: v.reshape(B * T, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_scene, flat_keys = self.encode_scene(flat_obs)
        scene_seq = flat_scene.reshape(B, T, -1)
        keys_seq = flat_keys.reshape(B, T, -1)

        state = init_state
        logits_list = []
        values_list = []
        for t in range(T):
            state = state.mask_done(done_seq[:, t])
            logits_t, value_t, state = self.step_from_scene(scene_seq[:, t], keys_seq[:, t], state)
            logits_list.append(logits_t)
            values_list.append(value_t)
        return torch.stack(logits_list, dim=1), torch.stack(values_list, dim=1), state

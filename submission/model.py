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
    """Spatial actor-critic: circular 1D-CNN rays + masked entity attention + vitals MLP + GRU + optional landmark memory."""

    def __init__(
        self,
        hidden_dim: int = 128,
        scene_dim: int = 128,
        num_slots: int = 16,
        mem_dim: int = 64,
        use_memory: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scene_dim = scene_dim
        self.num_slots = num_slots
        self.mem_dim = mem_dim
        self.use_memory = use_memory

        self.register_buffer("vitals_scale", torch.tensor(VITALS_SCALE, dtype=torch.float32))

        # 1. Rays encoder: hit_type embedding + distance -> circular 1D CNN
        self.ray_type_emb = nn.Embedding(NUM_RAY_HIT_TYPES, 12)
        self.ray_cnn = nn.Sequential(
            nn.Conv1d(13, 32, kernel_size=5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1, padding_mode="circular"),
            nn.SiLU(),
        )
        self.ray_proj = nn.Linear(128, 64)  # mean + max pool -> 64

        # 2. Visible entities encoder: masked attention handling zero entities
        self.ent_type_emb = nn.Embedding(NUM_ENTITY_TYPES, 12)
        self.ent_mlp = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM + 12, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
        )
        self.ent_attn = nn.Linear(48, 1)

        # 3. Vitals encoder
        self.vitals_mlp = nn.Sequential(
            nn.Linear(VITALS_DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )

        # 4. Scene fusion + GRU
        self.scene_fuse = nn.Sequential(
            nn.Linear(64 + 48 + 32, scene_dim),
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
        r_in = torch.cat([obs["rays_dist"].unsqueeze(-1), r_emb], dim=-1).transpose(1, 2)  # (N, 13, 64)
        r_feat = self.ray_cnn(r_in)  # (N, 64, 16)
        r_pool = torch.cat([r_feat.mean(dim=-1), r_feat.amax(dim=-1)], dim=-1)  # (N, 128)
        ray_vec = F.silu(self.ray_proj(r_pool))  # (N, 64)

        # Entities: (N, 32, 5), mask: (N, 32)
        e_emb = self.ent_type_emb(obs["ent_type"])  # (N, 32, 12)
        e_in = torch.cat([obs["ent_feat"], e_emb], dim=-1)
        e_h = self.ent_mlp(e_in)  # (N, 32, 48)
        mask = obs["ent_mask"]  # (N, 32)
        logits = self.ent_attn(e_h).squeeze(-1)  # (N, 32)
        logits = logits.masked_fill(mask <= 0.5, -1e9)
        attn = F.softmax(logits, dim=-1) * mask
        # Zero out completely when no visible entities
        has_ent = (mask.sum(dim=-1, keepdim=True) > 0.5).float()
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

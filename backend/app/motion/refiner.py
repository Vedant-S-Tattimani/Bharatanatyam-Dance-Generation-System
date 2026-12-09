"""Conditional PyTorch temporal motion refinement for Bharatanatyam sequences.

Trained on recorded adavu motion units + audio beat phases (via
``scripts/train_motion_refiner.py``). Smooths linear stitching seams across
phrase joins with learned anticipation/follow-through, infuses beat-locked
expressive posture nuances, and strictly preserves biomechanical bone lengths
and never invents missing hand/face detections.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Anatomical limb parent->child bone pairs in MediaPipe 33-landmark layout
LIMB_BONE_PAIRS: tuple[tuple[int, int], ...] = (
    (11, 13), (13, 15),  # left upper arm, forearm
    (12, 14), (14, 16),  # right upper arm, forearm
    (23, 25), (25, 27),  # left thigh, shin
    (24, 26), (26, 28),  # right thigh, shin
)
UPPER_BODY_JOINTS = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
MODEL_VERSION_V1 = "nritya-cond-refiner-v1"
MODEL_VERSION = "nritya-cond-refiner-v2"


class ConditionalMotionRefinerNet(nn.Module):
    """Residual 1D dilated temporal convolutional network conditioned on music & adavu."""

    def __init__(
        self,
        num_adavus: int = 24,
        pose_dim: int = 99,
        cond_dim: int = 5,
        emb_dim: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.adavu_emb = nn.Embedding(num_adavus, emb_dim)
        in_ch = pose_dim + cond_dim + emb_dim
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            self._res_block(hidden_dim, dilation=1),
            self._res_block(hidden_dim, dilation=2),
            self._res_block(hidden_dim, dilation=4),
            self._res_block(hidden_dim, dilation=2),
        ])
        self.out_proj = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden_dim // 2, pose_dim, kernel_size=1),
        )
        # Initialize output near zero so untrained/early steps preserve recorded motion
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    @staticmethod
    def _res_block(channels: int, dilation: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
        )

    def forward(self, pose_seq: torch.Tensor, cond_seq: torch.Tensor, adavu_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
          pose_seq: [B, T, 99] normalized 3D pose landmarks
          cond_seq: [B, T, 5] [sin(beat_phase), cos(beat_phase), energy, bpm_norm, transition_mask]
          adavu_ids: [B, T] integer category indices
        Returns:
          delta: [B, T, 99] learned residual refinement
        """
        emb = self.adavu_emb(adavu_ids)  # [B, T, emb_dim]
        x = torch.cat([pose_seq, cond_seq, emb], dim=-1).transpose(1, 2)  # [B, C, T]
        h = self.in_proj(x)
        for blk in self.blocks:
            h = torch.nn.functional.silu(h + blk(h))
        delta = self.out_proj(h).transpose(1, 2)  # [B, T, 99]
        return delta


class JointChoreoTransformerNet(nn.Module):
    """
    Hybrid Dilated Temporal Conv + Transformer Self-Attention conditional model.

    Jointly refines body landmarks (99 dims), articulated left/right hands (126 dims),
    and 52-channel ARKit facial blendshapes (52 dims) conditioned on musical beat phase,
    phrase energy, tempo, boundary mask, modality availability, and adavu class.
    """

    def __init__(
        self,
        num_adavus: int = 24,
        pose_dim: int = 99,
        hand_dim: int = 126,
        arkit_dim: int = 52,
        cond_dim: int = 8,
        emb_dim: int = 24,
        hidden_dim: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.adavu_emb = nn.Embedding(num_adavus, emb_dim)
        in_ch = pose_dim + hand_dim + arkit_dim + cond_dim + emb_dim
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        self.conv_blocks = nn.ModuleList([
            ConditionalMotionRefinerNet._res_block(hidden_dim, dilation=1),
            ConditionalMotionRefinerNet._res_block(hidden_dim, dilation=2),
            ConditionalMotionRefinerNet._res_block(hidden_dim, dilation=4),
        ])
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pose_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, pose_dim))
        self.hand_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, hand_dim))
        self.arkit_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, arkit_dim))
        for head in (self.pose_head, self.hand_head, self.arkit_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    @staticmethod
    def _sinusoidal_pe(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, seq_len, d_model, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe

    def forward(
        self,
        pose_seq: torch.Tensor,
        hand_seq: torch.Tensor,
        arkit_seq: torch.Tensor,
        cond_seq: torch.Tensor,
        adavu_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.adavu_emb(adavu_ids)
        x = torch.cat([pose_seq, hand_seq, arkit_seq, cond_seq, emb], dim=-1).transpose(1, 2)
        h = self.in_proj(x)
        for blk in self.conv_blocks:
            h = torch.nn.functional.silu(h + blk(h))
        seq = h.transpose(1, 2) + self._sinusoidal_pe(pose_seq.shape[1], h.shape[1], pose_seq.device)
        seq = self.transformer(seq)
        return self.pose_head(seq), self.hand_head(seq), self.arkit_head(seq)


def compute_beat_phase_curve(times_s: np.ndarray, beat_times_s: list[float] | np.ndarray) -> np.ndarray:
    """Compute continuous [0, 1) phase within current beat interval for each timestamp."""
    if len(beat_times_s) < 2:
        return np.zeros(len(times_s), dtype=np.float32)
    bt = np.sort(np.asarray(beat_times_s, dtype=np.float64))
    idx = np.searchsorted(bt, times_s, side="right") - 1
    idx = np.clip(idx, 0, len(bt) - 2)
    t0 = bt[idx]
    t1 = np.maximum(t0 + 1e-3, bt[idx + 1])
    phase = np.clip((times_s - t0) / (t1 - t0), 0.0, 1.0)
    return phase.astype(np.float32)


def project_limb_lengths(refined_pose: np.ndarray, ref_pose: np.ndarray) -> np.ndarray:
    """Project child limb joints to preserve exact recorded anatomical bone lengths."""
    out = refined_pose.copy()
    for p_idx, c_idx in LIMB_BONE_PAIRS:
        ref_len = np.linalg.norm(ref_pose[:, c_idx] - ref_pose[:, p_idx], axis=-1, keepdims=True)
        cur_vec = out[:, c_idx] - out[:, p_idx]
        cur_len = np.linalg.norm(cur_vec, axis=-1, keepdims=True)
        valid = (cur_len[:, 0] > 1e-4) & (ref_len[:, 0] > 1e-4)
        if np.any(valid):
            out[valid, c_idx] = out[valid, p_idx] + cur_vec[valid] * (ref_len[valid] / cur_len[valid])
    return out


class MotionRefiner:
    """Inference wrapper for conditional PyTorch Bharatanatyam motion refinement."""

    def __init__(self, model_path: Path | None = None, meta_path: Path | None = None) -> None:
        self.available = False
        self.version = MODEL_VERSION
        self.load_error: str | None = None
        self.adavu_vocab: dict[str, int] = {"<unk>": 0}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.model_type = "joint_transformer_v2"
        self.metrics: dict[str, Any] = {}

        if model_path is None or meta_path is None:
            return
        if not model_path.is_file() or not meta_path.is_file():
            self.load_error = "Motion refiner weights or metadata not found"
            return

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.adavu_vocab = {str(k): int(v) for k, v in meta.get("adavu_vocab", {"<unk>": 0}).items()}
            self.version = str(meta.get("version", MODEL_VERSION))
            self.model_type = str(meta.get("model_type", "cond_refiner_v1"))
            self.metrics = dict(meta.get("metrics", {}))
            cfg = meta.get("model_config", {})
            if self.model_type == "joint_transformer_v2":
                net: nn.Module = JointChoreoTransformerNet(
                    num_adavus=int(cfg.get("num_adavus", max(len(self.adavu_vocab), 24))),
                    pose_dim=int(cfg.get("pose_dim", 99)),
                    hand_dim=int(cfg.get("hand_dim", 126)),
                    arkit_dim=int(cfg.get("arkit_dim", 52)),
                    cond_dim=int(cfg.get("cond_dim", 8)),
                    emb_dim=int(cfg.get("emb_dim", 24)),
                    hidden_dim=int(cfg.get("hidden_dim", 192)),
                    nhead=int(cfg.get("nhead", 4)),
                    num_layers=int(cfg.get("num_layers", 2)),
                )
            else:
                net = ConditionalMotionRefinerNet(
                    num_adavus=int(cfg.get("num_adavus", max(len(self.adavu_vocab), 24))),
                    pose_dim=int(cfg.get("pose_dim", 99)),
                    cond_dim=int(cfg.get("cond_dim", 5)),
                    emb_dim=int(cfg.get("emb_dim", 16)),
                    hidden_dim=int(cfg.get("hidden_dim", 128)),
                )
            state = torch.load(str(model_path), map_location=self.device, weights_only=True)
            net.load_state_dict(state)
            net.to(self.device)
            net.eval()
            self.model = net
            self.available = True
        except (OSError, RuntimeError, ValueError) as exc:
            self.load_error = str(exc)
            self.available = False

    def refine_sequence(
        self,
        frames: list[dict[str, Any]],
        boundary_indices: list[int],
        beat_times_s: list[float],
        song_bpm: float,
        beat_energies: list[float] | None = None,
        strength: float = 0.45,
        sam_times_s: list[float] | None = None,
        cadence_times_s: list[float] | None = None,
    ) -> dict[str, Any]:
        """
        Apply learned conditional residual refinement around phrase joins and beat impulses.
        Strictly preserves stance feet, bone lengths, and never invents missing hand/face data.
        """
        if not self.available or self.model is None or len(frames) < 8:
            return {"applied": False, "mean_delta": 0.0, "refined_frames": 0}

        n = len(frames)
        poses = np.array([fr["pose_world"] for fr in frames], dtype=np.float32)  # [T, 33, 3]
        times = np.array([float(fr["t"]) for fr in frames], dtype=np.float32)
        phases = compute_beat_phase_curve(times, beat_times_s)

        # Interpolate framewise energy smoothly across beats
        if beat_energies and len(beat_energies) == len(beat_times_s) and len(beat_times_s) >= 2:
            en = np.interp(times, np.asarray(beat_times_s, dtype=np.float32), np.asarray(beat_energies, dtype=np.float32))
        else:
            en = np.full(n, 0.55, dtype=np.float32)

        # Boundary attention mask (1.0 cleanly tapering across +-8 frames around every adavu join)
        b_mask = np.zeros(n, dtype=np.float32)
        for bi in boundary_indices:
            lo = max(0, bi - 8)
            hi = min(n, bi + 9)
            for k in range(lo, hi):
                w = math.cos(((k - bi) / 9.0) * (math.pi * 0.5)) ** 2
                b_mask[k] = max(b_mask[k], float(w))

        hands = np.zeros((n, 2, 21, 3), dtype=np.float32)
        has_lh = np.zeros(n, dtype=np.float32)
        has_rh = np.zeros(n, dtype=np.float32)
        arkit = np.zeros((n, 52), dtype=np.float32)
        has_face = np.zeros(n, dtype=np.float32)
        for i, fr in enumerate(frames):
            if fr.get("left_hand_rel") is not None:
                hands[i, 0] = np.asarray(fr["left_hand_rel"], dtype=np.float32)
                has_lh[i] = 1.0
            if fr.get("right_hand_rel") is not None:
                hands[i, 1] = np.asarray(fr["right_hand_rel"], dtype=np.float32)
                has_rh[i] = 1.0
            if fr.get("face_arkit") is not None:
                arkit[i] = np.asarray(fr["face_arkit"], dtype=np.float32)
                has_face[i] = 1.0

        unk = self.adavu_vocab.get("<unk>", 0)
        adavu_ids = np.array(
            [self.adavu_vocab.get(str(fr.get("adavu", "")), unk) for fr in frames],
            dtype=np.int64,
        )

        delta_hand = None
        delta_arkit = None
        with torch.no_grad():
            p_t = torch.from_numpy(poses.reshape(1, n, 99)).to(self.device)
            a_t = torch.from_numpy(adavu_ids.reshape(1, n)).to(self.device)
            if self.model_type == "joint_transformer_v2":
                cond = np.stack(
                    [
                        np.sin(2.0 * math.pi * phases),
                        np.cos(2.0 * math.pi * phases),
                        np.clip(en, 0.0, 1.0).astype(np.float32),
                        np.full(n, float(np.clip(song_bpm / 120.0, 0.4, 2.2)), dtype=np.float32),
                        b_mask,
                        has_lh,
                        has_rh,
                        has_face,
                    ],
                    axis=-1,
                ).astype(np.float32)
                h_t = torch.from_numpy(hands.reshape(1, n, 126)).to(self.device)
                f_t = torch.from_numpy(arkit.reshape(1, n, 52)).to(self.device)
                c_t = torch.from_numpy(cond.reshape(1, n, 8)).to(self.device)
                d_p, d_h, d_f = self.model(p_t, h_t, f_t, c_t, a_t)
                delta = d_p.cpu().numpy().reshape(n, 33, 3)
                delta_hand = d_h.cpu().numpy().reshape(n, 2, 21, 3)
                delta_arkit = d_f.cpu().numpy().reshape(n, 52)
            else:
                cond = np.stack(
                    [
                        np.sin(2.0 * math.pi * phases),
                        np.cos(2.0 * math.pi * phases),
                        np.clip(en, 0.0, 1.0).astype(np.float32),
                        np.full(n, float(np.clip(song_bpm / 120.0, 0.4, 2.2)), dtype=np.float32),
                        b_mask,
                    ],
                    axis=-1,
                ).astype(np.float32)
                c_t = torch.from_numpy(cond.reshape(1, n, 5)).to(self.device)
                delta = self.model(p_t, c_t, a_t).cpu().numpy().reshape(n, 33, 3)

        # Gate refinement strongly at phrase joins + crisp Sam/cadence beat impulses, zeroing lower ankle slip
        beat_pulse = np.exp(-((np.minimum(phases, 1.0 - phases)) / 0.14) ** 2).astype(np.float32)
        sam_boost = np.zeros(n, dtype=np.float32)
        if sam_times_s:
            sam_arr = np.asarray(sam_times_s, dtype=np.float32)
            dist_sam = np.min(np.abs(times[:, None] - sam_arr[None, :]), axis=1)
            sam_boost = np.exp(-(dist_sam / 0.10) ** 2).astype(np.float32) * 0.16
        if cadence_times_s:
            cad_arr = np.asarray(cadence_times_s, dtype=np.float32)
            dist_cad = np.min(np.abs(times[:, None] - cad_arr[None, :]), axis=1)
            sam_boost = np.maximum(sam_boost, np.exp(-(dist_cad / 0.14) ** 2).astype(np.float32) * 0.22)
        weight_curve = np.clip(b_mask * 0.85 + beat_pulse * 0.22 + sam_boost, 0.0, 1.0) * float(strength)
        # Keep stance feet & ankles anchored cleanly so 0.0 ms strike alignment is untouched
        joint_gate = np.full((33, 3), 0.35, dtype=np.float32)
        joint_gate[list(UPPER_BODY_JOINTS), :] = 1.0
        joint_gate[27:33, :] = 0.0

        delta_gated = np.clip(delta, -0.09, 0.09) * weight_curve[:, None, None] * joint_gate[None, :, :]
        refined = project_limb_lengths(poses + delta_gated, poses)

        mean_delta = float(np.mean(np.linalg.norm(refined - poses, axis=-1)))
        for idx, fr in enumerate(frames):
            fr["pose_world"] = np.round(refined[idx], 4).tolist()
            if delta_hand is not None:
                if has_lh[idx] > 0.5:
                    lh_ref = hands[idx, 0] + np.clip(delta_hand[idx, 0], -0.04, 0.04) * weight_curve[idx]
                    fr["left_hand_rel"] = np.round(lh_ref, 4).tolist()
                if has_rh[idx] > 0.5:
                    rh_ref = hands[idx, 1] + np.clip(delta_hand[idx, 1], -0.04, 0.04) * weight_curve[idx]
                    fr["right_hand_rel"] = np.round(rh_ref, 4).tolist()
            if delta_arkit is not None and has_face[idx] > 0.5:
                fk_ref = np.clip(arkit[idx] + np.clip(delta_arkit[idx], -0.15, 0.15) * weight_curve[idx], 0.0, 1.0)
                fr["face_arkit"] = np.round(fk_ref, 3).tolist()

        return {
            "applied": True,
            "model": self.version,
            "device": str(self.device),
            "mean_delta_torso_units": round(mean_delta, 5),
            "refined_frames": n,
            "joint_hands_and_arkit": bool(delta_hand is not None),
        }


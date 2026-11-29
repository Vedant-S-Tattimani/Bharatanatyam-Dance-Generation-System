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
MODEL_VERSION = "nritya-cond-refiner-v1"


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
        self.model: ConditionalMotionRefinerNet | None = None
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
            self.metrics = dict(meta.get("metrics", {}))
            cfg = meta.get("model_config", {})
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

        unk = self.adavu_vocab.get("<unk>", 0)
        adavu_ids = np.array(
            [self.adavu_vocab.get(str(fr.get("adavu", "")), unk) for fr in frames],
            dtype=np.int64,
        )

        with torch.no_grad():
            p_t = torch.from_numpy(poses.reshape(1, n, 99)).to(self.device)
            c_t = torch.from_numpy(cond.reshape(1, n, 5)).to(self.device)
            a_t = torch.from_numpy(adavu_ids.reshape(1, n)).to(self.device)
            delta = self.model(p_t, c_t, a_t).cpu().numpy().reshape(n, 33, 3)

        # Gate refinement strongly at phrase joins + crisp beat accents, zeroing lower ankle slip
        beat_pulse = np.exp(-((np.minimum(phases, 1.0 - phases)) / 0.14) ** 2).astype(np.float32)
        weight_curve = np.clip(b_mask * 0.85 + beat_pulse * 0.25, 0.0, 1.0) * float(strength)
        # Keep stance feet & ankles anchored cleanly so 0.0 ms strike alignment is untouched
        joint_gate = np.full((33, 3), 0.35, dtype=np.float32)
        joint_gate[list(UPPER_BODY_JOINTS), :] = 1.0
        joint_gate[27:33, :] = 0.0

        delta_gated = np.clip(delta, -0.09, 0.09) * weight_curve[:, None, None] * joint_gate[None, :, :]
        refined = project_limb_lengths(poses + delta_gated, poses)

        mean_delta = float(np.mean(np.linalg.norm(refined - poses, axis=-1)))
        for idx, fr in enumerate(frames):
            fr["pose_world"] = np.round(refined[idx], 4).tolist()

        return {
            "applied": True,
            "model": self.version,
            "device": str(self.device),
            "mean_delta_torso_units": round(mean_delta, 5),
            "refined_frames": n,
        }


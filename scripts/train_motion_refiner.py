"""Train JointChoreoTransformerNet (v2) on RTX 4060 GPU over all extracted catalogue phrases.

Trains a hybrid Dilated Temporal Conv + Transformer Self-Attention conditional model
over synchronized body landmarks (99d), articulated hands (126d), and 52-channel
ARKit facial blendshapes (52d), conditioned on musical beat phase, energy, tempo,
transition mask, modality masks, and adavu class embedding.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.motion.refiner import (  # noqa: E402
    LIMB_BONE_PAIRS,
    MODEL_VERSION,
    JointChoreoTransformerNet,
    compute_beat_phase_curve,
)


def _limb_lengths_torch(pose_seq: torch.Tensor) -> torch.Tensor:
    p = pose_seq.view(pose_seq.shape[0], pose_seq.shape[1], 33, 3)
    return torch.stack([torch.linalg.norm(p[:, :, b] - p[:, :, a], dim=-1) for a, b in LIMB_BONE_PAIRS], dim=-1)


def build_joint_windows(
    catalogue_path: Path,
    seq_len: int = 48,
    stride: int = 6,
) -> dict[str, Any]:
    catalogue = json.loads(catalogue_path.read_text(encoding="utf-8"))
    units = [u for u in catalogue.get("units", []) if u.get("confirmed", True)] or catalogue.get("units", [])
    adavu_names = sorted({str(u["adavu"]) for u in units})
    vocab = {"<unk>": 0, **{name: i + 1 for i, name in enumerate(adavu_names)}}

    motion_cache: dict[str, dict[str, Any]] = {}
    audio_cache: dict[str, dict[str, Any]] = {}

    clean_p, corrupt_p = [], []
    clean_h, corrupt_h = [], []
    clean_f, corrupt_f = [], []
    cond_seqs, adavu_seqs, mask_seqs = [], [], []
    h_mask_seqs, f_mask_seqs = [], []

    rng = np.random.default_rng(42)

    for u in units:
        mrel = str(u["motion_path"])
        stem = str(u["source_stem"])
        if mrel not in motion_cache:
            mp = ROOT / mrel
            if not mp.is_file():
                continue
            motion_cache[mrel] = json.loads(mp.read_text(encoding="utf-8"))
        if stem not in audio_cache:
            ap = ROOT / "data" / "audio" / f"{stem}_analysis.json"
            audio_cache[stem] = json.loads(ap.read_text(encoding="utf-8")) if ap.is_file() else {}

        frames = motion_cache[mrel].get("frames", [])
        s0, e0 = int(u["start_frame"]), int(u["end_frame"])
        sub = [fr for fr in frames[s0 : e0 + 1] if fr.get("valid") and fr.get("pose_world")]
        if len(sub) < seq_len:
            continue

        L = len(sub)
        poses = np.array([fr["pose_world"] for fr in sub], dtype=np.float32)
        hands = np.zeros((L, 2, 21, 3), dtype=np.float32)
        has_lh = np.zeros(L, dtype=np.float32)
        has_rh = np.zeros(L, dtype=np.float32)
        arkit = np.zeros((L, 52), dtype=np.float32)
        has_face = np.zeros(L, dtype=np.float32)
        for i, fr in enumerate(sub):
            if fr.get("left_hand_rel") is not None:
                hands[i, 0] = np.asarray(fr["left_hand_rel"], dtype=np.float32)
                has_lh[i] = 1.0
            if fr.get("right_hand_rel") is not None:
                hands[i, 1] = np.asarray(fr["right_hand_rel"], dtype=np.float32)
                has_rh[i] = 1.0
            if fr.get("face_arkit") is not None:
                arkit[i] = np.asarray(fr["face_arkit"], dtype=np.float32)
                has_face[i] = 1.0

        times = np.array([float(fr["t"]) for fr in sub], dtype=np.float32)
        a_info = audio_cache.get(stem, {})
        beats_s = [float(b["time_s"]) for b in a_info.get("beats", [])]
        bpm = float(a_info.get("bpm_median") or 100.0)
        phases = compute_beat_phase_curve(times, beats_s)
        aid = vocab.get(str(u["adavu"]), 0)
        energy = float(np.clip(u.get("mean_energy", 0.6), 0.1, 1.0))

        for start in range(0, L - seq_len + 1, stride):
            sl = slice(start, start + seq_len)
            wp = poses[sl].copy()
            wh = hands[sl].copy()
            wf = arkit[sl].copy()
            hl_w = has_lh[sl]
            hr_w = has_rh[sl]
            hf_w = has_face[sl]
            ph_w = phases[sl]

            g0 = int(rng.integers(14, 20))
            g1 = g0 + int(rng.integers(8, 14))
            cp = wp.copy()
            ch = wh.copy()
            cf = wf.copy()
            for k in range(g0, g1):
                alpha = (k - (g0 - 1)) / float(g1 - g0 + 1)
                cp[k] = (1.0 - alpha) * wp[g0 - 1] + alpha * wp[g1]
                if hl_w[g0 - 1] > 0.5 and hl_w[g1] > 0.5 and hl_w[k] > 0.5:
                    ch[k, 0] = (1.0 - alpha) * wh[g0 - 1, 0] + alpha * wh[g1, 0]
                if hr_w[g0 - 1] > 0.5 and hr_w[g1] > 0.5 and hr_w[k] > 0.5:
                    ch[k, 1] = (1.0 - alpha) * wh[g0 - 1, 1] + alpha * wh[g1, 1]
                if hf_w[g0 - 1] > 0.5 and hf_w[g1] > 0.5 and hf_w[k] > 0.5:
                    cf[k] = (1.0 - alpha) * wf[g0 - 1] + alpha * wf[g1]

            cp += rng.normal(0.0, 0.004, size=cp.shape).astype(np.float32)
            ch[:, 0] += rng.normal(0.0, 0.003, size=ch[:, 0].shape).astype(np.float32) * hl_w[:, None, None]
            ch[:, 1] += rng.normal(0.0, 0.003, size=ch[:, 1].shape).astype(np.float32) * hr_w[:, None, None]
            cf += rng.normal(0.0, 0.015, size=cf.shape).astype(np.float32) * hf_w[:, None]
            cf = np.clip(cf, 0.0, 1.0) * hf_w[:, None]

            bmask = np.zeros(seq_len, dtype=np.float32)
            for k in range(max(0, g0 - 3), min(seq_len, g1 + 3)):
                bmask[k] = 1.0 if g0 <= k < g1 else 0.45

            cond = np.stack(
                [
                    np.sin(2.0 * math.pi * ph_w),
                    np.cos(2.0 * math.pi * ph_w),
                    np.full(seq_len, energy, dtype=np.float32),
                    np.full(seq_len, float(np.clip(bpm / 120.0, 0.4, 2.2)), dtype=np.float32),
                    bmask,
                    hl_w,
                    hr_w,
                    hf_w,
                ],
                axis=-1,
            ).astype(np.float32)

            clean_p.append(wp.reshape(seq_len, 99))
            corrupt_p.append(cp.reshape(seq_len, 99))
            clean_h.append(wh.reshape(seq_len, 126))
            corrupt_h.append(ch.reshape(seq_len, 126))
            clean_f.append(wf)
            corrupt_f.append(cf)
            cond_seqs.append(cond)
            adavu_seqs.append(np.full(seq_len, aid, dtype=np.int64))
            mask_seqs.append(bmask)
            h_mask_seqs.append(np.stack([hl_w, hr_w], axis=-1).astype(np.float32))
            f_mask_seqs.append(hf_w.astype(np.float32))

    return {
        "clean_p": np.stack(clean_p),
        "corrupt_p": np.stack(corrupt_p),
        "clean_h": np.stack(clean_h),
        "corrupt_h": np.stack(corrupt_h),
        "clean_f": np.stack(clean_f),
        "corrupt_f": np.stack(corrupt_f),
        "cond": np.stack(cond_seqs),
        "adavu_ids": np.stack(adavu_seqs),
        "bmask": np.stack(mask_seqs),
        "hmask": np.stack(h_mask_seqs),
        "fmask": np.stack(f_mask_seqs),
        "vocab": vocab,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    args = parser.parse_args()

    cat_path = ROOT / "data" / "catalogue" / "catalogue.json"
    ds = build_joint_windows(cat_path)
    n_total = len(ds["clean_p"])
    vocab = ds["vocab"]
    print(f"Built {n_total} joint 48-frame windows across {len(vocab) - 1} adavus (hand_cov={ds['hmask'].mean():.3f}, arkit_cov={ds['fmask'].mean():.3f})")

    perm = np.random.default_rng(42).permutation(n_total)
    n_train = int(0.85 * n_total)
    tr_idx, va_idx = perm[:n_train], perm[n_train:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {MODEL_VERSION} (joint_transformer_v2) on device={device} (train={len(tr_idx)}, val={len(va_idx)})...")

    def mk_loader(idx: np.ndarray, shuffle: bool) -> DataLoader:
        t_ds = TensorDataset(
            torch.from_numpy(ds["clean_p"][idx]),
            torch.from_numpy(ds["corrupt_p"][idx]),
            torch.from_numpy(ds["clean_h"][idx]),
            torch.from_numpy(ds["corrupt_h"][idx]),
            torch.from_numpy(ds["clean_f"][idx]),
            torch.from_numpy(ds["corrupt_f"][idx]),
            torch.from_numpy(ds["cond"][idx]),
            torch.from_numpy(ds["adavu_ids"][idx]),
            torch.from_numpy(ds["bmask"][idx]),
            torch.from_numpy(ds["hmask"][idx]),
            torch.from_numpy(ds["fmask"][idx]),
        )
        return DataLoader(t_ds, batch_size=args.batch_size, shuffle=shuffle)

    tr_loader = mk_loader(tr_idx, shuffle=True)
    va_loader = mk_loader(va_idx, shuffle=False)

    cfg = {
        "num_adavus": max(24, len(vocab) + 2),
        "pose_dim": 99,
        "hand_dim": 126,
        "arkit_dim": 52,
        "cond_dim": 8,
        "emb_dim": 24,
        "hidden_dim": 192,
        "nhead": 4,
        "num_layers": 2,
    }
    model = JointChoreoTransformerNet(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    huber = nn.SmoothL1Loss(beta=0.02, reduction="none")

    best_val = float("inf")
    best_state = None
    baseline_val = 0.0
    hand_val = 0.0
    arkit_val = 0.0

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for clp, cop, clh, coh, clf, cof, cd, ad, mk, hm, fm in tr_loader:
            clp, cop = clp.to(device), cop.to(device)
            clh, coh = clh.to(device), coh.to(device)
            clf, cof = clf.to(device), cof.to(device)
            cd, ad, mk, hm, fm = cd.to(device), ad.to(device), mk.to(device), hm.to(device), fm.to(device)

            dp, dh, df = model(cop, coh, cof, cd, ad)
            pred_p = cop + dp
            pred_h = coh + dh
            pred_f = torch.clamp(cof + df, 0.0, 1.0)

            w = 0.25 + 4.75 * mk.unsqueeze(-1)
            l_pos = (huber(pred_p, clp) * w).mean()
            l_vel = huber(pred_p[:, 1:] - pred_p[:, :-1], clp[:, 1:] - clp[:, :-1]).mean()
            l_bone = nn.functional.l1_loss(_limb_lengths_torch(pred_p), _limb_lengths_torch(clp))

            # Hand loss strictly masked onto frames with real detections
            hw = torch.cat([hm[:, :, 0:1].expand(-1, -1, 63), hm[:, :, 1:2].expand(-1, -1, 63)], dim=-1) * w
            l_hand = (huber(pred_h, clh) * hw).sum() / hw.sum().clamp(min=1.0)

            # Face ARKit loss strictly masked onto frames with real FaceLandmarker detections
            fw = fm.unsqueeze(-1) * w
            l_arkit = (huber(pred_f, clf) * fw).sum() / fw.sum().clamp(min=1.0)

            loss = l_pos + 0.5 * l_vel + 0.25 * l_bone + 0.65 * l_hand + 0.35 * l_arkit
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item()) * len(clp)
        sched.step()

        model.eval()
        va_p, va_b, va_h, va_f, cnt_h, cnt_f = 0.0, 0.0, 0.0, 0.0, 0, 0
        with torch.no_grad():
            for clp, cop, clh, coh, clf, cof, cd, ad, mk, hm, fm in va_loader:
                clp, cop = clp.to(device), cop.to(device)
                clh, coh = clh.to(device), coh.to(device)
                clf, cof = clf.to(device), cof.to(device)
                cd, ad, mk, hm, fm = cd.to(device), ad.to(device), mk.to(device), hm.to(device), fm.to(device)

                dp, dh, df = model(cop, coh, cof, cd, ad)
                pred_p = cop + dp
                pred_h = coh + dh
                pred_f = torch.clamp(cof + df, 0.0, 1.0)

                m = mk > 0.5
                p_err = torch.linalg.norm((pred_p - clp).view(clp.shape[0], clp.shape[1], 33, 3), dim=-1)[m].mean()
                b_err = torch.linalg.norm((cop - clp).view(cop.shape[0], cop.shape[1], 33, 3), dim=-1)[m].mean()
                va_p += float(p_err.item()) * len(clp)
                va_b += float(b_err.item()) * len(clp)

                hm_both = ((hm.sum(dim=-1) > 0.5) & m)
                if hm_both.any():
                    va_h += float(torch.abs(pred_h - clh)[hm_both].mean().item())
                    cnt_h += 1
                fm_m = (fm > 0.5) & m
                if fm_m.any():
                    va_f += float(torch.abs(pred_f - clf)[fm_m].mean().item())
                    cnt_f += 1

        va_err = va_p / max(1, len(va_idx))
        baseline_val = va_b / max(1, len(va_idx))
        cur_hand_val = va_h / max(1, cnt_h)
        cur_arkit_val = va_f / max(1, cnt_f)
        if va_err < best_val:
            best_val = va_err
            hand_val = cur_hand_val
            arkit_val = cur_arkit_val
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 40, args.epochs):
            print(
                f"  Epoch {ep:02d}/{args.epochs} | loss={tr_loss / max(1, len(tr_idx)):.5f} | "
                f"pose_mpjpe={va_err:.5f} (base={baseline_val:.5f}) | hand_mae={cur_hand_val:.5f} | arkit_mae={cur_arkit_val:.5f}"
            )

    out_pt = ROOT / "models" / "motion_refiner.pt"
    out_meta = ROOT / "models" / "motion_refiner.json"
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(out_pt))
    meta = {
        "version": MODEL_VERSION,
        "model_type": "joint_transformer_v2",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "device_trained": str(device),
        "n_windows": n_total,
        "model_config": cfg,
        "adavu_vocab": vocab,
        "metrics": {
            "val_masked_mpjpe_torso": round(best_val, 5),
            "corrupted_baseline_mpjpe_torso": round(baseline_val, 5),
            "relative_error_reduction_pct": round((1.0 - best_val / max(1e-6, baseline_val)) * 100.0, 2),
            "val_hand_mae_torso": round(hand_val, 5),
            "val_arkit_mae": round(arkit_val, 5),
        },
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_pt} & {out_meta} -> metrics={meta['metrics']}")


if __name__ == "__main__":
    main()

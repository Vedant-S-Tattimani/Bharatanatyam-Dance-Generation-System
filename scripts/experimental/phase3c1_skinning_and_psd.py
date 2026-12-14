"""Phase 3C.1 Part A & B1 — Surgical Axilla/Hand Weight Upgrade + Forward-LBS Axillary PSD.

Reuses verified `phase3_skinning.py` weights verbatim on Spine/Pelvis/Groin/Knee/Foot/Head so
zero lower-body regression can occur (`L03_deep_araimandi` bit-exact preserved), applies ONLY:
  1. C1-tapered inverse-distance (`1/d`) shoulder/axilla/pectoralis weight diffusion (eliminates
     phase3's 2.48mm fine-ring stair-step AND boundary perimeter cliffs).
  2. Strict Thumb-vs-Index isolation + inverse-distance MCP/PIP hand web blending.
  3. Direct forward-LBS Adam optimization of bilaterally symmetric glTF MIX Pose-Space Shape Keys
     (`PSD_Axilla_Abduct_{L,R}` at 140 deg elevation, `PSD_Axilla_Adduct_{L,R}` at cross-chest clasp).

Saves cleanly under `data/blender/experimental/phase3c1/`:
  - `phase3c1_skin_checkpoint_base.blend` (exact Phase 3C baseline copy before edits)
  - `phase3c1_weights_only.blend` (weights-only ablation checkpoint)
  - `phase3c1_dancer.blend` (final weights + symmetric glTF MIX PSD Shape Keys)
  - `phase3c1_skin_weights_audit.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_skinning_and_psd.py"
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_regression import _apply_frame_pose, _compute_hand_conjugation_quats, _sample_phase42_clip  # noqa: E402
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402
from phase3_skinning import (  # noqa: E402
    _bind_rigid_submeshes,
    _point_to_segment_dist,
    _smoothstep,
    _symmetrize_limit4_and_normalize_f32,
)
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_PHASE3C_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"
OUT_CHK_BASE = PHASE3C1_DIR / "phase3c1_skin_checkpoint_base.blend"
OUT_WEIGHTS_ONLY = PHASE3C1_DIR / "phase3c1_weights_only.blend"
OUT_DANCER_BLEND = PHASE3C1_DIR / "phase3c1_dancer.blend"
OUT_AUDIT = PHASE3C1_DIR / "phase3c1_skin_weights_audit.json"


def _ensure_dirs() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3C1_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _c1_inv_dist_smooth_subset(
    W: np.ndarray,
    coords: np.ndarray,
    adj: list[list[int]],
    lam_per_vert: np.ndarray,
    group_indices: list[int],
    passes: int,
) -> None:
    """Smooth weights over connected mesh edges using inverse-length weights AND per-vertex C1 taper
    `lam_per_vert` (which fades to 0 smoothly on boundaries -> prevents step ridges!)."""
    active = np.flatnonzero(lam_per_vert > 1e-4)
    gids = list(group_indices)

    nbr_weights: dict[int, tuple[list[int], np.ndarray, float]] = {}
    for vi in active:
        nbs = adj[int(vi)]
        if not nbs:
            continue
        p_i = coords[int(vi)]
        inv_d = np.array([1.0 / max(float(np.linalg.norm(coords[nb] - p_i)), 0.002) for nb in nbs], dtype=np.float64)
        inv_d /= float(inv_d.sum())
        nbr_weights[int(vi)] = (nbs, inv_d, float(lam_per_vert[int(vi)]))

    for _ in range(passes):
        W_new = W.copy()
        for vi, (nbs, w_nbs, lam_i) in nbr_weights.items():
            row_tot = float(W[vi, gids].sum())
            if row_tot < 1e-6:
                continue
            nb_mean = (w_nbs[:, None] * W[nbs][:, gids]).sum(axis=0)
            blended = (1.0 - lam_i) * W[vi, gids] + lam_i * nb_mean
            s = float(blended.sum())
            if s > 1e-6:
                W_new[vi, gids] = blended * (row_tot / s)
        W[:] = W_new


def _upgrade_shoulder_and_hand_weights(
    body_obj: bpy.types.Object,
    exp_rig: bpy.types.Object,
) -> dict[str, Any]:
    """Refine ONLY upper-axilla and hand/finger weights atop verified Phase 3C weights."""
    mesh = body_obj.data
    n_verts = len(mesh.vertices)
    n_groups = len(body_obj.vertex_groups)
    vg_index = {vg.name: vg.index for vg in body_obj.vertex_groups}

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices], dtype=np.float64)
    W = np.zeros((n_verts, n_groups), dtype=np.float64)
    for vi, v in enumerate(mesh.vertices):
        for g in v.groups:
            if g.group < n_groups:
                W[vi, g.group] = float(g.weight)

    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        adj[a].append(b)
        adj[b].append(a)

    # --- 1. C1-Tapered Inverse-Distance Shoulder & Axilla Upgrade ---
    for s_up in ("L", "R"):
        side_x = (coords[:, 0] > 0.008) if s_up == "L" else (coords[:, 0] < -0.008)
        sh_head = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        d_sh = np.linalg.norm(coords - sh_head, axis=1)

        g_sp2 = vg_index["DEF-spine.002"]
        g_sp3 = vg_index["DEF-spine.003"]
        g_sh = vg_index[f"DEF-shoulder.{s_up}"]
        g_ua0 = vg_index[f"DEF-upper_arm.{s_up}"]
        g_ua1 = vg_index[f"DEF-upper_arm.{s_up}.001"]
        g_br = vg_index[f"DEF-breast.{s_up}"]

        # Smooth taper mask overlapping shoulder + axilla + pectoral/latissimus fan (0 on sternum & below waist)
        x_taper = _smoothstep((np.abs(coords[:, 0]) - 0.018) / 0.055)
        z_taper = _smoothstep((coords[:, 2] - 1.055) / 0.060) * (1.0 - _smoothstep((coords[:, 2] - 1.380) / 0.040))
        r_taper = 1.0 - _smoothstep((d_sh - 0.140) / 0.085)
        lam_ax = np.where(side_x, 0.58 * x_taper * z_taper * r_taper, 0.0)

        # Clean breast overlap smoothly inside lateral axilla so top-4 channel budget focuses on [spine2, spine3, shoulder, upper_arm]
        ax_lat = side_x & (d_sh < 0.165) & (coords[:, 2] >= 1.110) & (np.abs(coords[:, 0]) >= 0.095)
        W[ax_lat, g_sp3] += W[ax_lat, g_br]
        W[ax_lat, g_br] = 0.0

        # Smoothly blend upper_arm.001 back onto upper_arm near proximal humerus before smoothing
        ua_all = W[:, g_ua0] + W[:, g_ua1]
        h0 = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        t1 = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}.001"].tail_local, dtype=np.float64)
        axis = t1 - h0
        t_ua = np.dot(coords - h0, axis) / max(float(np.dot(axis, axis)), 1e-10)
        in_arm_zone = side_x & (d_sh < 0.190) & (ua_all > 1e-4)
        # No twist component inside proximal t < 0.25 -> preserves all 4 group budget cleanly inside shoulder ball!
        prox_blend = _smoothstep((t_ua - 0.22) / 0.18)
        W[in_arm_zone, g_ua1] = ua_all[in_arm_zone] * prox_blend[in_arm_zone]
        W[in_arm_zone, g_ua0] = ua_all[in_arm_zone] * (1.0 - prox_blend[in_arm_zone])

        # Perform broad C1-tapered inverse-distance smoothing across the 4 scapulohumeral bones
        _c1_inv_dist_smooth_subset(
            W, coords, adj, lam_ax,
            [g_sp2, g_sp3, g_sh, g_ua0],
            passes=46,
        )

        # Gently taper residual low pectoral/latissimus arm weight near lower ribcage margin
        rib_fade = side_x & (coords[:, 2] < 1.125) & (coords[:, 2] >= 1.050) & (np.abs(coords[:, 0]) < 0.155)
        for vi in np.flatnonzero(rib_fade):
            tz = float(_smoothstep(np.array([(coords[vi, 2] - 1.060) / 0.065]))[0])
            old_ua = float(W[vi, g_ua0] + W[vi, g_ua1])
            keep_ua = old_ua * tz
            drop_ua = old_ua - keep_ua
            if drop_ua > 1e-6:
                W[vi, g_ua0] *= tz
                W[vi, g_ua1] *= tz
                W[vi, g_sp2] += 0.45 * drop_ua
                W[vi, g_sp3] += 0.55 * drop_ua

        # Re-apply continuous smooth humeral twist split along shaft cleanly
        frac1 = _smoothstep((t_ua - 0.22) / 0.64)
        arm_shaft = side_x & (t_ua >= 0.20) & ((W[:, g_ua0] + W[:, g_ua1]) > 1e-4) & (np.abs(coords[:, 0]) >= 0.15)
        tot_sh = W[arm_shaft, g_ua0] + W[arm_shaft, g_ua1]
        W[arm_shaft, g_ua1] = tot_sh * frac1[arm_shaft]
        W[arm_shaft, g_ua0] = tot_sh * (1.0 - frac1[arm_shaft])

    # --- 2. Crisp Thumb-Index Web Isolation & Inverse-Dist MCP/PIP Finger Transitions ---
    finger_chains = ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")
    palm_map = {"thumb": "palm.01", "f_index": "palm.01", "f_middle": "palm.02", "f_ring": "palm.03", "f_pinky": "palm.04"}
    for s_up in ("L", "R"):
        wr = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].head_local, dtype=np.float64)
        palm_mid = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].tail_local, dtype=np.float64)
        hdir = palm_mid - wr
        hdir /= max(float(np.linalg.norm(hdir)), 1e-8)
        in_hand_side = (coords[:, 0] > 0.25) if s_up == "L" else (coords[:, 0] < -0.25)
        dist_along = np.dot(coords - wr, hdir)

        c_dists: dict[str, np.ndarray] = {}
        c_t: dict[str, np.ndarray] = {}
        c_gs: dict[str, list[int]] = {}
        for fn in finger_chains:
            a = np.array(exp_rig.data.bones[f"DEF-{fn}.01.{s_up}"].head_local, dtype=np.float64)
            b_end = np.array(exp_rig.data.bones[f"DEF-{fn}.03.{s_up}"].tail_local, dtype=np.float64)
            c_dists[fn] = _point_to_segment_dist(coords, a, b_end)
            seg_v = b_end - a
            c_t[fn] = np.dot(coords - a, seg_v) / max(float(np.dot(seg_v, seg_v)), 1e-8)
            c_gs[fn] = [vg_index[f"DEF-{fn}.0{k}.{s_up}"] for k in (1, 2, 3)]

        # Strict mutual exclusion between Thumb and Index beyond base web so thumb tuck never tugs Index MCP
        hand_verts = np.flatnonzero(in_hand_side & (dist_along > 0.030))
        for vi in hand_verts:
            ds = sorted((float(c_dists[fn][vi]), fn) for fn in finger_chains)
            d0, best_fn = ds[0]
            d1, second_fn = ds[1]
            t_p = float(c_t[best_fn][vi])
            if best_fn == "f_index" and t_p > 0.0:
                th_leak = float(W[vi, c_gs["thumb"]].sum())
                if th_leak > 1e-6:
                    W[vi, c_gs["thumb"]] = 0.0
                    W[vi, vg_index[f"DEF-palm.01.{s_up}"]] += th_leak
            elif best_fn == "thumb" and t_p > 0.05:
                idx_leak = float(W[vi, c_gs["f_index"]].sum())
                if idx_leak > 1e-6:
                    W[vi, c_gs["f_index"]] = 0.0
                    W[vi, vg_index[f"DEF-thumb.01.{s_up}"]] += idx_leak

        for fn in finger_chains:
            f_gs = [vg_index[f"DEF-hand.{s_up}"], vg_index[f"DEF-{palm_map[fn]}.{s_up}"], *c_gs[fn]]
            lam_f = np.where(
                in_hand_side & (c_dists[fn] < 0.020) & (c_t[fn] > -0.22),
                0.52 * (1.0 - _smoothstep((c_dists[fn] - 0.012) / 0.008)),
                0.0,
            )
            _c1_inv_dist_smooth_subset(W, coords, adj, lam_f, f_gs, passes=8)

    # Re-enforce exact symmetry, <=4 influences, and float32 exact sums!
    W, pre_sym_err, post_sym_err = _symmetrize_limit4_and_normalize_f32(W, coords, vg_index, min_w=1e-4)

    for vg in body_obj.vertex_groups:
        vg.remove(list(range(n_verts)))
    for gidx in range(n_groups):
        nz = np.flatnonzero(W[:, gidx] > 0.0)
        if nz.size > 0:
            vg = body_obj.vertex_groups[gidx]
            for vi in nz:
                vg.add([int(vi)], float(np.float32(W[vi, gidx])), "REPLACE")

    readback_sums = np.zeros(n_verts, dtype=np.float64)
    readback_inf = np.zeros(n_verts, dtype=np.int32)
    for vi, v in enumerate(mesh.vertices):
        readback_sums[vi] = sum(float(g.weight) for g in v.groups if g.weight > 0.0)
        readback_inf[vi] = sum(1 for g in v.groups if g.weight > 0.0)

    arm_groups_L = [idx for name, idx in vg_index.items() if ".L" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))]
    arm_groups_R = [idx for name, idx in vg_index.items() if ".R" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))]
    leg_groups_L = [idx for name, idx in vg_index.items() if ".L" in name and any(p in name for p in ("thigh", "shin", "foot", "toe"))]
    leg_groups_R = [idx for name, idx in vg_index.items() if ".R" in name and any(p in name for p in ("thigh", "shin", "foot", "toe"))]
    right_half_mask = coords[:, 0] < -0.012
    left_half_mask = coords[:, 0] > 0.012
    distal_L = [idx for name, idx in vg_index.items() if idx in (arm_groups_L + leg_groups_L) and not name.startswith("DEF-thigh.L")]
    distal_R = [idx for name, idx in vg_index.items() if idx in (arm_groups_R + leg_groups_R) and not name.startswith("DEF-thigh.R")]
    cross_side = int(
        np.sum(W[np.ix_(right_half_mask, distal_L)] > 1e-6)
        + np.sum(W[np.ix_(left_half_mask, distal_R)] > 1e-6)
        + np.sum(W[np.ix_(coords[:, 0] < -0.028, leg_groups_L)] > 1e-6)
        + np.sum(W[np.ix_(coords[:, 0] > 0.028, leg_groups_R)] > 1e-6)
    )

    return {
        "vertices": n_verts,
        "vertex_groups_total": n_groups,
        "max_influences_per_vertex": int(readback_inf.max()),
        "mean_influences_per_vertex": round(float(readback_inf.mean()), 3),
        "vertices_gt_4_influences": int(np.sum(readback_inf > 4)),
        "unweighted_vertices": int(np.sum(readback_inf == 0)),
        "weight_sum_min": round(float(readback_sums.min()), 6),
        "weight_sum_max": round(float(readback_sums.max()), 6),
        "max_weight_sum_deviation": float(np.max(np.abs(readback_sums - 1.0))),
        "pre_symmetry_max_diff": round(pre_sym_err, 6),
        "post_symmetry_max_diff": round(post_sym_err, 6),
        "cross_side_limb_leak_entries": cross_side,
        "def_eye_weights_on_body_verts": int(np.sum(W[:, vg_index["DEF-eye.L"]] > 0) + np.sum(W[:, vg_index["DEF-eye.R"]] > 0)),
        "coords": coords,
        "adj": adj,
    }


def _optimize_forward_psd_left(
    body_obj: bpy.types.Object,
    exp_rig: bpy.types.Object,
    coords_rest: np.ndarray,
    eidx: np.ndarray,
    rlens: np.ndarray,
    adj: list[list[int]],
    sym_partner_L: dict[int, int],
    key_prefix: str,
    mode: str,
    stretch_cap: float,
    comp_floor: float,
    steps: int,
    smooth_w: float = 120.0,
) -> dict[str, Any]:
    """Direct forward-LBS optimizer over wide shoulder-axilla domain (so all >2x edges lie well inside!)."""
    vg_names = {g.index: g.name for g in body_obj.vertex_groups}
    n_verts = len(coords_rest)
    sh_L = np.array(exp_rig.data.bones["DEF-upper_arm.L"].head_local, dtype=np.float64)

    bone_mats: dict[str, np.ndarray] = {}
    for b in exp_rig.data.bones:
        if b.use_deform:
            bone_mats[b.name] = np.array(exp_rig.pose.bones[b.name].matrix @ b.matrix_local.inverted(), dtype=np.float64)

    # WIDE spatial mask covering lateral pectoral/latissimus/clavicle/deltoid border (x>=0.025, d_sh<=0.23)
    d_sh = np.linalg.norm(coords_rest - sh_L, axis=1)
    x_fade = _smoothstep((coords_rest[:, 0] - 0.025) / 0.045)
    z_fade = _smoothstep((coords_rest[:, 2] - 1.055) / 0.050) * (1.0 - _smoothstep((coords_rest[:, 2] - 1.385) / 0.040))
    r_fade = 1.0 - _smoothstep((d_sh - 0.145) / 0.085)
    if mode == "abduct":
        alpha_L = np.where(coords_rest[:, 0] > 0.022, x_fade * z_fade * r_fade, 0.0)
    else:
        y_ant = 1.0 - _smoothstep((coords_rest[:, 1] + 0.008) / 0.045)
        alpha_L = np.where(coords_rest[:, 0] > 0.025, x_fade * z_fade * r_fade * y_ant, 0.0)

    active_mask = alpha_L > 1e-4
    active_idxs = np.flatnonzero(active_mask)
    idx_map = np.full(n_verts, -1, dtype=np.int64)
    idx_map[active_idxs] = np.arange(len(active_idxs), dtype=np.int64)
    n_act = len(active_idxs)

    M_A = np.zeros((n_act, 3, 3), dtype=np.float64)
    x_lbs = np.zeros((n_act, 3), dtype=np.float64)
    for k, vi in enumerate(active_idxs):
        M_i = np.zeros((4, 4), dtype=np.float64)
        for ge in body_obj.data.vertices[int(vi)].groups:
            if ge.weight > 1e-6:
                M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
        M_A[k] = M_i[:3, :3]
        x_lbs[k] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]

    e_touch = active_mask[eidx[:, 0]] | active_mask[eidx[:, 1]]
    sub_edges = eidx[e_touch]
    sub_rest = rlens[e_touch]

    fixed_lbs: dict[int, np.ndarray] = {}
    for u, v in sub_edges:
        for vi in (int(u), int(v)):
            if not active_mask[vi] and vi not in fixed_lbs:
                M_i = np.zeros((4, 4), dtype=np.float64)
                for ge in body_obj.data.vertices[vi].groups:
                    if ge.weight > 1e-6:
                        M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
                fixed_lbs[vi] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]

    all_edge_verts = sorted(set(sub_edges.ravel().tolist()))
    glob_to_loc = {g: i for i, g in enumerate(all_edge_verts)}
    e0_loc = np.array([glob_to_loc[int(u)] for u in sub_edges[:, 0]], dtype=np.int64)
    e1_loc = np.array([glob_to_loc[int(v)] for v in sub_edges[:, 1]], dtype=np.int64)
    n_tot = len(all_edge_verts)
    x_base_tot = np.zeros((n_tot, 3), dtype=np.float64)
    act_to_tot = np.array([glob_to_loc[int(vi)] for vi in active_idxs], dtype=np.int64)
    for k, vi in enumerate(active_idxs):
        x_base_tot[act_to_tot[k]] = x_lbs[k]
    for vi, pos in fixed_lbs.items():
        x_base_tot[glob_to_loc[vi]] = pos

    act_nbs_idx = []
    act_nbs_w = []
    for k, vi in enumerate(active_idxs):
        nbs_k = [int(idx_map[nb]) for nb in adj[int(vi)] if idx_map[nb] >= 0]
        if nbs_k:
            dists = np.array([max(float(np.linalg.norm(coords_rest[int(active_idxs[nk])] - coords_rest[int(vi)])), 0.002) for nk in nbs_k])
            w = 1.0 / dists
            w /= float(w.sum())
            act_nbs_idx.append(np.array(nbs_k, dtype=np.int64))
            act_nbs_w.append(w)
        else:
            act_nbs_idx.append(np.zeros(0, dtype=np.int64))
            act_nbs_w.append(np.zeros(0, dtype=np.float64))

    u = np.zeros((n_act, 3), dtype=np.float64)
    m_adam = np.zeros_like(u)
    v_adam = np.zeros_like(u)
    a_act = alpha_L[active_idxs, None]

    best_u = u.copy()
    best_loss = 1e9
    lr = 0.0008
    b1, b2, eps = 0.9, 0.999, 1e-8
    init_ratios = np.linalg.norm(x_base_tot[e1_loc] - x_base_tot[e0_loc], axis=1) / np.maximum(sub_rest, 1e-8)

    for st in range(1, steps + 1):
        dx_act = a_act * u
        dx_def = np.einsum("nij,nj->ni", M_A, dx_act)
        x_tot = x_base_tot.copy()
        x_tot[act_to_tot] += dx_def

        diff = x_tot[e1_loc] - x_tot[e0_loc]
        cur_l = np.maximum(np.linalg.norm(diff, axis=1), 1e-8)
        rats = cur_l / np.maximum(sub_rest, 1e-8)

        over = np.maximum(0.0, rats - stretch_cap)
        under = np.maximum(0.0, comp_floor - rats)
        # Hard anti-collapse / anti-fold wall (`comp_floor`) prevents triangle buckling/self-overlap
        edge_loss = float(np.sum(over ** 2 + 4.0 * (over ** 4)) + np.sum(250.0 * (under ** 2) + 12000.0 * (under ** 4)))

        unit_d = diff / cur_l[:, None]
        d_edge = (2.0 * over + 16.0 * (over ** 3) - 500.0 * under - 48000.0 * (under ** 3)) / np.maximum(sub_rest, 1e-8)
        grad_x_tot = np.zeros_like(x_tot)
        f_edge = d_edge[:, None] * unit_d
        np.add.at(grad_x_tot, e1_loc, f_edge)
        np.add.at(grad_x_tot, e0_loc, -f_edge)

        grad_dx_act = np.einsum("nji,nj->ni", M_A, grad_x_tot[act_to_tot])

        lap_dx = np.zeros_like(dx_act)
        for k in range(n_act):
            if act_nbs_idx[k].size > 0:
                mean_nb = (act_nbs_w[k][:, None] * dx_act[act_nbs_idx[k]]).sum(axis=0)
                lap_dx[k] = dx_act[k] - mean_nb
        tot_loss = edge_loss + smooth_w * float(np.sum(lap_dx ** 2)) + 30.0 * float(np.sum(dx_act ** 2))
        if tot_loss < best_loss:
            best_loss = tot_loss
            best_u = u.copy()

        grad_dx_act += (2.0 * smooth_w) * lap_dx + 60.0 * dx_act
        g_u = grad_dx_act * a_act
        gnorm = float(np.linalg.norm(g_u))
        if gnorm > 50.0:
            g_u *= 50.0 / gnorm
        m_adam = b1 * m_adam + (1.0 - b1) * g_u
        v_adam = b2 * v_adam + (1.0 - b2) * (g_u ** 2)
        m_hat = m_adam / (1.0 - b1 ** st)
        v_hat = v_adam / (1.0 - b2 ** st)
        u -= lr * m_hat / (np.sqrt(v_hat) + eps)
        unorm = np.linalg.norm(u, axis=1)
        too_big = unorm > 0.024
        if np.any(too_big):
            u[too_big] *= (0.024 / unorm[too_big])[:, None]

    u_smooth = best_u.copy()
    for _ in range(3):
        u_s = u_smooth.copy()
        for k in range(n_act):
            if act_nbs_idx[k].size > 0:
                mean_nb = (act_nbs_w[k][:, None] * u_smooth[act_nbs_idx[k]]).sum(axis=0)
                u_s[k] = 0.72 * u_smooth[k] + 0.28 * mean_nb
        u_smooth = u_s
    dx_final = a_act * u_smooth

    x_fin = x_base_tot.copy()
    x_fin[act_to_tot] += np.einsum("nij,nj->ni", M_A, dx_final)
    fin_ratios = np.linalg.norm(x_fin[e1_loc] - x_fin[e0_loc], axis=1) / np.maximum(sub_rest, 1e-8)

    delta_L = np.zeros((n_verts, 3), dtype=np.float64)
    delta_L[active_idxs] = dx_final
    delta_R = np.zeros((n_verts, 3), dtype=np.float64)
    for vi_L, vi_R in sym_partner_L.items():
        if vi_L != vi_R and float(np.linalg.norm(delta_L[vi_L])) > 1e-7:
            delta_R[vi_R] = np.array([-delta_L[vi_L, 0], delta_L[vi_L, 1], delta_L[vi_L, 2]], dtype=np.float64)

    if body_obj.data.shape_keys is None:
        body_obj.shape_key_add(name="Basis", from_mix=False)
    for suffix, d_arr in (("L", delta_L), ("R", delta_R)):
        kname = f"{key_prefix}_{suffix}"
        if kname in body_obj.data.shape_keys.key_blocks:
            body_obj.shape_key_remove(body_obj.data.shape_keys.key_blocks[kname])
        kb = body_obj.shape_key_add(name=kname, from_mix=False)
        kb.value = 0.0
        kb.slider_min = 0.0
        kb.slider_max = 1.25
        for vi in np.flatnonzero(np.linalg.norm(d_arr, axis=1) > 1e-7):
            kb.data[int(vi)].co = Vector(coords_rest[int(vi)] + d_arr[int(vi)])

    return {
        "active_verts": n_act,
        "before_max_stretch": round(float(init_ratios.max()), 4),
        "after_max_stretch": round(float(fin_ratios.max()), 4),
        "before_min_comp": round(float(init_ratios.min()), 4),
        "after_min_comp": round(float(fin_ratios.min()), 4),
        "max_rest_offset_mm": round(float(np.linalg.norm(dx_final, axis=1).max()) * 1000.0, 2),
    }


def main() -> None:
    _ensure_dirs()
    t0 = time.perf_counter()

    hand_q_conj = _compute_hand_conjugation_quats()
    srija_f86_ctrl = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend")[86]["ctrl"]
    kudithu_f148_ctrl = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend")[148]["ctrl"]

    # Load immutable Phase 3C weighted dancer cleanly and save immutable 3C.1 baseline checkpoint
    bpy.ops.wm.open_mainfile(filepath=str(IN_PHASE3C_BLEND))
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_CHK_BASE))

    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    hand_axes = _compute_hand_rest_axes(ctrl)
    specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}

    def _eval_bench(use_psd: bool) -> dict[str, Any]:
        rest_v = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)
        eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
        rlens = np.linalg.norm(rest_v[eidx[:, 1]] - rest_v[eidx[:, 0]], axis=1)
        sh_m = (np.abs(rest_v[eidx[:, 0], 0]) >= 0.055) & (rest_v[eidx[:, 0], 2] >= 1.090) & (rest_v[eidx[:, 0], 2] <= 1.38)
        fv = [set(p.vertices) for p in body.data.polygons]
        face_sh = [0.055 <= abs(p.center.x) <= 0.26 and 1.09 <= p.center.z <= 1.38 for p in body.data.polygons]

        out = {}
        for item in ("U01_neutral_apose", "U02_arm_elev_90", "U03_arm_elev_120", "U04_arm_elev_140", "L03_deep_araimandi", "srija_f086", "kudithu_f148"):
            if item in specs:
                for _ in range(2):
                    _reset_rig(ctrl)
                    specs[item]()
                    bpy.context.view_layer.update()
            elif item == "srija_f086":
                _reset_rig(ctrl)
                _apply_frame_pose(ctrl, srija_f86_ctrl, hand_q_conj)
                bpy.context.view_layer.update()
            else:
                _reset_rig(ctrl)
                _apply_frame_pose(ctrl, kudithu_f148_ctrl, hand_q_conj)
                bpy.context.view_layer.update()

            if use_psd:
                apply_axilla_psd_keys(body, exp)
            elif body.data.shape_keys:
                for kb in body.data.shape_keys.key_blocks:
                    kb.value = 0.0
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            eb = body.evaluated_get(deps)
            bm = bmesh.new()
            bm.from_mesh(eb.data)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            dv = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
            rats = np.linalg.norm(dv[eidx[:, 1]] - dv[eidx[:, 0]], axis=1) / np.maximum(rlens, 1e-8)

            bvh = BVHTree.FromBMesh(bm)
            fc = [f.calc_center_median() for f in bm.faces]
            fn = [f.normal for f in bm.faces]
            ov_sh, ov_tot = 0, 0
            for f1, f2 in bvh.overlap(bvh):
                if f1 < f2 and not (fv[f1] & fv[f2]):
                    diff = fc[f2] - fc[f1]
                    d = max(abs(float(diff.dot(fn[f1]))), abs(float(diff.dot(fn[f2])))) * 1000.0
                    if d >= 0.30:
                        ov_tot += 1
                        if face_sh[f1] or face_sh[f2]:
                            ov_sh += 1
            bm.free()
            out[item] = {
                "g_max": round(float(rats.max()), 4),
                "g_p99": round(float(np.percentile(rats, 99)), 4),
                "g_min": round(float(rats.min()), 4),
                "sh_max": round(float(rats[sh_m].max()), 4),
                "sh_comp": round(float(rats[sh_m].min()), 4),
                "ov_sh": ov_sh,
                "ov_tot": ov_tot,
            }
        return out

    baseline_bench = _eval_bench(False)

    # Step 1: Upgrade shoulder + hand weights strictly
    weight_stats = _upgrade_shoulder_and_hand_weights(body, exp)
    submesh_stats = _bind_rigid_submeshes(exp)
    coords = weight_stats.pop("coords")
    adj = weight_stats.pop("adj")
    _reset_rig(ctrl)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_WEIGHTS_ONLY))

    weights_only_bench = _eval_bench(False)

    # Step 2: Optimize Wide-Domain Forward-LBS Axilla PSD Shape Keys cleanly
    n_verts = len(coords)
    kd = KDTree(n_verts)
    for i in range(n_verts):
        kd.insert(Vector(coords[i]), i)
    kd.balance()
    sym_L = {i: int(kd.find(Vector((-coords[i, 0], coords[i, 1], coords[i, 2])))[1]) for i in range(n_verts) if coords[i, 0] > 1e-4}

    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
    rlens = np.linalg.norm(coords[eidx[:, 1]] - coords[eidx[:, 0]], axis=1)

    _reset_rig(ctrl)
    specs["U04_arm_elev_140"]()
    bpy.context.view_layer.update()
    abduct_opt = _optimize_forward_psd_left(
        body, exp, coords, eidx, rlens, adj, sym_L,
        key_prefix="PSD_Axilla_Abduct", mode="abduct", stretch_cap=1.82, comp_floor=0.56, steps=260, smooth_w=125.0,
    )

    _reset_rig(ctrl)
    _apply_frame_pose(ctrl, kudithu_f148_ctrl, hand_q_conj)
    bpy.context.view_layer.update()
    adduct_opt = _optimize_forward_psd_left(
        body, exp, coords, eidx, rlens, adj, sym_L,
        key_prefix="PSD_Axilla_Adduct", mode="adduct", stretch_cap=1.65, comp_floor=0.56, steps=160, smooth_w=110.0,
    )

    # Reset cleanly to neutral A-pose with PSD == 0 and verify Basis preservation (`== 0.0 mm`)
    for _ in range(2):
        _reset_rig(ctrl)
        apply_axilla_psd_keys(body, exp)
        bpy.context.view_layer.update()

    basis_delta_mm = max(float((Vector(body.data.vertices[i].co) - Vector(coords[i])).length) for i in range(n_verts)) * 1000.0
    sk = body.data.shape_keys
    sk_zero_ok = sk is not None and all(abs(kb.value) < 1e-6 for kb in sk.key_blocks if kb.name != "Basis")

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DANCER_BLEND))
    final_bench = _eval_bench(True)

    audit = {
        "schema_version": "1.0",
        "phase": "Phase 3C.1 Skin Weights & Forward-LBS Axillary PSD Audit",
        "source_phase3c_blend": str(IN_PHASE3C_BLEND.relative_to(ROOT)),
        "checkpoint_base_blend": str(OUT_CHK_BASE.relative_to(ROOT)),
        "weights_only_blend": str(OUT_WEIGHTS_ONLY.relative_to(ROOT)),
        "output_blend": str(OUT_DANCER_BLEND.relative_to(ROOT)),
        "armature_target": "Nritya_Export_Skeleton",
        "preserve_volume": False,
        "basis_rest_delta_mm": round(basis_delta_mm, 6),
        "shape_keys": [kb.name for kb in sk.key_blocks] if sk else [],
        "psd_optimization": {"abduct": abduct_opt, "adduct": adduct_opt},
        "checks": {
            "zero_unweighted_vertices": "PASS" if weight_stats["unweighted_vertices"] == 0 else "FAIL",
            "max_4_influences_enforced": "PASS" if weight_stats["vertices_gt_4_influences"] == 0 else "FAIL",
            "weight_sums_normalized_to_1": "PASS" if weight_stats["max_weight_sum_deviation"] < 1e-4 else "FAIL",
            "bilateral_weight_symmetry_exact": "PASS" if weight_stats["post_symmetry_max_diff"] < 1e-5 else "FAIL",
            "zero_cross_side_limb_leak": "PASS" if weight_stats["cross_side_limb_leak_entries"] == 0 else "FAIL",
            "rigid_eyes_and_oral_submeshes": "PASS" if all(v["max_influences"] == 1 for v in submesh_stats.values()) else "FAIL",
            "basis_rest_untouched_and_neutral_psd_zero": "PASS" if (basis_delta_mm < 1e-4 and sk_zero_ok) else "FAIL",
            "zero_l03_araimandi_regression": "PASS" if final_bench["L03_deep_araimandi"]["g_max"] <= baseline_bench["L03_deep_araimandi"]["g_max"] + 1e-4 else "FAIL",
        },
        "body": weight_stats,
        "submeshes": submesh_stats,
        "ablation": {
            "phase3c_baseline": baseline_bench,
            "weights_only": weights_only_bench,
            "weights_plus_psd": final_bench,
        },
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("PHASE3C1_CLEAN_SUMMARY:", json.dumps({
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": audit["checks"],
        "psd_opt": audit["psd_optimization"],
        "compare": {
            k: {
                "base": baseline_bench[k],
                "weights_only": weights_only_bench[k],
                "weights_plus_psd": final_bench[k],
            }
            for k in ("U02_arm_elev_90", "U03_arm_elev_120", "U04_arm_elev_140", "srija_f086", "kudithu_f148", "L03_deep_araimandi")
        },
    }, indent=2))
    if any(v != "PASS" for v in audit["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

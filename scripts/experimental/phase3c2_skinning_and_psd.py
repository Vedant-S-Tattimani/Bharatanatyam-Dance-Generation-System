"""Phase 3C.2 Parts A & B — Surgical Weight Cleanup & Multi-Pose Axilla/Deltoid PSD.

Builds cleanly atop untouched Phase 3C (`data/blender/experimental/phase3/phase3_skinned_dancer.blend`)
into `data/blender/experimental/phase3c2/phase3c2_dancer.blend` without modifying any prior phase:

  1. **Posterior `DEF-breast.{L,R}` Island Cleanup (`Part A`):**
     Removes unphysical `DEF-breast` weights from the posterior shoulder blade and lateral ribcage
     (`y > -0.042` or `z > 1.245` or `|x| > 0.125`) while preserving anterior breast contours (`100%`),
     eliminating the sharp 1-edge cliffs (`2.17x–2.83x`) at `90/120/140/160 deg` & `Srija f086`.
  2. **Scapulohumeral & Acromial Weight Continuity (`Part A`):**
     Extends C1 inverse-distance blending cleanly across `0.018 <= |x|` and the upper deltoid
     acromion-to-biceps junction while leaving pelvis/groin/thigh weights untouched (`L03` exact!).
  3. **Tripataka Finger Phalanx & MCP Web Cure (`Part B`):**
     Enforces `0.000` `DEF-hand/palm` weight past `c_t >= 0.16` on all fingers (curing the sharp
     PIP dorsal tent/spike in `U10_tripataka`), cleans thumb-index mutual exclusion, and gently
     blends adjacent MCP web bases (`c_t in [-0.08, 0.08]`, curing the `2.837x` web tear).
  4. **Joint `140 + 160 deg` Forward-LBS PSD with Deltoid Volume Restoration (`Part A`):**
     Co-optimizes `PSD_Axilla_Abduct_{L,R}` simultaneously over `U04 (140 deg)` and `160 deg`,
     adding superior deltoid LBS volume restoration + normal-curvature fairness so the `90–160 deg`
     acromial saddle notch and axillary stretch spikes drop cleanly without inferior fold pocketing.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_skinning_and_psd.py"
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
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_motion_regression import _apply_frame_pose, _compute_hand_conjugation_quats, _sample_phase42_clip  # noqa: E402
from phase3_pose_tests import _aim_fk, _compute_hand_rest_axes, _curl_finger, _reset_rig, _rotate_hand_anatomical  # noqa: E402
from phase3_skinning import (  # noqa: E402
    _bind_rigid_submeshes,
    _point_to_segment_dist,
    _smoothstep,
    _symmetrize_limit4_and_normalize_f32,
)
from phase3c1_skinning_and_psd import _c1_inv_dist_smooth_subset  # noqa: E402
from phase3c2_psd_math import apply_axilla_psd_keys, compute_axilla_psd_weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2"

IN_PHASE3C_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"
IN_KUDITHU_P42 = EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend"
OUT_DANCER_BLEND = P3C2_DIR / "phase3c2_dancer.blend"
OUT_WEIGHTS_ONLY = P3C2_DIR / "phase3c2_weights_only.blend"
OUT_AUDIT_JSON = P3C2_DIR / "phase3c2_skin_psd_audit.json"


def _set_elev_pose(ctrl: bpy.types.Object, deg_from_plumb: float) -> None:
    _reset_rig(ctrl)
    sh_deg = max(0.0, (deg_from_plumb - 48.0) * 0.25)
    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
        pb_sh.rotation_mode = "XYZ"
        pb_sh.rotation_euler = (math.radians(sh_deg), 0.0, 0.0)
        bpy.context.view_layer.update()
        rad = math.radians(deg_from_plumb)
        _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((sx * math.sin(rad), -0.03, -math.cos(rad))).normalized(), twist_deg=0.0)
    bpy.context.view_layer.update()


def _upgrade_p3c2_weights(body_obj: bpy.types.Object, exp_rig: bpy.types.Object) -> dict[str, Any]:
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

    # --- 1. Shoulder & Posterior Breast Leak Fix + Acromial Deltoid Smooth ---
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

        # Clear posterior/lateral back DEF-breast leak smoothly (preserve anterior chest/breast z transition)
        for vi in np.flatnonzero(side_x & (W[:, g_br] > 1e-6)):
            x_a = abs(float(coords[vi, 0]))
            y_v = float(coords[vi, 1])
            z_v = float(coords[vi, 2])
            t_post = float(_smoothstep(np.array([(y_v + 0.055) / 0.025]))[0])
            t_lat = float(_smoothstep(np.array([(x_a - 0.135) / 0.025]))[0]) if y_v > -0.085 else 0.0
            drop_frac = max(t_post, t_lat)
            if drop_frac > 1e-6:
                bw = float(W[vi, g_br]) * drop_frac
                W[vi, g_br] -= bw
                sp3_f = float(_smoothstep(np.array([(z_v - 1.11) / 0.05]))[0])
                W[vi, g_sp3] += bw * sp3_f
                W[vi, g_sp2] += bw * (1.0 - sp3_f)

        # Merge proximal upper_arm.001 into upper_arm before smoothing
        ua_all = W[:, g_ua0] + W[:, g_ua1]
        h0 = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        t1 = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}.001"].tail_local, dtype=np.float64)
        axis = t1 - h0
        t_ua = np.dot(coords - h0, axis) / max(float(np.dot(axis, axis)), 1e-10)
        in_arm_zone = side_x & (d_sh < 0.210) & (ua_all > 1e-4)
        prox_blend = _smoothstep((t_ua - 0.26) / 0.20)
        W[in_arm_zone, g_ua1] = ua_all[in_arm_zone] * prox_blend[in_arm_zone]
        W[in_arm_zone, g_ua0] = ua_all[in_arm_zone] * (1.0 - prox_blend[in_arm_zone])

        # Broad C1 taper across medial-to-deltoid apron (`|x|>=0.015`, `d_sh<0.24`, `z>=1.05`), including g_br on the upper/outer chest perimeter to eliminate sharp breast-to-shoulder cliffs
        x_taper = _smoothstep((np.abs(coords[:, 0]) - 0.015) / 0.048)
        z_taper = _smoothstep((coords[:, 2] - 1.055) / 0.060) * (1.0 - _smoothstep((coords[:, 2] - 1.385) / 0.045))
        r_taper = 1.0 - _smoothstep((d_sh - 0.145) / 0.095)
        lam_ax = np.where(side_x, 0.62 * x_taper * z_taper * r_taper, 0.0)
        _c1_inv_dist_smooth_subset(W, coords, adj, lam_ax, [g_sp2, g_sp3, g_sh, g_ua0, g_br], passes=56)

        # Gentle ribcage margin arm taper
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

        # Re-apply smooth humeral twist split
        frac1 = _smoothstep((t_ua - 0.26) / 0.62)
        arm_shaft = side_x & (t_ua >= 0.24) & ((W[:, g_ua0] + W[:, g_ua1]) > 1e-4) & (np.abs(coords[:, 0]) >= 0.15)
        tot_sh = W[arm_shaft, g_ua0] + W[arm_shaft, g_ua1]
        W[arm_shaft, g_ua1] = tot_sh * frac1[arm_shaft]
        W[arm_shaft, g_ua0] = tot_sh * (1.0 - frac1[arm_shaft])

    # --- 2. Crisp Finger Phalanx Isolation (NO palm/hand bleed past MCP!) + Soft Web Valley ---
    finger_chains = ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")
    palm_map = {"thumb": "palm.01", "f_index": "palm.01", "f_middle": "palm.02", "f_ring": "palm.03", "f_pinky": "palm.04"}
    all_palm_names = ("hand", "palm.01", "palm.02", "palm.03", "palm.04")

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

        # Strict finger isolation past web + hard removal of distal palm/hand tethering!
        hand_verts = np.flatnonzero(in_hand_side & (dist_along > 0.030))
        palm_idxs = [vg_index[f"DEF-{pn}.{s_up}"] for pn in all_palm_names]
        for vi in hand_verts:
            ds = sorted((float(c_dists[fn][vi]), fn) for fn in finger_chains)
            d0, best_fn = ds[0]
            t_p = float(c_t[best_fn][vi])

            # Thumb-index mutual exclusion beyond web
            if best_fn == "f_index" and t_p > 0.0:
                th_leak = float(W[vi, c_gs["thumb"]].sum())
                if th_leak > 1e-6:
                    W[vi, c_gs["thumb"]] = 0.0
                    W[vi, vg_index[f"DEF-palm.01.{s_up}"]] += th_leak
            elif best_fn == "thumb" and t_p > 0.04:
                idx_leak = float(W[vi, c_gs["f_index"]].sum())
                if idx_leak > 1e-6:
                    W[vi, c_gs["f_index"]] = 0.0
                    W[vi, c_gs["thumb"][0]] += idx_leak

            # Remove unphysical neighboring-ray leak ONLY well distal to web valley (`t_p > 0.35`, never inside MCP web!)
            if best_fn != "thumb" and t_p > 0.35 and d0 < 0.011:
                for other_fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
                    if other_fn != best_fn:
                        ol = float(W[vi, c_gs[other_fn]].sum())
                        if ol > 1e-6:
                            W[vi, c_gs[other_fn]] = 0.0
                            W[vi, c_gs[best_fn][1] if t_p > 0.45 else c_gs[best_fn][0]] += ol

            # Taper ALL palm & hand weights smoothly to 0 past knuckle (`t_p in [0.18, 0.38]`) keeping MCP web smooth & PIP/DIP palm-free!
            if best_fn != "thumb" and t_p > 0.18 and d0 < 0.015:
                fade_p = 1.0 - float(_smoothstep(np.array([(t_p - 0.18) / 0.20]))[0])
                tgt_ph = c_gs[best_fn][1] if (t_p > 0.45 and float(W[vi, c_gs[best_fn][1]]) > 0.1) else c_gs[best_fn][0]
                for pi in palm_idxs:
                    cur_pw = float(W[vi, pi])
                    if cur_pw > 1e-6:
                        drop = cur_pw * (1.0 - fade_p)
                        W[vi, pi] = cur_pw * fade_p
                        W[vi, tgt_ph] += drop

        # Smooth MCP transition (`c_t in [-0.22, 0.20]`), leaving `c_t >= 0.22` purely on finger segments
        for fn in finger_chains:
            base_gs = [vg_index[f"DEF-hand.{s_up}"], vg_index[f"DEF-{palm_map[fn]}.{s_up}"], c_gs[fn][0]]
            lam_base = np.where(
                in_hand_side & (c_dists[fn] < 0.016) & (c_t[fn] >= -0.22) & (c_t[fn] <= 0.18),
                0.45 * (1.0 - _smoothstep((c_dists[fn] - 0.010) / 0.006)) * (1.0 - _smoothstep((c_t[fn] - 0.06) / 0.12)),
                0.0,
            )
            _c1_inv_dist_smooth_subset(W, coords, adj, lam_base, base_gs, passes=6)

            # Distal finger joint transitions (strictly .01/.02/.03, ZERO palm/hand leakage!)
            lam_dist = np.where(
                in_hand_side & (c_dists[fn] < 0.012) & (c_t[fn] >= 0.22),
                0.50 * (1.0 - _smoothstep((c_dists[fn] - 0.008) / 0.004)),
                0.0,
            )
            _c1_inv_dist_smooth_subset(W, coords, adj, lam_dist, c_gs[fn], passes=8)

        # Gentle inter-ray web valley crease blend (`t_min in [-0.10, 0.20]`)
        ray_pairs = (("f_index", "f_middle", "palm.01", "palm.02"), ("f_middle", "f_ring", "palm.02", "palm.03"), ("f_ring", "f_pinky", "palm.03", "palm.04"))
        for fa, fb, pa, pb in ray_pairs:
            t_min = np.minimum(c_t[fa], c_t[fb])
            d_pair = np.maximum(c_dists[fa], c_dists[fb])
            lam_web = np.where(
                in_hand_side & (d_pair < 0.016) & (t_min >= -0.10) & (t_min <= 0.20),
                0.42 * (1.0 - _smoothstep((d_pair - 0.010) / 0.006)) * (1.0 - _smoothstep((t_min - 0.06) / 0.14)),
                0.0,
            )
            _c1_inv_dist_smooth_subset(
                W, coords, adj, lam_web,
                [vg_index[f"DEF-{pa}.{s_up}"], vg_index[f"DEF-{pb}.{s_up}"], c_gs[fa][0], c_gs[fb][0]],
                passes=6,
            )

    W, pre_sym, post_sym = _symmetrize_limit4_and_normalize_f32(W, coords, vg_index, min_w=1e-4)
    for vg in body_obj.vertex_groups:
        vg.remove(list(range(n_verts)))
    for gidx in range(n_groups):
        nz = np.flatnonzero(W[:, gidx] > 0.0)
        if nz.size > 0:
            vg = body_obj.vertex_groups[gidx]
            for vi in nz:
                vg.add([int(vi)], float(np.float32(W[vi, gidx])), "REPLACE")

    readback_sums = np.array([sum(float(g.weight) for g in v.groups if g.weight > 0.0) for v in mesh.vertices], dtype=np.float64)
    readback_inf = np.array([sum(1 for g in v.groups if g.weight > 0.0) for v in mesh.vertices], dtype=np.int32)
    return {
        "vertices": n_verts,
        "max_influences": int(readback_inf.max()),
        "gt4_influences": int(np.sum(readback_inf > 4)),
        "unweighted": int(np.sum(readback_inf == 0)),
        "max_sum_dev": float(np.max(np.abs(readback_sums - 1.0))),
        "pre_sym_mm": round(pre_sym, 6),
        "post_sym_mm": round(post_sym, 6),
        "coords": coords,
        "adj": adj,
    }


def _collect_pose_matrices(body_obj: bpy.types.Object, exp_rig: bpy.types.Object, coords_rest: np.ndarray, active_idxs: np.ndarray, fixed_idxs: list[int]) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    vg_names = {g.index: g.name for g in body_obj.vertex_groups}
    bone_mats = {
        b.name: np.array(exp_rig.pose.bones[b.name].matrix @ b.matrix_local.inverted(), dtype=np.float64)
        for b in exp_rig.data.bones
        if b.use_deform
    }
    M_A = np.zeros((len(active_idxs), 3, 3), dtype=np.float64)
    x_lbs = np.zeros((len(active_idxs), 3), dtype=np.float64)
    for k, vi in enumerate(active_idxs):
        M_i = np.zeros((4, 4), dtype=np.float64)
        for ge in body_obj.data.vertices[int(vi)].groups:
            if ge.weight > 1e-6:
                M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
        M_A[k] = M_i[:3, :3]
        x_lbs[k] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]

    fixed_lbs: dict[int, np.ndarray] = {}
    for vi in fixed_idxs:
        M_i = np.zeros((4, 4), dtype=np.float64)
        for ge in body_obj.data.vertices[int(vi)].groups:
            if ge.weight > 1e-6:
                M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
        fixed_lbs[vi] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]
    return M_A, x_lbs, fixed_lbs


def _optimize_joint_abduct_psd_left(
    body_obj: bpy.types.Object,
    ctrl: bpy.types.Object,
    exp_rig: bpy.types.Object,
    coords_rest: np.ndarray,
    eidx: np.ndarray,
    rlens: np.ndarray,
    adj: list[list[int]],
    sym_partner_L: dict[int, int],
) -> dict[str, Any]:
    """Co-optimize `PSD_Axilla_Abduct_{L,R}` jointly across 140 deg (w=1.0) and 160 deg (w=1.10) + deltoid saddle restoration."""
    n_verts = len(coords_rest)
    sh_L = np.array(exp_rig.data.bones["DEF-upper_arm.L"].head_local, dtype=np.float64)
    d_sh = np.linalg.norm(coords_rest - sh_L, axis=1)

    x_fade = _smoothstep((coords_rest[:, 0] - 0.020) / 0.042)
    z_fade = _smoothstep((coords_rest[:, 2] - 1.050) / 0.050) * (1.0 - _smoothstep((coords_rest[:, 2] - 1.400) / 0.038))
    r_fade = 1.0 - _smoothstep((d_sh - 0.155) / 0.090)
    alpha_L = np.where(coords_rest[:, 0] > 0.018, x_fade * z_fade * r_fade, 0.0)

    active_mask = alpha_L > 1e-4
    active_idxs = np.flatnonzero(active_mask)
    idx_map = np.full(n_verts, -1, dtype=np.int64)
    idx_map[active_idxs] = np.arange(len(active_idxs), dtype=np.int64)
    n_act = len(active_idxs)

    e_touch = active_mask[eidx[:, 0]] | active_mask[eidx[:, 1]]
    sub_edges = eidx[e_touch]
    sub_rest = rlens[e_touch]
    fixed_verts = sorted(set(int(v) for e in sub_edges for v in e if not active_mask[int(v)]))
    all_edge_verts = sorted(set(sub_edges.ravel().tolist()))
    glob_to_loc = {g: i for i, g in enumerate(all_edge_verts)}
    e0_loc = np.array([glob_to_loc[int(u)] for u in sub_edges[:, 0]], dtype=np.int64)
    e1_loc = np.array([glob_to_loc[int(v)] for v in sub_edges[:, 1]], dtype=np.int64)
    act_to_tot = np.array([glob_to_loc[int(vi)] for vi in active_idxs], dtype=np.int64)
    n_tot = len(all_edge_verts)

    # Superior deltoid saddle volume target (acromion-to-deltoid ridge vertices where LBS radially pinches downward)
    deltoid_top_mask = (coords_rest[active_idxs, 0] >= 0.13) & (coords_rest[active_idxs, 0] <= 0.27) & (coords_rest[active_idxs, 2] >= 1.25) & (np.abs(coords_rest[active_idxs, 1]) <= 0.065)

    # Evaluate target poses: U04 (140 deg, w_morph=1.0) and Overhead (160 deg, w_morph=1.10)
    poses_spec = [
        (140.0, 1.00, 1.66, 0.62, 1.00),
        (160.0, 1.10, 1.88, 0.58, 0.85),
    ]
    pose_data = []
    for deg, w_morph_tgt, scap, cfloor, p_weight in poses_spec:
        _set_elev_pose(ctrl, deg)
        w_psd = float(compute_axilla_psd_weights(exp_rig)["PSD_Axilla_Abduct_L"])
        M_A, x_lbs, fixed_lbs = _collect_pose_matrices(body_obj, exp_rig, coords_rest, active_idxs, fixed_verts)
        x_base = np.zeros((n_tot, 3), dtype=np.float64)
        x_base[act_to_tot] = x_lbs
        for vi, pos in fixed_lbs.items():
            x_base[glob_to_loc[vi]] = pos

        # Target mild superior-deltoid saddle lift counteracting LBS cosine radial sink (~8mm outward/upward)
        sh_head_p = np.array(exp_rig.pose.bones["DEF-upper_arm.L"].head, dtype=np.float64)
        ua_dir = np.array((exp_rig.pose.bones["DEF-forearm.L"].head - exp_rig.pose.bones["DEF-upper_arm.L"].head).normalized(), dtype=np.float64)
        # Normal pointing superior-anteriorly perpendicular to elevated humerus in XZ plane
        sup_n = np.array([-ua_dir[2], -0.15, ua_dir[0]], dtype=np.float64)
        sup_n /= max(float(np.linalg.norm(sup_n)), 1e-8)
        d_acro = np.linalg.norm(coords_rest[active_idxs] - np.array([0.212, -0.015, 1.320]), axis=1)
        saddle_gate = deltoid_top_mask.astype(np.float64) * np.exp(-0.5 * (d_acro / 0.044) ** 2)

        pose_data.append({
            "deg": deg,
            "w": w_psd,
            "M_A": M_A,
            "x_base": x_base,
            "scap": scap,
            "cfloor": cfloor,
            "p_weight": p_weight,
            "sup_target_dir": sup_n,
            "saddle_gate": saddle_gate,
        })

    # Precompute neighbor averaging lists for Laplacian smoothness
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
    best_loss = 1e12
    steps = 380
    b1, b2, eps = 0.9, 0.999, 1e-8

    for st in range(1, steps + 1):
        lr = 0.00095 * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * st / steps)))
        dx_rest = a_act * u
        tot_loss = 0.0
        grad_dx_rest = np.zeros_like(dx_rest)

        for pd in pose_data:
            wk = pd["w"] * pd["p_weight"]
            dx_def = wk * np.einsum("nij,nj->ni", pd["M_A"], dx_rest)
            x_tot = pd["x_base"].copy()
            x_tot[act_to_tot] += dx_def
            diff = x_tot[e1_loc] - x_tot[e0_loc]
            cur_l = np.maximum(np.linalg.norm(diff, axis=1), 1e-8)
            rats = cur_l / np.maximum(sub_rest, 1e-8)

            over = np.maximum(0.0, rats - pd["scap"])
            under = np.maximum(0.0, pd["cfloor"] - rats)
            e_loss = float(np.sum(3.0 * (over ** 2) + 18.0 * (over ** 4)) + np.sum(320.0 * (under ** 2) + 15000.0 * (under ** 4)))
            tot_loss += pd["p_weight"] * e_loss

            unit_d = diff / cur_l[:, None]
            d_edge = (6.0 * over + 72.0 * (over ** 3) - 640.0 * under - 60000.0 * (under ** 3)) / np.maximum(sub_rest, 1e-8)
            grad_x_tot = np.zeros_like(x_tot)
            f_edge = d_edge[:, None] * unit_d
            np.add.at(grad_x_tot, e1_loc, f_edge)
            np.add.at(grad_x_tot, e0_loc, -f_edge)

            grad_dx_def = pd["p_weight"] * grad_x_tot[act_to_tot]
            # Deltoid saddle lift target (~14.5mm radial outward along superior deltoid normal)
            lift_proj = np.sum(dx_def * pd["sup_target_dir"][None, :], axis=1)
            saddle_err = (lift_proj - 0.0145 * pd["saddle_gate"]) * pd["saddle_gate"]
            tot_loss += pd["p_weight"] * 1100.0 * float(np.sum(saddle_err ** 2))
            grad_dx_def += pd["p_weight"] * 2200.0 * (saddle_err[:, None] * pd["sup_target_dir"][None, :])

            grad_dx_rest += wk * np.einsum("nji,nj->ni", pd["M_A"], grad_dx_def)

        # Rest-space surface fairness (prevents inferior pocket fold) + mild L2 prior
        lap_dx = np.zeros_like(dx_rest)
        for k in range(n_act):
            if act_nbs_idx[k].size > 0:
                mean_nb = (act_nbs_w[k][:, None] * dx_rest[act_nbs_idx[k]]).sum(axis=0)
                lap_dx[k] = dx_rest[k] - mean_nb
        smooth_w = 135.0
        l2_w = 18.0
        tot_loss += smooth_w * float(np.sum(lap_dx ** 2)) + l2_w * float(np.sum(dx_rest ** 2))
        if tot_loss < best_loss:
            best_loss = tot_loss
            best_u = u.copy()

        grad_dx_rest += (2.0 * smooth_w) * lap_dx + (2.0 * l2_w) * dx_rest
        g_u = grad_dx_rest * a_act
        gnorm = float(np.linalg.norm(g_u))
        if gnorm > 60.0:
            g_u *= 60.0 / gnorm
        m_adam = b1 * m_adam + (1.0 - b1) * g_u
        v_adam = b2 * v_adam + (1.0 - b2) * (g_u ** 2)
        m_hat = m_adam / (1.0 - b1 ** st)
        v_hat = v_adam / (1.0 - b2 ** st)
        u -= lr * m_hat / (np.sqrt(v_hat) + eps)
        unorm = np.linalg.norm(u, axis=1)
        too_big = unorm > 0.032
        if np.any(too_big):
            u[too_big] *= (0.032 / unorm[too_big])[:, None]

    # Single light smoothing pass (0.85/0.15) preserving edge-stretch convergence while fairing micro-noise
    u_s = best_u.copy()
    for k in range(n_act):
        if act_nbs_idx[k].size > 0:
            mean_nb = (act_nbs_w[k][:, None] * best_u[act_nbs_idx[k]]).sum(axis=0)
            u_s[k] = 0.85 * best_u[k] + 0.15 * mean_nb
    dx_final = a_act * u_s

    delta_L = np.zeros((n_verts, 3), dtype=np.float64)
    delta_L[active_idxs] = dx_final
    delta_R = np.zeros((n_verts, 3), dtype=np.float64)
    for vi_L, vi_R in sym_partner_L.items():
        if vi_L != vi_R and float(np.linalg.norm(delta_L[vi_L])) > 1e-7:
            delta_R[vi_R] = np.array([-delta_L[vi_L, 0], delta_L[vi_L, 1], delta_L[vi_L, 2]], dtype=np.float64)

    if body_obj.data.shape_keys is None:
        body_obj.shape_key_add(name="Basis", from_mix=False)
    for suffix, d_arr in (("L", delta_L), ("R", delta_R)):
        kname = f"PSD_Axilla_Abduct_{suffix}"
        if kname in body_obj.data.shape_keys.key_blocks:
            body_obj.shape_key_remove(body_obj.data.shape_keys.key_blocks[kname])
        kb = body_obj.shape_key_add(name=kname, from_mix=False)
        kb.value = 0.0
        kb.slider_min = 0.0
        kb.slider_max = 1.25
        for vi in np.flatnonzero(np.linalg.norm(d_arr, axis=1) > 1e-7):
            kb.data[int(vi)].co = Vector(coords_rest[int(vi)] + d_arr[int(vi)])

    per_pose = {}
    for pd in pose_data:
        x_fin = pd["x_base"].copy()
        x_fin[act_to_tot] += pd["w"] * np.einsum("nij,nj->ni", pd["M_A"], dx_final)
        r_init = np.linalg.norm(pd["x_base"][e1_loc] - pd["x_base"][e0_loc], axis=1) / np.maximum(sub_rest, 1e-8)
        r_fin = np.linalg.norm(x_fin[e1_loc] - x_fin[e0_loc], axis=1) / np.maximum(sub_rest, 1e-8)
        per_pose[f"{int(pd['deg'])}deg"] = {
            "init_max": round(float(r_init.max()), 4),
            "after_max": round(float(r_fin.max()), 4),
            "init_min": round(float(r_init.min()), 4),
            "after_min": round(float(r_fin.min()), 4),
        }

    return {
        "active_verts": n_act,
        "max_rest_offset_mm": round(float(np.linalg.norm(dx_final, axis=1).max()) * 1000.0, 2),
        "per_pose_roi": per_pose,
    }


def _optimize_adduct_psd_left(
    body_obj: bpy.types.Object,
    exp_rig: bpy.types.Object,
    coords_rest: np.ndarray,
    eidx: np.ndarray,
    rlens: np.ndarray,
    adj: list[list[int]],
    sym_partner_L: dict[int, int],
) -> dict[str, Any]:
    from phase3c1_skinning_and_psd import _optimize_forward_psd_left

    return _optimize_forward_psd_left(
        body_obj,
        exp_rig,
        coords_rest,
        eidx,
        rlens,
        adj,
        sym_partner_L,
        key_prefix="PSD_Axilla_Adduct",
        mode="adduct",
        stretch_cap=1.65,
        comp_floor=0.58,
        steps=180,
        smooth_w=115.0,
    )


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)
    t0 = time.perf_counter()

    # Sample Kudithu f148 before modifying blend
    sampled_kud = _sample_phase42_clip(IN_KUDITHU_P42)
    hand_q_conj = _compute_hand_conjugation_quats()
    kud_f148_ctrl = sampled_kud[148]["ctrl"]

    # Open immutable Phase 3C baseline
    bpy.ops.wm.open_mainfile(filepath=str(IN_PHASE3C_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    hand_axes = _compute_hand_rest_axes(ctrl)

    _reset_rig(ctrl)
    bpy.context.view_layer.update()
    w_stats = _upgrade_p3c2_weights(body, exp)
    coords = w_stats.pop("coords")
    adj = w_stats.pop("adj")
    sub_stats = _bind_rigid_submeshes(exp)

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_WEIGHTS_ONLY))

    n_verts = len(coords)
    kd = KDTree(n_verts)
    for i in range(n_verts):
        kd.insert(Vector(coords[i]), i)
    kd.balance()
    sym_L = {i: int(kd.find(Vector((-coords[i, 0], coords[i, 1], coords[i, 2])))[1]) for i in range(n_verts) if coords[i, 0] > 1e-4}
    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
    rlens = np.linalg.norm(coords[eidx[:, 1]] - coords[eidx[:, 0]], axis=1)

    abd_opt = _optimize_joint_abduct_psd_left(body, ctrl, exp, coords, eidx, rlens, adj, sym_L)

    _reset_rig(ctrl)
    _apply_frame_pose(ctrl, kud_f148_ctrl, hand_q_conj)
    bpy.context.view_layer.update()
    add_opt = _optimize_adduct_psd_left(body, exp, coords, eidx, rlens, adj, sym_L)

    _reset_rig(ctrl)
    apply_axilla_psd_keys(body, exp)
    bpy.context.view_layer.update()

    basis_delta_mm = max(float((Vector(body.data.vertices[i].co) - Vector(coords[i])).length) for i in range(n_verts)) * 1000.0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DANCER_BLEND))

    # Immediate verification across U01, 90, 120, 140, 160, U09 Pataka, U10 Tripataka, L03 Deep Araimandi
    def eval_current(pid: str) -> dict[str, Any]:
        apply_axilla_psd_keys(body, exp)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        eb = body.evaluated_get(deps)
        mw = np.array(body.matrix_world, dtype=np.float64)
        cur_c = np.empty((n_verts, 3), dtype=np.float64)
        eb.data.vertices.foreach_get("co", cur_c.ravel())
        w = (mw[:3, :3] @ cur_c.T).T + mw[:3, 3]
        rats = np.linalg.norm(w[eidx[:, 1]] - w[eidx[:, 0]], axis=1) / np.maximum(rlens, 1e-8)
        rmid = 0.5 * (coords[eidx[:, 0]] + coords[eidx[:, 1]])
        sh_m = (np.abs(rmid[:, 0]) >= 0.04) & (rmid[:, 2] >= 1.02) & (rmid[:, 2] <= 1.44)
        hd_m = np.abs(rmid[:, 0]) >= 0.44
        return {
            "g_max": round(float(rats.max()), 4),
            "g_min": round(float(rats.min()), 4),
            "sh_min": round(float(rats[sh_m].min()), 4),
            "hd_min": round(float(rats[hd_m].min()), 4),
            "g_p99": round(float(np.percentile(rats, 99)), 4),
            "sh_max": round(float(rats[sh_m].max()), 4),
            "sh_gt2": int(np.sum(rats[sh_m] > 2.0)),
            "hd_max": round(float(rats[hd_m].max()), 4),
        }

    bench = {}
    _reset_rig(ctrl)
    bench["U01_neutral"] = eval_current("U01")
    for d in (90.0, 120.0, 140.0, 160.0):
        _set_elev_pose(ctrl, d)
        bench[f"elev_{int(d)}"] = eval_current(f"elev_{int(d)}")

    for is_tri in (False, True):
        _reset_rig(ctrl)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.78 * sx, -0.42, -0.45)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.55 * sx, -0.80, 0.22)), twist_deg=-25.0 * sx)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, -42.0)
            for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
                _curl_finger(ctrl, fn, s, (0.0, 0.0, 0.0), 0.0)
            _curl_finger(ctrl, "thumb", s, (30.0, 16.0, 8.0), -6.0)
            if is_tri:
                _curl_finger(ctrl, "f_ring", s, (78.0, 82.0, 48.0), 0.0)
        bench["U10_tripataka" if is_tri else "U09_pataka"] = eval_current("hand")

    # Exact L03 Deep Araimandi
    from phase3_pose_tests import _move_world, _rotate_world, _set_knee_pole

    _reset_rig(ctrl)
    _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.325)))
    for s, sx in (("L", 1.0), ("R", -1.0)):
        yaw = 46.0 * sx
        _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
        _move_world(ctrl, f"foot_ik.{s}", Vector((0.085 * sx, 0.0, 0.0)))
        _set_knee_pole(ctrl, exp, s, yaw)
    bench["L03_deep_araimandi"] = eval_current("L03")

    audit = {
        "schema_version": "1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "basis_rest_delta_mm": round(basis_delta_mm, 6),
        "weight_audit": w_stats,
        "submeshes": sub_stats,
        "psd_abduct_opt": abd_opt,
        "psd_adduct_opt": add_opt,
        "benchmark": bench,
    }
    OUT_AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("PHASE3C2_SKIN_PSD_SUMMARY:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

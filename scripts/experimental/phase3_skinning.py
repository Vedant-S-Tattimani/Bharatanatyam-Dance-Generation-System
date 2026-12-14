"""Phase 3C — Production LBS Skinning & Anatomical Weight Refinement.

Loads the untouched Phase 3B rig (`phase3_rigged_dancer.blend`), binds
`HumanBody_Production` and facial sub-meshes (`Eye_L`, `Eye_R`, `UpperTeeth`,
`LowerTeeth`, `Tongue`) strictly to `Nritya_Export_Skeleton` (75 DEF-* bones ONLY,
`use_deform_preserve_volume = False`), generates heat baseline weights with geodesic/capsule
fallback, applies surgical anatomical weight refinement & twist distribution, enforces
strict L/R bilateral symmetry, clamps to <= 4 influences per vertex, normalizes in float32
for WebGL/Three.js glTF parity, and saves:
  - Checkpoint: `data/blender/experimental/phase3/phase3_skin_checkpoint_base.blend`
  - Production candidate: `data/blender/experimental/phase3/phase3_skinned_dancer.blend`
  - Weight audit JSON: `data/blender/experimental/phase3/phase3_skin_weights_audit.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_skinning.py"
"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = ROOT / "data" / "blender" / "experimental" / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
IN_LANDMARKS = PHASE3_DIR / "phase3_landmarks.json"
OUT_CHECKPOINT = PHASE3_DIR / "phase3_skin_checkpoint_base.blend"
OUT_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"
OUT_AUDIT = PHASE3_DIR / "phase3_skin_weights_audit.json"

RIGID_SUBMESH_BONE = {
    "Eye_L": "DEF-eye.L",
    "Eye_R": "DEF-eye.R",
    "UpperTeeth": "DEF-spine.006",
    "LowerTeeth": "DEF-spine.006",
    "Tongue": "DEF-spine.006",
}


def _ensure_dirs() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    tc = np.clip(t, 0.0, 1.0)
    return tc * tc * (3.0 - 2.0 * tc)


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(np.dot(pts - a, ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def _clean_modifiers_and_groups(obj: bpy.types.Object) -> None:
    for m in list(obj.modifiers):
        if m.type == "ARMATURE":
            obj.modifiers.remove(m)
    for vg in list(obj.vertex_groups):
        obj.vertex_groups.remove(vg)


def _bind_rigid_submeshes(exp_rig: bpy.types.Object) -> dict[str, Any]:
    """Bind eyes rigidly to DEF-eye.{L,R} and oral interior meshes to DEF-spine.006."""
    summary: dict[str, Any] = {}
    for obj_name, bone_name in RIGID_SUBMESH_BONE.items():
        obj = bpy.data.objects[obj_name]
        _clean_modifiers_and_groups(obj)
        obj.parent = exp_rig
        obj.matrix_parent_inverse.identity()
        vg = obj.vertex_groups.new(name=bone_name)
        n_v = len(obj.data.vertices)
        vg.add(list(range(n_v)), 1.0, "REPLACE")
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = exp_rig
        mod.use_deform_preserve_volume = False
        mod.use_vertex_groups = True
        summary[obj_name] = {
            "bone": bone_name,
            "vertices": n_v,
            "max_influences": 1,
            "weight_sum_min": 1.0,
            "weight_sum_max": 1.0,
        }
    return summary


def _symmetrize_limit4_and_normalize_f32(
    W: np.ndarray,
    coords: np.ndarray,
    vg_index: dict[str, int],
    min_w: float = 1e-4,
) -> tuple[np.ndarray, float, float]:
    """Enforce unique bijection X=0 symmetry, <= 4 influences/vert, and exact float32 sum == 1.0."""
    n_verts, n_groups = W.shape
    name_by_idx = {v: k for k, v in vg_index.items()}
    mirror_group: dict[int, int] = {}
    for idx, gname in name_by_idx.items():
        if gname.endswith(".L"):
            mirror_group[idx] = vg_index.get(gname[:-2] + ".R", idx)
        elif gname.endswith(".R"):
            mirror_group[idx] = vg_index.get(gname[:-2] + ".L", idx)
        elif ".L." in gname:
            mirror_group[idx] = vg_index.get(gname.replace(".L.", ".R."), idx)
        elif ".R." in gname:
            mirror_group[idx] = vg_index.get(gname.replace(".R.", ".L."), idx)
        else:
            mirror_group[idx] = idx

    perm = np.array([mirror_group[g] for g in range(n_groups)], dtype=np.int64)
    kd = KDTree(n_verts)
    for i in range(n_verts):
        kd.insert(Vector(coords[i]), i)
    kd.balance()

    sym_pairs: list[tuple[int, int]] = []
    visited = np.zeros(n_verts, dtype=bool)
    # Process outermost |x| first so midline doesn't steal off-axis partners
    for i in np.argsort(-np.abs(coords[:, 0])):
        i = int(i)
        if visited[i]:
            continue
        if abs(coords[i, 0]) <= 1e-4:
            sym_pairs.append((i, i))
            visited[i] = True
            continue
        target = Vector((-coords[i, 0], coords[i, 1], coords[i, 2]))
        cands = [idx for (_, idx, d) in kd.find_range(target, 0.002) if idx != i and not visited[idx]]
        if cands:
            j = int(cands[0])
            sym_pairs.append((i, j))
            visited[i] = True
            visited[j] = True
        else:
            sym_pairs.append((i, i))
            visited[i] = True

    def _top4_norm_f32(row: np.ndarray) -> np.ndarray:
        r = np.where(row >= min_w, row, 0.0).astype(np.float64)
        nz = np.flatnonzero(r)
        if nz.size > 4:
            keep = nz[np.argsort(-r[nz], kind="mergesort")[:4]]
            nr = np.zeros_like(r)
            nr[keep] = r[keep]
            r = nr
        s = float(r.sum())
        if s <= 1e-8:
            return np.zeros_like(r)
        r = (r / s).astype(np.float32).astype(np.float64)
        nz2 = np.flatnonzero(r > 0.0)
        if nz2.size > 0:
            dom = int(nz2[np.argmax(r[nz2])])
            other_sum = float(np.float32(r[nz2[nz2 != dom]].sum()))
            r[dom] = float(np.float32(max(0.0, 1.0 - other_sum)))
        return r

    pre_diff = 0.0
    W_out = np.zeros_like(W)
    for i, j in sym_pairs:
        if i == j:
            row = W[i]
            pre_diff = max(pre_diff, float(np.max(np.abs(row - row[perm]))))
            avg = 0.5 * (row + row[perm])
            # Keep mirror pairs atomic on midline vertices (up to 4 total channels)
            # Pick highest-weight midline/sym-pairs until cap=4
            selected = np.zeros_like(avg)
            used = 0
            order = np.argsort(-avg, kind="mergesort")
            for g in order:
                if avg[g] < min_w or selected[g] > 0.0:
                    continue
                mg = int(perm[g])
                need = 1 if mg == g else 2
                if used + need <= 4:
                    selected[g] = avg[g]
                    selected[mg] = avg[mg]
                    used += need
            normed = _top4_norm_f32(selected if used > 0 else avg)
            # Exact float32 symmetric equalization
            W_out[i] = 0.5 * (normed + normed[perm])
            s_mid = float(W_out[i].sum())
            if s_mid > 1e-8:
                W_out[i] = (W_out[i] / s_mid).astype(np.float32).astype(np.float64)
        else:
            ri = W[i]
            rj_mapped = W[j][perm]
            pre_diff = max(pre_diff, float(np.max(np.abs(ri - rj_mapped))))
            normed_i = _top4_norm_f32(0.5 * (ri + rj_mapped))
            W_out[i] = normed_i
            W_out[j] = normed_i[perm]

    post_diff = 0.0
    for i, j in sym_pairs:
        post_diff = max(post_diff, float(np.max(np.abs(W_out[i] - W_out[j][perm]))))
    return W_out, pre_diff, post_diff


def _build_body_skin_weights(
    body_obj: bpy.types.Object,
    exp_rig: bpy.types.Object,
    landmarks: dict[str, list[float]],
) -> dict[str, Any]:
    """Generate baseline heat weights + geodesic fallback + surgical Bharatanatyam refinement."""
    mesh = body_obj.data
    n_verts = len(mesh.vertices)
    lm = {k: np.array(v, dtype=np.float64) for k, v in landmarks.items()}

    # 1. Parent to Nritya_Export_Skeleton cleanly with automatic heat weights
    _clean_modifiers_and_groups(body_obj)
    body_obj.parent = exp_rig
    body_obj.matrix_parent_inverse.identity()
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    exp_rig.select_set(True)
    bpy.context.view_layer.objects.active = exp_rig
    heat_status = "OK"
    try:
        res = bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        if "FINISHED" not in res:
            heat_status = f"RETURN:{res}"
    except RuntimeError as exc:
        heat_status = f"FALLBACK:{exc}"
        mod = body_obj.modifiers.new("Armature", "ARMATURE")
        mod.object = exp_rig

    for mod in body_obj.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = False
            mod.use_vertex_groups = True

    # Ensure every single DEF-* bone has a matching vertex group
    vg_index = {vg.name: vg.index for vg in body_obj.vertex_groups}
    for b in exp_rig.data.bones:
        if b.use_deform and b.name not in vg_index:
            vg = body_obj.vertex_groups.new(name=b.name)
            vg_index[b.name] = vg.index
    n_groups = len(body_obj.vertex_groups)

    # Read vertex coordinates + edges + heat weights
    coords = np.zeros((n_verts, 3), dtype=np.float64)
    W = np.zeros((n_verts, n_groups), dtype=np.float64)
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b_idx = int(e.vertices[0]), int(e.vertices[1])
        adj[a].append(b_idx)
        adj[b_idx].append(a)
    for vi, v in enumerate(mesh.vertices):
        coords[vi] = (v.co.x, v.co.y, v.co.z)
        for g in v.groups:
            if g.group < n_groups:
                W[vi, g.group] = float(g.weight)

    # Record initial unweighted heat vertices & fill via BFS / capsule distance
    heat_unweighted = int(np.sum(W.sum(axis=1) < 1e-4))
    if heat_unweighted > 0:
        row_sums = W.sum(axis=1)
        solved_mask = row_sums >= 1e-4
        q: deque[int] = deque(int(i) for i in np.flatnonzero(solved_mask))
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if not solved_mask[nb]:
                    W[nb] = W[cur]
                    solved_mask[nb] = True
                    q.append(nb)
        # Any isolated component still zero -> closest bone segment
        still_zero = np.flatnonzero(W.sum(axis=1) < 1e-4)
        bone_segs = [
            (
                vg_index[b.name],
                np.array(b.head_local, dtype=np.float64),
                np.array(b.tail_local, dtype=np.float64),
            )
            for b in exp_rig.data.bones
            if b.use_deform and b.name not in ("DEF-eye.L", "DEF-eye.R")
        ]
        for vi in still_zero:
            pt = coords[vi : vi + 1]
            best_g = min(
                bone_segs,
                key=lambda item: float(_point_to_segment_dist(pt, item[1], item[2])[0]),
            )[0]
            W[vi, best_g] = 1.0

    # Save baseline checkpoint BEFORE surgical refinement so improvement is provable
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_CHECKPOINT))

    # --- Surgical Pass 1: Clear DEF-eye weights from HumanBody_Production eyelid mesh ---
    for eb in ("DEF-eye.L", "DEF-eye.R"):
        gi = vg_index.get(eb)
        if gi is not None:
            g_sp6 = vg_index["DEF-spine.006"]
            eye_w = W[:, gi].copy()
            W[:, g_sp6] += eye_w
            W[:, gi] = 0.0

    # Enforce strict cranial unity above upper neck / mouth so lip seams never snag neck/shoulder
    # while blending C0-C1 smoothly along neck -> skull base
    neck_top_z = float(exp_rig.data.bones["DEF-spine.006"].head_local.z)
    head_mask = coords[:, 2] >= (neck_top_z + 0.025)
    g_head = vg_index["DEF-spine.006"]
    W[head_mask] = 0.0
    W[head_mask, g_head] = 1.0

    # --- Surgical Pass 2: Smooth Bilateral Cross-Guard (NEVER hard-chop midline groin!) ---
    arm_groups_L = [
        idx for name, idx in vg_index.items()
        if ".L" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))
    ]
    arm_groups_R = [
        idx for name, idx in vg_index.items()
        if ".R" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))
    ]
    leg_groups_L = [
        idx for name, idx in vg_index.items()
        if ".L" in name and any(p in name for p in ("thigh", "shin", "foot", "toe"))
    ]
    leg_groups_R = [
        idx for name, idx in vg_index.items()
        if ".R" in name and any(p in name for p in ("thigh", "shin", "foot", "toe"))
    ]

    # Never let L limb bones pull R limbs, or R limb bones pull L limbs across thin air gaps!
    # Keep perineum / hip midline saddle smooth by guarding strictly distal limb shafts + |x| > 0.025 (or z < 0.74 for inner thigh!)
    right_half_mask = coords[:, 0] < -0.012
    left_half_mask = coords[:, 0] > 0.012
    W[np.ix_(right_half_mask, arm_groups_L + leg_groups_L)] = 0.0
    W[np.ix_(left_half_mask, arm_groups_R + leg_groups_R)] = 0.0

    # Within narrow |x| <= 0.012 midline strip: clear DISTAL arm/shin/foot/thigh.001,
    # BUT keep proximal pelvis+spine+(thigh ramp on anterior/posterior saddle) smoothly connected!
    mid_strip = np.abs(coords[:, 0]) <= 0.012
    mid_distal_clear = [
        idx for name, idx in vg_index.items()
        if any(p in name for p in ("upper_arm", "forearm", "hand", "palm", "thumb", "f_", "thigh.L.001", "thigh.R.001", "shin", "foot", "toe"))
    ]
    W[np.ix_(mid_strip, mid_distal_clear)] = 0.0

    # Gentle symmetric anchor on inner groin saddle (|x| <= 0.032, z in [0.70, 0.86]):
    # IMPORTANT: Keep ONLY 3 groups (`DEF-spine`, `DEF-thigh.L`, `DEF-thigh.R`) in the narrow saddle so top-4 pruning
    # NEVER drops thigh weight at x=0 (remember `DEF-pelvis.L/R` move identically to `DEF-spine`!).
    groin_mid = (np.abs(coords[:, 0]) <= 0.032) & (coords[:, 2] >= 0.70) & (coords[:, 2] <= 0.86) & (coords[:, 1] >= -0.09) & (coords[:, 1] <= 0.11)
    if np.any(groin_mid):
        g_thL, g_thR = vg_index["DEF-thigh.L"], vg_index["DEF-thigh.R"]
        g_pvL, g_pvR = vg_index["DEF-pelvis.L"], vg_index["DEF-pelvis.R"]
        g_sp = vg_index["DEF-spine"]
        for vi in np.flatnonzero(groin_mid):
            # Collapse pelvis.L/R into DEF-spine locally inside the saddle, preserve thigh fraction smoothly across x=0
            pv_mass = float(W[vi, g_pvL] + W[vi, g_pvR])
            sp_mass = float(W[vi, g_sp]) + pv_mass
            th_tot = float(W[vi, g_thL] + W[vi, g_thR])
            tot = sp_mass + th_tot
            if tot > 1e-4:
                tx = min(1.0, abs(float(coords[vi, 0])) / 0.032)
                tz = float(_smoothstep(np.array([(0.84 - coords[vi, 2]) / 0.12]))[0])
                # Smooth target thigh share across X=0 (non-zero ~0.18*tz even on midline, smooth cubic to ~0.68 at |x|=0.032)
                th_target = tot * tz * (0.18 + 0.52 * float(_smoothstep(np.array([tx]))[0]))
                sp_target = tot - th_target
                W[vi, g_pvL] = 0.0
                W[vi, g_pvR] = 0.0
                W[vi, g_sp] = sp_target
                if coords[vi, 0] > 1e-4:
                    blend_r = max(0.0, 0.5 * (1.0 - _smoothstep(np.array([abs(coords[vi, 0]) / 0.016]))[0]))
                    W[vi, g_thL] = th_target * (1.0 - blend_r)
                    W[vi, g_thR] = th_target * blend_r
                elif coords[vi, 0] < -1e-4:
                    blend_l = max(0.0, 0.5 * (1.0 - _smoothstep(np.array([abs(coords[vi, 0]) / 0.016]))[0]))
                    W[vi, g_thR] = th_target * (1.0 - blend_l)
                    W[vi, g_thL] = th_target * blend_l
                else:
                    W[vi, g_thL] = 0.5 * th_target
                    W[vi, g_thR] = 0.5 * th_target

    # Prevent arm bones from bleeding downward onto lateral ribcage / waist below axilla
    axilla_z_cut = 1.155
    for s_up, arm_gs in (("L", arm_groups_L), ("R", arm_groups_R)):
        side_x = coords[:, 0] > 0.0 if s_up == "L" else coords[:, 0] < 0.0
        # Torso ribcage verts below armpit but closer to spine than humerus shaft
        sh_head = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        under_arm_torso = side_x & (coords[:, 2] < axilla_z_cut) & (np.abs(coords[:, 0]) < abs(sh_head[0]) + 0.015)
        ua_and_distal = [
            idx for name, idx in vg_index.items()
            if idx in arm_gs and not name.startswith("DEF-shoulder.")
        ]
        # Transfer any torso leak cleanly onto upper thorax
        leak = W[np.ix_(under_arm_torso, ua_and_distal)].sum(axis=1)
        has_leak = leak > 1e-6
        if np.any(has_leak):
            ui = np.flatnonzero(under_arm_torso)[has_leak]
            W[np.ix_(ui, ua_and_distal)] = 0.0
            W[ui, vg_index["DEF-spine.002"]] += 0.35 * leak[has_leak]
            W[ui, vg_index["DEF-spine.003"]] += 0.65 * leak[has_leak]

    # --- Surgical Pass 3: Finger Isolation (prevent inter-finger web bleed in mudras) ---
    finger_chains = ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")
    for s_up in ("L", "R"):
        wr = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].head_local, dtype=np.float64)
        palm_mid = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].tail_local, dtype=np.float64)
        hand_dir = palm_mid - wr
        hand_dir /= max(float(np.linalg.norm(hand_dir)), 1e-8)
        in_hand_side = (coords[:, 0] > 0.25) if s_up == "L" else (coords[:, 0] < -0.25)
        dist_along_hand = np.dot(coords - wr, hand_dir)

        chain_dists: dict[str, np.ndarray] = {}
        chain_t_prox: dict[str, np.ndarray] = {}
        chain_groups: dict[str, list[int]] = {}
        for fn in finger_chains:
            b1 = exp_rig.data.bones[f"DEF-{fn}.01.{s_up}"]
            b3 = exp_rig.data.bones[f"DEF-{fn}.03.{s_up}"]
            a = np.array(b1.head_local, dtype=np.float64)
            b_end = np.array(b3.tail_local, dtype=np.float64)
            chain_dists[fn] = _point_to_segment_dist(coords, a, b_end)
            seg_v = b_end - a
            chain_t_prox[fn] = np.dot(coords - a, seg_v) / max(float(np.dot(seg_v, seg_v)), 1e-8)
            chain_groups[fn] = [vg_index[f"DEF-{fn}.0{k}.{s_up}"] for k in (1, 2, 3)]

        hand_anchor_gs = [vg_index[f"DEF-hand.{s_up}"]] + [vg_index[f"DEF-palm.0{k}.{s_up}"] for k in range(1, 5)]
        hand_verts = np.flatnonzero(in_hand_side & (dist_along_hand > 0.032))
        palm_by_fn = {
            "thumb": f"DEF-palm.01.{s_up}",
            "f_index": f"DEF-palm.01.{s_up}",
            "f_middle": f"DEF-palm.02.{s_up}",
            "f_ring": f"DEF-palm.03.{s_up}",
            "f_pinky": f"DEF-palm.04.{s_up}",
        }
        for vi in hand_verts:
            dists_sorted = sorted((float(chain_dists[fn][vi]), fn) for fn in finger_chains)
            best_d, best_fn = dists_sorted[0]
            second_d, second_fn = dists_sorted[1]
            t_p = float(chain_t_prox[best_fn][vi])

            # Geometric inter-digital saddle guard (length-independent so shorter Pinky web matches Ring cleanly!):
            # When two fingers are within ~12 mm of equidistance (second_d - best_d < 0.011 m and second_d < 0.024 m),
            # the vertex sits directly in the web bridge; anchor predominantly onto palm + hand instead of splitting 75% vs 75%!
            web_gap = second_d - best_d
            if second_d < 0.024 and web_gap < 0.011 and t_p < 0.55:
                sep_factor = float(_smoothstep(np.array([max(0.0, web_gap - 0.001) / 0.010]))[0])
                max_f = 0.14 + 0.80 * sep_factor
                all_f_gs = [gi for fn in finger_chains for gi in chain_groups[fn]]
                f_tot = float(W[vi, all_f_gs].sum())
                if f_tot > max_f:
                    shift = f_tot - max_f
                    W[vi, all_f_gs] *= (max_f / f_tot)
                    g_palm = vg_index[palm_by_fn[best_fn]]
                    W[vi, g_palm] += 0.65 * shift
                    W[vi, vg_index[f"DEF-hand.{s_up}"]] += 0.35 * shift

            if t_p > 0.05 and (best_d < 0.017 and best_d + 0.002 < second_d or t_p > 0.18):
                other_gs = [gi for fn in finger_chains if fn != best_fn for gi in chain_groups[fn]]
                spilled = float(W[vi, other_gs].sum())
                if spilled > 0.0:
                    W[vi, other_gs] = 0.0
                    if web_gap < 0.009 and t_p < 0.45:
                        W[vi, vg_index[palm_by_fn[best_fn]]] += 0.70 * spilled
                        W[vi, vg_index[f"DEF-hand.{s_up}"]] += 0.30 * spilled
                    else:
                        b_names = [f"DEF-{best_fn}.0{k}.{s_up}" for k in (1, 2, 3)]
                        nearest_bn = min(
                            b_names,
                            key=lambda bn: float(
                                _point_to_segment_dist(
                                    coords[vi : vi + 1],
                                    np.array(exp_rig.data.bones[bn].head_local),
                                    np.array(exp_rig.data.bones[bn].tail_local),
                                )[0]
                            ),
                        )
                        W[vi, vg_index[nearest_bn]] += spilled

        # Clean finger phalanx + metacarpal web transitions smoothly via geodesic neighbor smoothing
        for fn in finger_chains:
            f_gs = hand_anchor_gs + chain_groups[fn]
            f_mask = in_hand_side & (chain_dists[fn] < 0.022) & (chain_t_prox[fn] > -0.18)
            idxs = np.flatnonzero(f_mask)
            f_set = set(int(i) for i in idxs)
            for _ in range(4):
                W_tmp = W.copy()
                for vi in idxs:
                    nbs = [nb for nb in adj[vi] if nb in f_set]
                    if not nbs:
                        continue
                    cur_s = float(W[vi, f_gs].sum())
                    if cur_s < 1e-6:
                        continue
                    nb_mean = W[nbs][:, f_gs].mean(axis=0)
                    blended = 0.60 * W[vi, f_gs] + 0.40 * nb_mean
                    bs = float(blended.sum())
                    if bs > 1e-6:
                        W_tmp[vi, f_gs] = blended * (cur_s / bs)
                W[:] = W_tmp

    # --- Surgical Pass 4: Geodesic Joint Smoothing + Two-Segment Linear Twist Split ---
    def smooth_connected_zone(
        mask: np.ndarray,
        group_names: tuple[str, ...],
        passes: int = 4,
        lam: float = 0.50,
    ) -> None:
        gids = [vg_index[n] for n in group_names if n in vg_index]
        if not gids:
            return
        idxs = np.flatnonzero(mask)
        zone_set = set(int(i) for i in idxs)
        for _ in range(passes):
            W_new = W.copy()
            for vi in idxs:
                # Only smooth along edges inside zone_set so folded gaps (lip/thigh/axilla) NEVER cross!
                nbs = [nb for nb in adj[vi] if nb in zone_set]
                if not nbs:
                    continue
                row_total = float(W[vi, gids].sum())
                if row_total < 1e-6:
                    continue
                nb_mean = W[nbs][:, gids].mean(axis=0)
                blended = (1.0 - lam) * W[vi, gids] + lam * nb_mean
                s = float(blended.sum())
                if s > 1e-6:
                    W_new[vi, gids] = blended * (row_total / s)
            W[:] = W_new

    def split_twist_pair(b0_name: str, b1_name: str, t_start: float, t_span: float) -> None:
        g0 = vg_index.get(b0_name)
        g1 = vg_index.get(b1_name)
        if g0 is None or g1 is None:
            return
        h0 = np.array(exp_rig.data.bones[b0_name].head_local, dtype=np.float64)
        t1 = np.array(exp_rig.data.bones[b1_name].tail_local, dtype=np.float64)
        axis = t1 - h0
        len_sq = float(np.dot(axis, axis))
        if len_sq < 1e-10:
            return
        t = np.dot(coords - h0, axis) / len_sq
        frac1 = _smoothstep((t - t_start) / t_span)
        tot = W[:, g0] + W[:, g1]
        active = tot > 1e-4
        W[active, g1] = tot[active] * frac1[active]
        W[active, g0] = tot[active] * (1.0 - frac1[active])

    for s_low, s_up in (("l", "L"), ("r", "R")):
        sh = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        el = np.array(exp_rig.data.bones[f"DEF-forearm.{s_up}"].head_local, dtype=np.float64)
        wr = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].head_local, dtype=np.float64)
        hip = np.array(exp_rig.data.bones[f"DEF-thigh.{s_up}"].head_local, dtype=np.float64)
        knee = np.array(exp_rig.data.bones[f"DEF-shin.{s_up}"].head_local, dtype=np.float64)
        ank = np.array(exp_rig.data.bones[f"DEF-foot.{s_up}"].head_local, dtype=np.float64)
        ball = np.array(exp_rig.data.bones[f"DEF-toe.{s_up}"].head_local, dtype=np.float64)

        side_arm = (coords[:, 0] > 0.05) if s_up == "L" else (coords[:, 0] < -0.05)
        side_leg = (coords[:, 0] > 0.012) if s_up == "L" else (coords[:, 0] < -0.012)

        # Shoulder & axilla smoothing (STRICTLY 4 groups, broad passes to eliminate 2.48 mm axilla seam gradient)
        d_sh = np.linalg.norm(coords - sh, axis=1)
        ax_consolidate = (d_sh < 0.140) & (coords[:, 2] >= 1.135)
        g_br = vg_index[f"DEF-breast.{s_up}"]
        g_sp3 = vg_index["DEF-spine.003"]
        br_transfer = W[ax_consolidate, g_br].copy()
        W[ax_consolidate, g_br] = 0.0
        W[ax_consolidate, g_sp3] += br_transfer

        smooth_connected_zone(
            (d_sh < 0.135) & (coords[:, 2] >= 1.140) & (np.abs(coords[:, 0]) >= 0.088),
            ("DEF-spine.003", f"DEF-shoulder.{s_up}", f"DEF-upper_arm.{s_up}", f"DEF-upper_arm.{s_up}.001"),
            passes=14,
            lam=0.52,
        )

        # Elbow crease smoothing across new Phase 3A quad loops (4 groups exact)
        d_el = np.linalg.norm(coords - el, axis=1)
        smooth_connected_zone(
            (d_el < 0.105) & side_arm,
            (f"DEF-upper_arm.{s_up}", f"DEF-upper_arm.{s_up}.001", f"DEF-forearm.{s_up}", f"DEF-forearm.{s_up}.001"),
            passes=8,
            lam=0.52,
        )

        # Wrist transition smoothing (strictly 4 groups)
        d_wr = np.linalg.norm(coords - wr, axis=1)
        smooth_connected_zone(
            (d_wr < 0.075) & side_arm,
            (f"DEF-forearm.{s_up}.001", f"DEF-hand.{s_up}", f"DEF-palm.01.{s_up}", f"DEF-palm.04.{s_up}"),
            passes=8,
            lam=0.50,
        )

        # Hip / pelvis / groin smoothing: smoothly consolidate DEF-pelvis inside inner hip saddle onto DEF-spine
        # with continuous Gaussian Z-taper on posterior midline (NO hard cliff box masks!)
        d_hip = np.linalg.norm(coords - hip, axis=1)
        g_pv = vg_index[f"DEF-pelvis.{s_up}"]
        g_sp_main = vg_index["DEF-spine"]
        inner_hip = (d_hip < 0.215) & (np.abs(coords[:, 0]) < 0.080) & (coords[:, 2] < 0.895)
        pv_move = W[inner_hip, g_pv].copy()
        W[inner_hip, g_pv] = 0.0
        W[inner_hip, g_sp_main] += pv_move

        # Continuous soft taper on upper posterior gluteal cleft (`y > 0.025`): smoothly blend excess thigh weight
        # toward spine along Z in [0.76, 0.88] before whole-region geodesic diffusion
        g_th0_s = vg_index[f"DEF-thigh.{s_up}"]
        g_th1_s = vg_index[f"DEF-thigh.{s_up}.001"]
        cleft_band = (np.abs(coords[:, 0]) < 0.045) & (coords[:, 1] > 0.020) & (coords[:, 2] > 0.76) & (coords[:, 2] < 0.90)
        for vi in np.flatnonzero(cleft_band):
            t_post = float(_smoothstep(np.array([(0.87 - coords[vi, 2]) / 0.11]))[0])
            t_lat = float(_smoothstep(np.array([abs(coords[vi, 0]) / 0.045]))[0])
            keep_scale = max(0.05, t_post * (0.35 + 0.65 * t_lat) + 0.65 * t_lat * (1.0 - t_post))
            keep_scale = min(1.0, keep_scale)
            old_th = float(W[vi, g_th0_s] + W[vi, g_th1_s])
            drop_th = old_th * (1.0 - keep_scale)
            if drop_th > 1e-6:
                W[vi, g_th0_s] *= keep_scale
                W[vi, g_th1_s] *= keep_scale
                W[vi, g_sp_main] += drop_th

        hip_fold = (d_hip < 0.220) & (coords[:, 0] >= 0.004 if s_up == "L" else coords[:, 0] <= -0.004)
        smooth_connected_zone(
            hip_fold,
            ("DEF-spine", f"DEF-pelvis.{s_up}", f"DEF-thigh.{s_up}", f"DEF-thigh.{s_up}.001"),
            passes=16,
            lam=0.55,
        )

    # Whole-pelvic saddle diffusion (`<= 3` groups) without hard anterior/posterior box cutoff edges
    groin_mid = (np.abs(coords[:, 0]) <= 0.024) & (coords[:, 2] >= 0.68) & (coords[:, 2] <= 0.89)
    smooth_connected_zone(groin_mid, ("DEF-spine", "DEF-thigh.L", "DEF-thigh.R"), passes=12, lam=0.55)
    groin_L = (coords[:, 0] >= 0.005) & (coords[:, 0] <= 0.095) & (coords[:, 2] >= 0.68) & (coords[:, 2] <= 0.89)
    groin_R = (coords[:, 0] <= -0.005) & (coords[:, 0] >= -0.095) & (coords[:, 2] >= 0.68) & (coords[:, 2] <= 0.89)
    smooth_connected_zone(groin_L, ("DEF-spine", "DEF-thigh.L"), passes=16, lam=0.55)
    smooth_connected_zone(groin_R, ("DEF-spine", "DEF-thigh.R"), passes=16, lam=0.55)

    for s_low, s_up in (("l", "L"), ("r", "R")):
        sh = np.array(exp_rig.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        el = np.array(exp_rig.data.bones[f"DEF-forearm.{s_up}"].head_local, dtype=np.float64)
        wr = np.array(exp_rig.data.bones[f"DEF-hand.{s_up}"].head_local, dtype=np.float64)
        hip = np.array(exp_rig.data.bones[f"DEF-thigh.{s_up}"].head_local, dtype=np.float64)
        knee = np.array(exp_rig.data.bones[f"DEF-shin.{s_up}"].head_local, dtype=np.float64)
        ank = np.array(exp_rig.data.bones[f"DEF-foot.{s_up}"].head_local, dtype=np.float64)
        ball = np.array(exp_rig.data.bones[f"DEF-toe.{s_up}"].head_local, dtype=np.float64)
        side_leg = (coords[:, 0] > 0.012) if s_up == "L" else (coords[:, 0] < -0.012)

        # Broad knee & popliteal smoothing across Phase 3A quad loops (4 groups exact)
        d_knee = np.linalg.norm(coords - knee, axis=1)
        smooth_connected_zone(
            (d_knee < 0.130) & side_leg,
            (f"DEF-thigh.{s_up}", f"DEF-thigh.{s_up}.001", f"DEF-shin.{s_up}", f"DEF-shin.{s_up}.001"),
            passes=8,
            lam=0.55,
        )

        # Foot / Ankle / Toes clean partition (zero shin bleed on sole; clean ball hinge)
        is_foot = side_leg & (coords[:, 2] < ank[2] + 0.032)
        g_sh1 = vg_index[f"DEF-shin.{s_up}.001"]
        g_ft = vg_index[f"DEF-foot.{s_up}"]
        g_toe = vg_index[f"DEF-toe.{s_up}"]

        # Sole & heel vertices cleanly move any residual shin weight below Z=0.045 onto DEF-foot
        low_sole = is_foot & (coords[:, 2] < 0.045)
        sole_leak = W[low_sole, g_sh1].copy()
        W[low_sole, g_sh1] = 0.0
        W[low_sole, g_ft] += sole_leak

        # Smooth ankle bend transition
        d_ank = np.linalg.norm(coords - ank, axis=1)
        smooth_connected_zone(
            (d_ank < 0.072) & side_leg,
            (f"DEF-shin.{s_up}", f"DEF-shin.{s_up}.001", f"DEF-foot.{s_up}"),
            passes=4,
            lam=0.50,
        )

        # Clean metatarsal ball hinge between DEF-foot.{L,R} and DEF-toe.{L,R}
        # Strictly prevent toes anterior to ball from lagging on DEF-foot, and heel behind ball from curving with toes
        foot_fwd_v = np.array([ball[0] - ank[0], ball[1] - ank[1], 0.0], dtype=np.float64)
        foot_fwd_v /= max(float(np.linalg.norm(foot_fwd_v)), 1e-8)
        ball_proj = float(np.dot(ball[:2], foot_fwd_v[:2]))
        vert_proj = coords[:, 0] * foot_fwd_v[0] + coords[:, 1] * foot_fwd_v[1]
        toes_frac = _smoothstep((vert_proj - (ball_proj - 0.012)) / 0.024)
        ft_tot = W[:, g_ft] + W[:, g_toe]
        foot_mask = is_foot & (ft_tot > 1e-4)
        W[foot_mask, g_toe] = ft_tot[foot_mask] * toes_frac[foot_mask]
        W[foot_mask, g_ft] = ft_tot[foot_mask] * (1.0 - toes_frac[foot_mask])

        # Apply continuous linear 2-segment twist splits AFTER joint smoothing!
        split_twist_pair(f"DEF-upper_arm.{s_up}", f"DEF-upper_arm.{s_up}.001", 0.15, 0.70)
        split_twist_pair(f"DEF-forearm.{s_up}", f"DEF-forearm.{s_up}.001", 0.12, 0.72)
        split_twist_pair(f"DEF-thigh.{s_up}", f"DEF-thigh.{s_up}.001", 0.18, 0.65)
        split_twist_pair(f"DEF-shin.{s_up}", f"DEF-shin.{s_up}.001", 0.20, 0.65)

    # Fallback check if zero-sum arose anywhere -> recover cleanly from connected neighbor
    zero_after = np.flatnonzero(W.sum(axis=1) < 1e-6)
    if zero_after.size > 0:
        for vi in zero_after:
            nbs = [nb for nb in adj[vi] if W[nb].sum() > 1e-4]
            if nbs:
                W[vi] = W[nbs].mean(axis=0)
            else:
                W[vi, vg_index["DEF-spine"]] = 1.0

    # Enforce strict L/R symmetry, top-4 influence cap, and float32 exact normalization
    W, pre_sym_err, post_sym_err = _symmetrize_limit4_and_normalize_f32(W, coords, vg_index, min_w=1e-4)

    # Write final weights cleanly into Blender vertex groups
    for vg in body_obj.vertex_groups:
        vg.remove(list(range(n_verts)))
    for gidx in range(n_groups):
        nz_vi = np.flatnonzero(W[:, gidx] > 0.0)
        if nz_vi.size > 0:
            vg = body_obj.vertex_groups[gidx]
            for vi in nz_vi:
                vg.add([int(vi)], float(np.float32(W[vi, gidx])), "REPLACE")

    # Verify straight back from Blender mesh vertex data (true float32 storage!)
    readback_sums = np.zeros(n_verts, dtype=np.float64)
    readback_inf = np.zeros(n_verts, dtype=np.int32)
    per_group_verts: dict[str, int] = {vg.name: 0 for vg in body_obj.vertex_groups}
    name_by_idx = {vg.index: vg.name for vg in body_obj.vertex_groups}
    for vi, v in enumerate(mesh.vertices):
        s_v = 0.0
        cnt = 0
        for g in v.groups:
            if g.weight > 0.0:
                s_v += float(g.weight)
                cnt += 1
                per_group_verts[name_by_idx[g.group]] += 1
        readback_sums[vi] = s_v
        readback_inf[vi] = cnt

    # Verify zero cross-side leak outside inner perineum saddle (|x| > 0.028 for hip, |x| > 0.012 for distal limb shafts)
    distal_L = [idx for name, idx in vg_index.items() if idx in (arm_groups_L + leg_groups_L) and not name.startswith("DEF-thigh.L")]
    distal_R = [idx for name, idx in vg_index.items() if idx in (arm_groups_R + leg_groups_R) and not name.startswith("DEF-thigh.R")]
    far_right = coords[:, 0] < -0.028
    far_left = coords[:, 0] > 0.028
    cross_side_leaks = int(
        np.sum(W[np.ix_(right_half_mask, distal_L)] > 1e-6)
        + np.sum(W[np.ix_(left_half_mask, distal_R)] > 1e-6)
        + np.sum(W[np.ix_(far_right, leg_groups_L)] > 1e-6)
        + np.sum(W[np.ix_(far_left, leg_groups_R)] > 1e-6)
    )

    return {
        "heat_solver_status": heat_status,
        "heat_initial_unweighted_verts": heat_unweighted,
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
        "cross_side_limb_leak_entries": cross_side_leaks,
        "def_eye_weights_on_body_verts": int(np.sum(W[:, vg_index["DEF-eye.L"]] > 0) + np.sum(W[:, vg_index["DEF-eye.R"]] > 0)),
        "per_group_nonzero_vert_counts": per_group_verts,
    }


def main() -> None:
    _ensure_dirs()
    landmarks = json.loads(IN_LANDMARKS.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(IN_BLEND))

    exp_rig = bpy.data.objects["Nritya_Export_Skeleton"]
    body_obj = bpy.data.objects["HumanBody_Production"]

    # Ensure strictly DEF-* on Nritya_Export_Skeleton & use_deform_preserve_volume=False contract
    for b in exp_rig.data.bones:
        b.use_deform = b.name.startswith("DEF-")
        b.bbone_segments = 1

    # Step 1 & 2: Body skinning + refinement
    body_stats = _build_body_skin_weights(body_obj, exp_rig, landmarks)
    # Step 3: Rigid eyes & teeth/tongue submeshes
    submesh_stats = _bind_rigid_submeshes(exp_rig)

    audit = {
        "schema_version": "1.0",
        "phase": "Phase 3C Production LBS Skinning Audit",
        "source_rig_blend": str(IN_BLEND.relative_to(ROOT)),
        "checkpoint_blend": str(OUT_CHECKPOINT.relative_to(ROOT)),
        "output_blend": str(OUT_BLEND.relative_to(ROOT)),
        "armature_target": "Nritya_Export_Skeleton",
        "preserve_volume": False,
        "checks": {
            "zero_unweighted_vertices": "PASS" if body_stats["unweighted_vertices"] == 0 else "FAIL",
            "max_4_influences_enforced": "PASS" if body_stats["vertices_gt_4_influences"] == 0 else "FAIL",
            "weight_sums_normalized_to_1": "PASS" if body_stats["max_weight_sum_deviation"] < 1e-4 else "FAIL",
            "bilateral_weight_symmetry_exact": "PASS" if body_stats["post_symmetry_max_diff"] < 1e-5 else "FAIL",
            "zero_cross_side_limb_leak": "PASS" if body_stats["cross_side_limb_leak_entries"] == 0 else "FAIL",
            "rigid_eyes_and_oral_submeshes": "PASS" if all(v["max_influences"] == 1 for v in submesh_stats.values()) else "FAIL",
        },
        "body": body_stats,
        "submeshes": submesh_stats,
    }

    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    compact = {
        "checks": audit["checks"],
        "heat_solver": body_stats["heat_solver_status"],
        "heat_unweighted": body_stats["heat_initial_unweighted_verts"],
        "max_inf": body_stats["max_influences_per_vertex"],
        "gt4": body_stats["vertices_gt_4_influences"],
        "unweighted": body_stats["unweighted_vertices"],
        "sum_min_max": [body_stats["weight_sum_min"], body_stats["weight_sum_max"]],
        "post_sym_err": body_stats["post_symmetry_max_diff"],
        "cross_side": body_stats["cross_side_limb_leak_entries"],
        "output_blend": str(OUT_BLEND),
    }
    print("PHASE3_SKINNING_OK:", json.dumps(compact, indent=2))
    if any(v != "PASS" for v in audit["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

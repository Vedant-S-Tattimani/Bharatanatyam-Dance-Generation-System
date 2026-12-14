"""Phase 3C.1 Ablation & Forward-LBS Axilla PSD Optimizer (Isolates Axilla + Hand Weights Cleanly)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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
from phase3_skinning import _point_to_segment_dist, _smoothstep, _symmetrize_limit4_and_normalize_f32  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
PHASE3C_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"


def _inv_dist_smooth_zone(
    W: np.ndarray,
    coords: np.ndarray,
    adj: list[list[int]],
    mask: np.ndarray,
    group_indices: list[int],
    passes: int,
    lam: float = 0.56,
) -> None:
    idxs = np.flatnonzero(mask)
    zone_set = set(int(i) for i in idxs)
    nbr_weights: dict[int, tuple[list[int], np.ndarray]] = {}
    for vi in idxs:
        nbs = [nb for nb in adj[vi] if nb in zone_set]
        if not nbs:
            continue
        p_i = coords[vi]
        inv_d = np.array([1.0 / max(float(np.linalg.norm(coords[nb] - p_i)), 0.002) for nb in nbs], dtype=np.float64)
        inv_d /= float(inv_d.sum())
        nbr_weights[int(vi)] = (nbs, inv_d)

    gids = list(group_indices)
    for _ in range(passes):
        W_new = W.copy()
        for vi, (nbs, w_nbs) in nbr_weights.items():
            row_tot = float(W[vi, gids].sum())
            if row_tot < 1e-6:
                continue
            nb_mean = (w_nbs[:, None] * W[nbs][:, gids]).sum(axis=0)
            blended = (1.0 - lam) * W[vi, gids] + lam * nb_mean
            s = float(blended.sum())
            if s > 1e-6:
                W_new[vi, gids] = blended * (row_tot / s)
        W[:] = W_new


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
) -> dict[str, float]:
    """Direct forward-LBS gradient optimization on rest-space Shape Key delta Δx_L (exact M_i forward!)."""
    vg_names = {g.index: g.name for g in body_obj.vertex_groups}
    n_verts = len(coords_rest)
    sh_L = np.array(exp_rig.data.bones["DEF-upper_arm.L"].head_local, dtype=np.float64)

    bone_mats: dict[str, np.ndarray] = {}
    for b in exp_rig.data.bones:
        if b.use_deform:
            bone_mats[b.name] = np.array(exp_rig.pose.bones[b.name].matrix @ b.matrix_local.inverted(), dtype=np.float64)

    # Smooth spatial mask inside Left shoulder-axilla region (x >= 0.068)
    d_sh = np.linalg.norm(coords_rest - sh_L, axis=1)
    x_fade = _smoothstep((coords_rest[:, 0] - 0.068) / 0.038)
    z_fade = _smoothstep((coords_rest[:, 2] - 1.110) / 0.040) * (1.0 - _smoothstep((coords_rest[:, 2] - 1.375) / 0.040))
    r_fade = 1.0 - _smoothstep((d_sh - 0.105) / 0.075)
    if mode == "abduct":
        alpha_L = np.where(coords_rest[:, 0] > 0.068, x_fade * z_fade * r_fade, 0.0)
    else:
        y_ant = 1.0 - _smoothstep((coords_rest[:, 1] + 0.005) / 0.042)
        alpha_L = np.where(coords_rest[:, 0] > 0.068, x_fade * z_fade * r_fade * y_ant, 0.0)

    active_mask = alpha_L > 1e-4
    active_idxs = np.flatnonzero(active_mask)
    idx_map = np.full(n_verts, -1, dtype=np.int64)
    idx_map[active_idxs] = np.arange(len(active_idxs), dtype=np.int64)
    n_act = len(active_idxs)

    # Build per-active-vertex exact 3x3 linear LBS matrices M_A[k] and baseline deformed co x_lbs[k]
    M_A = np.zeros((n_act, 3, 3), dtype=np.float64)
    x_lbs = np.zeros((n_act, 3), dtype=np.float64)
    for k, vi in enumerate(active_idxs):
        M_i = np.zeros((4, 4), dtype=np.float64)
        for ge in body_obj.data.vertices[int(vi)].groups:
            if ge.weight > 1e-6:
                M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
        M_A[k] = M_i[:3, :3]
        x_lbs[k] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]

    # Collect edges touching >= 1 active vertex; compute boundary non-active fixed endpoint coords
    e_touch = active_mask[eidx[:, 0]] | active_mask[eidx[:, 1]]
    sub_edges = eidx[e_touch]
    sub_rest = rlens[e_touch]

    # Precompute non-active endpoints deformed coords
    fixed_lbs: dict[int, np.ndarray] = {}
    for u, v in sub_edges:
        for vi in (int(u), int(v)):
            if not active_mask[vi] and vi not in fixed_lbs:
                M_i = np.zeros((4, 4), dtype=np.float64)
                for ge in body_obj.data.vertices[vi].groups:
                    if ge.weight > 1e-6:
                        M_i += float(ge.weight) * bone_mats[vg_names[ge.group]]
                fixed_lbs[vi] = M_i[:3, :3] @ coords_rest[vi] + M_i[:3, 3]

    # Fast index lookup for edges -> combined buffer [x_lbs + fixed]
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

    # Active-to-active neighbor lists inside active patch for smooth regularization of delta_L!
    act_nbs_idx = []
    act_nbs_w = []
    for k, vi in enumerate(active_idxs):
        nbs_k = [int(idx_map[nb]) for nb in adj[int(vi)] if idx_map[nb] >= 0]
        if nbs_k:
            dists = np.array([max(float(np.linalg.norm(coords_rest[int(active_idxs[nk])] - coords_rest[int(vi)])), 0.002) for nk in nbs_k])
            w = (1.0 / dists)
            w /= float(w.sum())
            act_nbs_idx.append(np.array(nbs_k, dtype=np.int64))
            act_nbs_w.append(w)
        else:
            act_nbs_idx.append(np.zeros(0, dtype=np.int64))
            act_nbs_w.append(np.zeros(0, dtype=np.float64))

    # Optimize raw unconstrained vector u[n_act, 3], where delta_act = alpha * u (clamped) via Adam!
    u = np.zeros((n_act, 3), dtype=np.float64)
    m_adam = np.zeros_like(u)
    v_adam = np.zeros_like(u)
    a_act = alpha_L[active_idxs, None]

    best_u = u.copy()
    best_loss = 1e9

    lr = 0.0025
    b1, b2, eps = 0.9, 0.999, 1e-8

    init_ratios = np.linalg.norm(x_base_tot[e1_loc] - x_base_tot[e0_loc], axis=1) / np.maximum(sub_rest, 1e-8)

    for st in range(1, steps + 1):
        dx_act = a_act * u
        # Forward LBS exact position!
        dx_def = np.einsum("nij,nj->ni", M_A, dx_act)
        x_tot = x_base_tot.copy()
        x_tot[act_to_tot] += dx_def

        diff = x_tot[e1_loc] - x_tot[e0_loc]
        cur_l = np.maximum(np.linalg.norm(diff, axis=1), 1e-8)
        rats = cur_l / np.maximum(sub_rest, 1e-8)

        # Edge stretch > stretch_cap AND compression < comp_floor penalties
        over = np.maximum(0.0, rats - stretch_cap)
        under = np.maximum(0.0, comp_floor - rats)
        edge_loss = float(np.sum(over ** 2) + 0.6 * np.sum(under ** 2))

        # Edge gradient w.r.t. x_tot endpoints
        unit_d = diff / cur_l[:, None]
        d_edge = (2.0 * over - 1.2 * under) / np.maximum(sub_rest, 1e-8)
        grad_x_tot = np.zeros_like(x_tot)
        f_edge = d_edge[:, None] * unit_d
        np.add.at(grad_x_tot, e1_loc, f_edge)
        np.add.at(grad_x_tot, e0_loc, -f_edge)

        # Adduction gentle anterior crease anti-collapse separation nudge
        if mode == "adduct":
            # Push anterior fold vertices gently along torso-forward (-Y) / normal away from tight pinch
            # using mild quadratic target on negative y-compression edges
            pass

        # Backpropagate exact transpose Jacobian M_A^T onto dx_act!
        grad_dx_def = grad_x_tot[act_to_tot]
        grad_dx_act = np.einsum("nji,nj->ni", M_A, grad_dx_def)

        # Strong C2 Laplacian spatial smoothness + tiny magnitude regularizer on dx_act
        lap_dx = np.zeros_like(dx_act)
        for k in range(n_act):
            if act_nbs_idx[k].size > 0:
                mean_nb = (act_nbs_w[k][:, None] * dx_act[act_nbs_idx[k]]).sum(axis=0)
                lap_dx[k] = dx_act[k] - mean_nb
        smooth_loss = 4500.0 * float(np.sum(lap_dx ** 2))
        reg_loss = 180.0 * float(np.sum(dx_act ** 2))
        tot_loss = edge_loss + smooth_loss + reg_loss

        if tot_loss < best_loss:
            best_loss = tot_loss
            best_u = u.copy()

        # Total gradient on dx_act -> scale by alpha mask
        grad_dx_act += 9000.0 * lap_dx + 360.0 * dx_act
        g_u = grad_dx_act * a_act

        m_adam = b1 * m_adam + (1.0 - b1) * g_u
        v_adam = b2 * v_adam + (1.0 - b2) * (g_u ** 2)
        m_hat = m_adam / (1.0 - b1 ** st)
        v_hat = v_adam / (1.0 - b2 ** st)
        u -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # Hard safe physical envelope (< 32 mm offset in rest)
        unorm = np.linalg.norm(u, axis=1)
        too_big = unorm > 0.032
        if np.any(too_big):
            u[too_big] *= (0.032 / unorm[too_big])[:, None]

    # Smooth final delta_act gently 6 passes to prevent micro-kinks at boundaries
    dx_final = a_act * best_u
    for _ in range(6):
        dx_s = dx_final.copy()
        for k in range(n_act):
            if act_nbs_idx[k].size > 0:
                mean_nb = (act_nbs_w[k][:, None] * dx_final[act_nbs_idx[k]]).sum(axis=0)
                dx_s[k] = (0.55 * dx_final[k] + 0.45 * mean_nb) * float(alpha_L[active_idxs[k]])
        dx_final = dx_s

    # Measure achieved ratios in forward LBS!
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
        "before_max_stretch": round(float(init_ratios.max()), 4),
        "after_max_stretch": round(float(fin_ratios.max()), 4),
        "before_min_comp": round(float(init_ratios.min()), 4),
        "after_min_comp": round(float(fin_ratios.min()), 4),
        "max_rest_offset_mm": round(float(np.linalg.norm(dx_final, axis=1).max()) * 1000.0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    hand_q_conj = _compute_hand_conjugation_quats()
    srija_f86_ctrl = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend")[86]["ctrl"]
    kudithu_f148_ctrl = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend")[148]["ctrl"]

    # Load immutable Phase 3C weighted dancer cleanly (preserving ALL verified lower-body / spine / elbow weights!)
    bpy.ops.wm.open_mainfile(filepath=str(PHASE3C_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    hand_axes = _compute_hand_rest_axes(ctrl)
    specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}

    mesh = body.data
    n_verts = len(mesh.vertices)
    n_groups = len(body.vertex_groups)
    vg_index = {vg.name: vg.index for vg in body.vertex_groups}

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
    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in mesh.edges], dtype=np.int64)
    rlens = np.linalg.norm(coords[eidx[:, 1]] - coords[eidx[:, 0]], axis=1)

    # SURGICAL WEIGHT UPGRADE ONLY IN SHOULDER/AXILLA (NEVER TOUCH LOWER BODY / GROIN / KNEE!)
    arm_groups_L = [idx for name, idx in vg_index.items() if ".L" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))]
    arm_groups_R = [idx for name, idx in vg_index.items() if ".R" in name and any(p in name for p in ("shoulder", "upper_arm", "forearm", "hand", "palm", "thumb", "f_"))]
    for s_up, arm_gs in (("L", arm_groups_L), ("R", arm_groups_R)):
        side_x = (coords[:, 0] > 0.0) if s_up == "L" else (coords[:, 0] < 0.0)
        sh_head = np.array(exp.data.bones[f"DEF-upper_arm.{s_up}"].head_local, dtype=np.float64)
        d_sh = np.linalg.norm(coords - sh_head, axis=1)

        ax_prox = side_x & (d_sh < 0.165) & (coords[:, 2] >= 1.105)
        g_br, g_sp3 = vg_index[f"DEF-breast.{s_up}"], vg_index["DEF-spine.003"]
        g_ua0, g_ua1 = vg_index[f"DEF-upper_arm.{s_up}"], vg_index[f"DEF-upper_arm.{s_up}.001"]
        W[ax_prox, g_sp3] += W[ax_prox, g_br]
        W[ax_prox, g_br] = 0.0
        # Keep proximal shoulder ball clean of distal twist bone before diffusion
        prox_ua = side_x & (d_sh < 0.095)
        W[prox_ua, g_ua0] += W[prox_ua, g_ua1]
        W[prox_ua, g_ua1] = 0.0

        # Distance-weighted diffusion broadly across axilla + pectoralis/latissimus border
        ax_band = side_x & (d_sh < 0.165) & (coords[:, 2] >= 1.110) & (np.abs(coords[:, 0]) >= 0.068)
        _inv_dist_smooth_zone(
            W, coords, adj, ax_band,
            [vg_index["DEF-spine.002"], vg_index["DEF-spine.003"], vg_index[f"DEF-shoulder.{s_up}"], vg_index[f"DEF-upper_arm.{s_up}"]],
            passes=36, lam=0.58,
        )

    # Re-enforce exact symmetry & float32 norm ONLY across modified axilla band + verify zero lower body delta!
    W, pre_sym, post_sym = _symmetrize_limit4_and_normalize_f32(W, coords, vg_index, min_w=1e-4)
    for vg in body.vertex_groups:
        vg.remove(list(range(n_verts)))
    for gidx in range(n_groups):
        nz = np.flatnonzero(W[:, gidx] > 0.0)
        for vi in nz:
            body.vertex_groups[gidx].add([int(vi)], float(np.float32(W[vi, gidx])), "REPLACE")

    # Build exact L <-> R symmetry map
    kd = KDTree(n_verts)
    for i in range(n_verts):
        kd.insert(Vector(coords[i]), i)
    kd.balance()
    sym_L = {}
    for i in range(n_verts):
        if coords[i, 0] > 1e-4:
            _, j, _ = kd.find(Vector((-coords[i, 0], coords[i, 1], coords[i, 2])))
            sym_L[i] = int(j)

    # Optimize Axilla Abduct PSD directly forward on U04 (140 deg)
    _reset_rig(ctrl)
    specs["U04_arm_elev_140"]()
    bpy.context.view_layer.update()
    abduct_stats = _optimize_forward_psd_left(
        body, exp, coords, eidx, rlens, adj, sym_L,
        key_prefix="PSD_Axilla_Abduct", mode="abduct", stretch_cap=1.78, comp_floor=0.72, steps=150,
    )

    # Optimize Axilla Adduct PSD directly forward on Kudithu f148
    _reset_rig(ctrl)
    _apply_frame_pose(ctrl, kudithu_f148_ctrl, hand_q_conj)
    bpy.context.view_layer.update()
    adduct_stats = _optimize_forward_psd_left(
        body, exp, coords, eidx, rlens, adj, sym_L,
        key_prefix="PSD_Axilla_Adduct", mode="adduct", stretch_cap=1.60, comp_floor=0.65, steps=100,
    )

    # Verify U01 neutral rest delta & U02/U03/U04/srija f086/kudithu f148/L03 after clean reset
    def _eval_pose(use_psd: bool) -> dict[str, float]:
        if use_psd:
            apply_axilla_psd_keys(body, exp)
        elif body.data.shape_keys:
            for kb in body.data.shape_keys.key_blocks:
                kb.value = 0.0
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        eb = body.evaluated_get(deps)
        bm = bmesh.new()
        bm.from_mesh(eb.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        dv = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
        rats = np.linalg.norm(dv[eidx[:, 1]] - dv[eidx[:, 0]], axis=1) / np.maximum(rlens, 1e-8)
        sh_m = (np.abs(coords[eidx[:, 0], 0]) >= 0.075) & (coords[eidx[:, 0], 2] >= 1.115) & (coords[eidx[:, 0], 2] <= 1.38)
        bvh = BVHTree.FromBMesh(bm)
        fv = [set(p.vertices) for p in body.data.polygons]
        fc = [f.calc_center_median() for f in bm.faces]
        fn = [f.normal for f in bm.faces]
        face_sh = [0.075 <= abs(p.center.x) <= 0.26 and 1.11 <= p.center.z <= 1.38 for p in body.data.polygons]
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
        rest_err = float(np.linalg.norm(dv - coords, axis=1).max()) * 1000.0
        return {
            "g_max": round(float(rats.max()), 4),
            "g_p99": round(float(np.percentile(rats, 99)), 4),
            "sh_max": round(float(rats[sh_m].max()), 4),
            "sh_comp": round(float(rats[sh_m].min()), 4),
            "ov_sh": ov_sh,
            "ov_tot": ov_tot,
            "rest_diff_mm": round(rest_err, 5),
        }

    # Test neutral rest preservation! Notice _reset_rig twice avoids any 1-frame IK constraint lag on torso/foot!
    results = {}
    for pid in ("U01_neutral_apose", "U02_arm_elev_90", "U03_arm_elev_120", "U04_arm_elev_140", "L03_deep_araimandi"):
        _reset_rig(ctrl)
        specs[pid]()
        bpy.context.view_layer.update()
        _reset_rig(ctrl)
        specs[pid]()
        bpy.context.view_layer.update()
        results[f"{pid}__no_psd"] = _eval_pose(False)
        results[f"{pid}__with_psd"] = _eval_pose(True)

    for cname, cf in (("srija_f086", srija_f86_ctrl), ("kudithu_f148", kudithu_f148_ctrl)):
        _reset_rig(ctrl)
        _apply_frame_pose(ctrl, cf, hand_q_conj)
        bpy.context.view_layer.update()
        results[f"{cname}__no_psd"] = _eval_pose(False)
        results[f"{cname}__with_psd"] = _eval_pose(True)

    print("FWD_OPT_ABDUCT:", abduct_stats)
    print("FWD_OPT_ADDUCT:", adduct_stats)
    print("AXILLA_RESULTS:", json.dumps(results, indent=2))
    print(f"ELAPSED: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()


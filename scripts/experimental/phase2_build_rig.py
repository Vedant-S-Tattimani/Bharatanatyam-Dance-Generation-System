"""Phase 2 Experimental Rigging: Custom Rigify Metarig, Twist Weights, Leotard Transfer & Bone Manifest.

Builds inside isolated paths on D: (`data/blender/experimental/`).
Reads `phase1_dancer_apose.blend` & `phase1_joint_landmarks.json` and writes:
  - `data/blender/experimental/phase2_rigged_dancer.blend`
  - `data/blender/experimental/bone_mapping_manifest.json`

Addresses all verified Phase 1 findings:
  1. Forearm & upper-arm twist weight distribution (`bbones = 1` + split `.001` twist gradients for WebGL LBS).
  2. Shoulder / axilla / pectoral crease smoothing for clean high arm elevation (140 deg).
  3. Practice leotard boundary cleanup & exact `DATA_TRANSFER` vertex-group weight parity with body.
  4. Araimandi pelvis / groin / thigh / knee weight refinement.
  5. Crisp ankle / metatarsal-ball / toe separation & Rigify heel-roll foot rig (`foot_heel_ik`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_BLEND = EXP_DIR / "phase1_dancer_apose.blend"
LANDMARKS_JSON = EXP_DIR / "phase1_joint_landmarks.json"
OUT_BLEND = EXP_DIR / "phase2_rigged_dancer.blend"
MANIFEST_JSON = EXP_DIR / "bone_mapping_manifest.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _rebuild_conformed_leotard(leo_obj: bpy.types.Object, body_obj: bpy.types.Object, landmarks: dict[str, list[float]]) -> dict[int, int]:
    """Rebuild Practice_Leotard directly from HumanBody_Base quads (+3.2 mm normal offset) for zero seams & 1:1 skin weights."""
    hip_z = landmarks["joint-pelvis"][2]
    clav_z = 0.5 * (landmarks["joint-l-clavicle"][2] + landmarks["joint-r-clavicle"][2])
    sh_x = abs(landmarks["joint-l-shoulder"][0]) + 0.010
    thigh_cut = hip_z - 0.135
    neck_cut = clav_z + 0.015

    # Read body mesh in Object-independent bmesh and keep mapping from kept vertex -> original body vertex index
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    orig_layer = bm.verts.layers.int.new("orig_body_vi")
    for vi, v in enumerate(bm.verts):
        v[orig_layer] = vi

    del_faces = []
    for f in bm.faces:
        c = f.calc_center_median()
        in_body_arm_out = abs(c.x) > sh_x and c.z > (hip_z + 0.12)
        if c.z < thigh_cut or c.z > neck_cut or abs(c.x) > 0.215 or in_body_arm_out:
            del_faces.append(f)
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    bm.verts.ensure_lookup_table()
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    bm.edges.ensure_lookup_table()
    bm.normal_update()

    # Smooth ONLY boundary vertices cleanly into smooth neckline/leg cuffs (zero stairstep notches)
    border_v = [v for v in bm.verts if any(e.is_boundary for e in v.link_edges)]
    if border_v:
        for _ in range(5):
            bmesh.ops.smooth_vert(bm, verts=border_v, factor=0.55, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()

    for v in bm.verts:
        orig_x = v.co.x
        offset_vec = v.normal * 0.0034
        # Bridge narrow gluteal cleft & groin midline cleanly outward instead of crossing X=0
        if abs(orig_x) < 0.022 and v.co.z < hip_z + 0.06:
            offset_vec.x = 0.0
            if v.co.y > 0.0:
                offset_vec.y = max(offset_vec.y, 0.0036)
        v.co += offset_vec
        if abs(orig_x) > 1e-5 and (v.co.x * orig_x) < 0.0:
            v.co.x = orig_x

    leo_mesh = leo_obj.data
    bm.to_mesh(leo_mesh)
    bm.verts.ensure_lookup_table()
    vert_to_body = {new_i: int(v[orig_layer]) for new_i, v in enumerate(bm.verts)}
    bm.free()

    for poly in leo_mesh.polygons:
        poly.use_smooth = True
    leo_mesh.update()

    # Keep only clean Solidify; disable pre-ARMATURE Subsurf smoothing shift
    for mod in list(leo_obj.modifiers):
        if mod.type == "SUBSURF":
            leo_obj.modifiers.remove(mod)
        elif mod.type == "SOLIDIFY":
            mod.thickness = 0.0016
            mod.offset = 1.0
    return vert_to_body


def _build_and_align_metarig(landmarks: dict[str, list[float]], body_obj: bpy.types.Object) -> bpy.types.Object:
    """Instantiate Rigify human metarig, prune heavy face bones (keeping eyes), align pivots cleanly."""
    bpy.ops.preferences.addon_enable(module="rigify")
    bpy.ops.object.armature_human_metarig_add()
    mr = bpy.context.active_object
    mr.name = "Bharatanatyam_Metarig"

    lm = {k: Vector(v) for k, v in landmarks.items()}
    body_coords = np.array([[v.co.x, v.co.y, v.co.z] for v in body_obj.data.vertices], dtype=np.float64)

    # Estimate exact foot posterior heel & sole Y extent from body vertices
    foot_pts = body_coords[(body_coords[:, 2] < 0.045) & (body_coords[:, 0] > 0.05)]
    heel_back_y = float(foot_pts[:, 1].max()) if len(foot_pts) else 0.045
    foot_mid_x_l = float(landmarks["joint-l-ankle"][0])

    bpy.ops.object.mode_set(mode="EDIT")
    eb = mr.data.edit_bones

    # Reparent eye.L / eye.R to spine.006 (head) and drop ~85 small facial skin bones (deferred per spec)
    for side in ("L", "R"):
        eb[f"eye.{side}"].parent = eb["spine.006"]
        eb[f"eye.{side}"].use_connect = False

    remove_names = [
        b.name
        for b in list(eb)
        if b.name not in ("eye.L", "eye.R")
        and (
            b.name == "face"
            or any(p.name == "face" for p in b.parent_recursive)
        )
    ]
    for bname in remove_names:
        if bname in eb:
            eb.remove(eb[bname])

    # Helper to align bone head/tail safely
    def set_ht(bname: str, h: Vector, t: Vector) -> None:
        if bname in eb:
            eb[bname].head = h
            eb[bname].tail = t

    # Spine bottom-to-top: HM08 spine-4 is lowest (0.925m), spine-1 is highest (1.240m)
    pel = lm["joint-pelvis"]
    sp4 = lm["joint-spine-4"]
    sp3 = lm["joint-spine-3"]
    sp2 = lm["joint-spine-2"]
    sp1 = lm["joint-spine-1"]
    neck = lm["joint-neck"]
    head = lm["joint-head"]
    crown = lm["joint-head-2"]
    neck_mid = neck.lerp(head, 0.5)

    set_ht("spine", pel, sp3)
    set_ht("spine.001", sp3, sp2)
    set_ht("spine.002", sp2, sp1)
    set_ht("spine.003", sp1, neck)
    set_ht("spine.004", neck, neck_mid)
    set_ht("spine.005", neck_mid, head)
    set_ht("spine.006", head, crown)

    # Symmetric side chains
    for s_low, s_up, sx in (("l", "L", 1.0), ("r", "R", -1.0)):
        eye_c = lm[f"joint-{s_low}-eye"]
        set_ht(f"eye.{s_up}", eye_c, eye_c + Vector((0.0, -0.025, 0.0)))

        # Pelvis iliac crest support & Breast volume anchors
        set_ht(f"pelvis.{s_up}", pel, Vector((sx * 0.108, -0.045, pel.z + 0.095)))
        set_ht(f"breast.{s_up}", Vector((sx * 0.088, -0.035, 1.215)), Vector((sx * 0.088, -0.145, 1.200)))

        # Clavicle, Upper Arm, Forearm, Hand
        clav = lm[f"joint-{s_low}-clavicle"]
        sh = lm[f"joint-{s_low}-shoulder"]
        el = lm[f"joint-{s_low}-elbow"]
        wr = lm[f"joint-{s_low}-hand"]
        h_tip = lm[f"joint-{s_low}-hand-3"] + (lm[f"joint-{s_low}-hand-3"] - wr) * 0.65

        # Ensure slight natural forward elbow curve (+4mm in +Y back? Actually anatomical arm extends slightly back-outward:
        # Look at landmarks: shoulder Y=-0.021, elbow Y=-0.025, wrist Y=-0.164 -> elbow sits posteriorly to shoulder-wrist chord! Perfect Rigify IK pole!)
        set_ht(f"shoulder.{s_up}", clav, sh)
        set_ht(f"upper_arm.{s_up}", sh, el)
        set_ht(f"forearm.{s_up}", el, wr)
        set_ht(f"hand.{s_up}", wr, h_tip)

        # Metacarpal palm arches (palm.01..04) + 5 articulated fingers (3 phalanges each)
        # Note: HM08 finger-1=thumb, 2=index, 3=middle, 4=ring, 5=pinky
        rig_fingers = [
            ("thumb", 1, None),
            ("f_index", 2, "palm.01"),
            ("f_middle", 3, "palm.02"),
            ("f_ring", 4, "palm.03"),
            ("f_pinky", 5, "palm.04"),
        ]
        for rname, fidx, palm_name in rig_fingers:
            p1 = lm[f"joint-{s_low}-finger-{fidx}-1"]
            p2 = lm[f"joint-{s_low}-finger-{fidx}-2"]
            p3 = lm[f"joint-{s_low}-finger-{fidx}-3"]
            p4 = lm[f"joint-{s_low}-finger-{fidx}-4"]
            if palm_name:
                palm_base = wr.lerp(p1, 0.28)
                set_ht(f"{palm_name}.{s_up}", palm_base, p1)
            set_ht(f"{rname}.01.{s_up}", p1, p2)
            set_ht(f"{rname}.02.{s_up}", p2, p3)
            set_ht(f"{rname}.03.{s_up}", p3, p4)

        # Leg chain: Thigh, Shin, Foot (ankle -> ball), Toe (ball -> tip), Heel roll pivot (Z=0.0)
        hip = lm[f"joint-{s_low}-upper-leg"]
        knee = lm[f"joint-{s_low}-knee"]
        # Ensure knee has slight clean anterior apex (-Y) relative to hip-ankle line so IK never locks backward
        hip_ank_y_at_knee = 0.5 * (hip.y + lm[f"joint-{s_low}-ankle"].y)
        if knee.y > hip_ank_y_at_knee - 0.015:
            knee = Vector((knee.x, hip_ank_y_at_knee - 0.022, knee.z))
        ank = lm[f"joint-{s_low}-ankle"]
        ball = lm[f"joint-{s_low}-foot-1"]  # Verified HM08 metatarsal ball landmark!
        toe_tip = lm[f"joint-{s_low}-foot-2"]  # Verified HM08 distal toe-tip landmark!
        ball_ground = Vector((ball.x, ball.y, 0.016))
        toe_ground = Vector((toe_tip.x, toe_tip.y, 0.016))

        set_ht(f"thigh.{s_up}", hip, knee)
        set_ht(f"shin.{s_up}", knee, ank)
        set_ht(f"foot.{s_up}", ank, ball_ground)
        set_ht(f"toe.{s_up}", ball_ground, toe_ground)

        # Heel pivot sits flat on Z=0 at posterior calcaneus edge, oriented inner->outer (+X on L, -X on R)
        hx = sx * foot_mid_x_l
        set_ht(f"heel.02.{s_up}", Vector((hx - sx * 0.030, heel_back_y - 0.008, 0.0)), Vector((hx + sx * 0.030, heel_back_y - 0.008, 0.0)))

    # Recalculate clean limb rolls aligned for predictable X-primary flexion
    for bname in ("spine", "spine.001", "spine.002", "spine.003", "spine.004", "spine.005", "spine.006"):
        eb[bname].roll = 0.0
    for s_up in ("L", "R"):
        for bname in (f"thigh.{s_up}", f"shin.{s_up}"):
            eb[bname].align_roll(Vector((0.0, -1.0, 0.0)))
        for bname in (f"foot.{s_up}", f"toe.{s_up}", f"eye.{s_up}"):
            eb[bname].align_roll(Vector((0.0, 0.0, 1.0)))
        for bname in (f"upper_arm.{s_up}", f"forearm.{s_up}"):
            eb[bname].align_roll(Vector((0.0, 0.0, 1.0)))

    bpy.ops.object.mode_set(mode="OBJECT")

    # Configure eye Rigify types & enforce bbones=1 so LBS deformation matches WebGL glTF accurately
    mr.pose.bones["eye.L"].rigify_type = "basic.super_copy"
    mr.pose.bones["eye.L"].rigify_parameters.super_copy_widget_type = "circle"
    mr.pose.bones["eye.R"].rigify_type = "basic.super_copy"
    mr.pose.bones["eye.R"].rigify_parameters.super_copy_widget_type = "circle"

    for pname in ("spine", "upper_arm.L", "upper_arm.R", "thigh.L", "thigh.R"):
        pb = mr.pose.bones[pname]
        if hasattr(pb.rigify_parameters, "bbones"):
            pb.rigify_parameters.bbones = 1
    for pname in ("upper_arm.L", "upper_arm.R", "thigh.L", "thigh.R"):
        pb = mr.pose.bones[pname]
        if hasattr(pb.rigify_parameters, "rotation_axis"):
            pb.rigify_parameters.rotation_axis = "x"
        if hasattr(pb.rigify_parameters, "segments"):
            pb.rigify_parameters.segments = 2

    return mr


def _refine_anatomical_weights(
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
    landmarks: dict[str, list[float]],
) -> None:
    """Refine LBS skin weights on HumanBody_Base:
    1. Smooth shoulder/axilla transition across chest/clavicle/proximal upper_arm.
    2. Enforce linear twist distribution across 2-segment upper_arm & forearm (.001 bones).
    3. Smooth Araimandi pelvic/hip/groin/knee weight curves + thigh twist distribution.
    4. Cleanly partition heel/foot arch vs metatarsal toe phalanges.
    5. Mirror left/right weights strictly symmetrically & normalize to 1.0.
    """
    lm = {k: Vector(v) for k, v in landmarks.items()}
    mesh = body_obj.data
    n_verts = len(mesh.vertices)

    # Ensure all DEF-* vertex groups exist on body_obj
    vg_index = {vg.name: vg.index for vg in body_obj.vertex_groups}
    for b in rig_obj.data.bones:
        if b.use_deform and b.name not in vg_index:
            vg = body_obj.vertex_groups.new(name=b.name)
            vg_index[b.name] = vg.index

    # Extract dense (N_verts, N_groups) weight matrix
    n_groups = len(body_obj.vertex_groups)
    W = np.zeros((n_verts, n_groups), dtype=np.float64)
    coords = np.zeros((n_verts, 3), dtype=np.float64)
    for vi, v in enumerate(mesh.vertices):
        coords[vi] = (v.co.x, v.co.y, v.co.z)
        for g in v.groups:
            if g.group < n_groups:
                W[vi, g.group] = g.weight

    # Build vertex adjacency graph for fast masked Laplacian smoothing
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        adj[a].append(b)
        adj[b].append(a)

    def smooth_region(mask: np.ndarray, group_names: tuple[str, ...], passes: int = 4, lam: float = 0.5) -> None:
        gids = [vg_index[n] for n in group_names if n in vg_index]
        if not gids:
            return
        idxs = np.where(mask)[0]
        for _ in range(passes):
            W_new = W.copy()
            for vi in idxs:
                nbs = adj[vi]
                if not nbs:
                    continue
                row_total_orig = W[vi, gids].sum()
                if row_total_orig < 1e-6:
                    continue
                nb_mean = W[nbs][:, gids].mean(axis=0)
                blended = (1.0 - lam) * W[vi, gids] + lam * nb_mean
                s = blended.sum()
                if s > 1e-6:
                    W_new[vi, gids] = blended * (row_total_orig / s)
            W[:] = W_new

    def smoothstep(t: np.ndarray) -> np.ndarray:
        tc = np.clip(t, 0.0, 1.0)
        return tc * tc * (3.0 - 2.0 * tc)

    # --- 1. Two-segment Forearm & Upper-Arm linear twist split ---
    for s_low, s_up in (("l", "L"), ("r", "R")):
        sh = np.array(lm[f"joint-{s_low}-shoulder"])
        el = np.array(lm[f"joint-{s_low}-elbow"])
        wr = np.array(lm[f"joint-{s_low}-hand"])

        g_ua0 = vg_index.get(f"DEF-upper_arm.{s_up}")
        g_ua1 = vg_index.get(f"DEF-upper_arm.{s_up}.001")
        g_fa0 = vg_index.get(f"DEF-forearm.{s_up}")
        g_fa1 = vg_index.get(f"DEF-forearm.{s_up}.001")

        # Re-partition any weight held on (ua0 + ua1) smoothly along shoulder -> elbow axis
        if g_ua0 is not None and g_ua1 is not None:
            vec_ua = el - sh
            len_ua_sq = float(np.dot(vec_ua, vec_ua))
            t_ua = np.dot(coords - sh, vec_ua) / max(len_ua_sq, 1e-6)
            ua_tot = W[:, g_ua0] + W[:, g_ua1]
            # Smooth twist handover across central 20%..80% of upper arm
            f_ua1 = smoothstep((t_ua - 0.15) / 0.70)
            has_ua = ua_tot > 1e-4
            W[has_ua, g_ua1] = ua_tot[has_ua] * f_ua1[has_ua]
            W[has_ua, g_ua0] = ua_tot[has_ua] * (1.0 - f_ua1[has_ua])

        # Re-partition any weight held on (fa0 + fa1) cleanly along elbow -> wrist axis
        if g_fa0 is not None and g_fa1 is not None:
            vec_fa = wr - el
            len_fa_sq = float(np.dot(vec_fa, vec_fa))
            t_fa = np.dot(coords - el, vec_fa) / max(len_fa_sq, 1e-6)
            fa_tot = W[:, g_fa0] + W[:, g_fa1]
            # Proximal 15% holds 0% wrist roll; ramps smoothly to 100% of forearm weight onto .001 at 85%
            f_fa1 = smoothstep((t_fa - 0.12) / 0.72)
            has_fa = fa_tot > 1e-4
            W[has_fa, g_fa1] = fa_tot[has_fa] * f_fa1[has_fa]
            W[has_fa, g_fa0] = fa_tot[has_fa] * (1.0 - f_fa1[has_fa])

        # --- 2. Shoulder / Axilla / Chest smoothing for 140 deg elevation (keep rib/breast bleed tightly localized) ---
        d_sh = np.linalg.norm(coords - sh, axis=1)
        smooth_region(
            d_sh < 0.105,
            (
                "DEF-spine.003",
                f"DEF-shoulder.{s_up}",
                f"DEF-upper_arm.{s_up}",
                f"DEF-upper_arm.{s_up}.001",
            ),
            passes=4,
            lam=0.50,
        )

        # --- 3. Elbow bend zone smoothing ---
        d_el = np.linalg.norm(coords - el, axis=1)
        smooth_region(
            d_el < 0.085,
            (f"DEF-upper_arm.{s_up}", f"DEF-upper_arm.{s_up}.001", f"DEF-forearm.{s_up}", f"DEF-forearm.{s_up}.001"),
            passes=4,
            lam=0.50,
        )

        # --- 4. Araimandi Hip / Pelvis / Knee weight refinement ---
        hip = np.array(lm[f"joint-{s_low}-upper-leg"])
        knee = np.array(lm[f"joint-{s_low}-knee"])
        ank = np.array(lm[f"joint-{s_low}-ankle"])

        g_th0 = vg_index.get(f"DEF-thigh.{s_up}")
        g_th1 = vg_index.get(f"DEF-thigh.{s_up}.001")
        g_sh0 = vg_index.get(f"DEF-shin.{s_up}")
        g_sh1 = vg_index.get(f"DEF-shin.{s_up}.001")

        if g_th0 is not None and g_th1 is not None:
            vec_th = knee - hip
            t_th = np.dot(coords - hip, vec_th) / max(float(np.dot(vec_th, vec_th)), 1e-6)
            th_tot = W[:, g_th0] + W[:, g_th1]
            f_th1 = smoothstep((t_th - 0.18) / 0.65)
            has_th = th_tot > 1e-4
            W[has_th, g_th1] = th_tot[has_th] * f_th1[has_th]
            W[has_th, g_th0] = th_tot[has_th] * (1.0 - f_th1[has_th])

        if g_sh0 is not None and g_sh1 is not None:
            vec_sn = ank - knee
            t_sn = np.dot(coords - knee, vec_sn) / max(float(np.dot(vec_sn, vec_sn)), 1e-6)
            sn_tot = W[:, g_sh0] + W[:, g_sh1]
            f_sn1 = smoothstep((t_sn - 0.20) / 0.65)
            has_sn = sn_tot > 1e-4
            W[has_sn, g_sh1] = sn_tot[has_sn] * f_sn1[has_sn]
            W[has_sn, g_sh0] = sn_tot[has_sn] * (1.0 - f_sn1[has_sn])

        d_hip = np.linalg.norm(coords - hip, axis=1)
        smooth_region(
            d_hip < 0.165,
            ("DEF-spine", "DEF-spine.001", f"DEF-pelvis.{s_up}", f"DEF-thigh.{s_up}", f"DEF-thigh.{s_up}.001"),
            passes=6,
            lam=0.55,
        )
        d_knee = np.linalg.norm(coords - knee, axis=1)
        smooth_region(
            d_knee < 0.095,
            (f"DEF-thigh.{s_up}", f"DEF-thigh.{s_up}.001", f"DEF-shin.{s_up}", f"DEF-shin.{s_up}.001"),
            passes=4,
            lam=0.50,
        )

        # --- 5. Foot / Metatarsal Ball / Toe strict cleanup ---
        ball = np.array(lm[f"joint-{s_low}-foot-1"])
        g_ft = vg_index.get(f"DEF-foot.{s_up}")
        g_toe = vg_index.get(f"DEF-toe.{s_up}")
        if g_ft is not None and g_toe is not None:
            side_match = (coords[:, 0] > 0.04) if s_up == "L" else (coords[:, 0] < -0.04)
            is_foot = side_match & (coords[:, 2] < ank[2] + 0.03)
            # Clear shin bleed below sole arch & strictly partition toes anterior to ball[1]
            toes_blend = smoothstep((ball[1] - coords[:, 1] + 0.012) / 0.024)
            ft_toe_tot = W[:, g_ft] + W[:, g_toe]
            fix_m = is_foot & (ft_toe_tot > 1e-4)
            W[fix_m, g_toe] = ft_toe_tot[fix_m] * toes_blend[fix_m]
            W[fix_m, g_ft] = ft_toe_tot[fix_m] * (1.0 - toes_blend[fix_m])

    # Normalize & prune near-zero weights (< 1e-4)
    W[W < 1e-4] = 0.0
    row_sums = W.sum(axis=1, keepdims=True)
    valid_rows = row_sums[:, 0] > 1e-6
    W[valid_rows] /= row_sums[valid_rows]

    # Enforce strict L/R weight mirror symmetry across X=0 pairs
    name_by_idx = {v: k for k, v in vg_index.items()}
    mirror_group = {}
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

    used_sym = np.zeros(n_verts, dtype=bool)
    for i in np.argsort(-np.abs(coords[:, 0])):
        if used_sym[i]:
            continue
        if abs(coords[i, 0]) < 1e-4:
            # Midline verts: average L/R groups cleanly
            avg_row = W[i].copy()
            for gidx, midx in mirror_group.items():
                if gidx < midx:
                    mval = 0.5 * (avg_row[gidx] + avg_row[midx])
                    avg_row[gidx] = mval
                    avg_row[midx] = mval
            W[i] = avg_row
            used_sym[i] = True
            continue
        mir = np.array([-coords[i, 0], coords[i, 1], coords[i, 2]])
        dists = np.linalg.norm(coords - mir, axis=1)
        dists[used_sym] = 1e9
        j = int(np.argmin(dists))
        if j != i and dists[j] < 0.02:
            # Map W[j] groups onto L-frame and average with W[i]
            row_j_mapped = np.zeros(n_groups, dtype=np.float64)
            for gidx in range(n_groups):
                row_j_mapped[gidx] = W[j, mirror_group[gidx]]
            mean_i = 0.5 * (W[i] + row_j_mapped)
            s = mean_i.sum()
            if s > 1e-6:
                mean_i /= s
            W[i] = mean_i
            row_j_out = np.zeros(n_groups, dtype=np.float64)
            for gidx in range(n_groups):
                row_j_out[mirror_group[gidx]] = mean_i[gidx]
            W[j] = row_j_out
            used_sym[i] = True
            used_sym[j] = True
        else:
            used_sym[i] = True

    # Write finalized weights back to Blender vertex groups
    for vi in range(n_verts):
        v = mesh.vertices[vi]
        for vg in body_obj.vertex_groups:
            vg.remove([vi])
        nz = np.where(W[vi] > 1e-4)[0]
        for gidx in nz:
            body_obj.vertex_groups[int(gidx)].add([vi], float(W[vi, gidx]), "REPLACE")


def _export_bone_manifest(rig_obj: bpy.types.Object) -> dict[str, Any]:
    """Document every exported DEF-* bone with parent chain, role, Blender & glTF rest transforms, and Three.js name."""
    def _to_gltf_pos(v: Vector) -> list[float]:
        # Blender (x, y, z) -> glTF Y-up (+X right, +Z_bl -> +Y_gltf, -Y_bl -> +Z_gltf)
        return [round(float(v.x), 5), round(float(v.z), 5), round(float(-v.y), 5)]

    def _resolve_deform_parent(bone: bpy.types.Bone) -> str | None:
        """Resolve intended connected glTF deform parent, bridging Rigify ORG-* parents cleanly."""
        cur = bone.parent
        while cur is not None:
            if cur.use_deform and cur.name.startswith("DEF-"):
                return cur.name
            cur = cur.parent
        # Explicit anatomical parent bridge when Rigify parents DEF-* onto non-deform ORG-* anchors
        bname = bone.name
        side = ".L" if ".L" in bname else (".R" if ".R" in bname else "")
        if bname.startswith(("DEF-pelvis.", "DEF-thigh.")):
            return "DEF-spine"
        if bname.startswith(("DEF-shoulder.", "DEF-breast.")):
            return "DEF-spine.003"
        if bname.startswith("DEF-upper_arm.") and not bname.endswith(".001"):
            return f"DEF-shoulder{side}"
        if bname.startswith("DEF-eye."):
            return "DEF-spine.006"
        return None

    def _role_and_three_name(bname: str) -> tuple[str, str, bool]:
        base = bname.removeprefix("DEF-")
        side = "_L" if ".L" in base else ("_R" if ".R" in base else "")
        clean = base.replace(".L", "").replace(".R", "")

        if clean == "spine":
            return "pelvis_root", "hips", True
        if clean == "spine.001":
            return "lumbar_spine", "spine", True
        if clean == "spine.002":
            return "lower_thorax", "spine_01", True
        if clean == "spine.003":
            return "upper_chest", "chest", True
        if clean == "spine.004":
            return "lower_neck", "neck", True
        if clean == "spine.005":
            return "upper_neck", "neck_01", True
        if clean == "spine.006":
            return "cranium_head", "head", True
        if clean == "eye":
            return "eyeball_gaze", f"eye{side}", True
        if clean == "pelvis":
            return "iliac_pelvis_support", f"pelvisSupport{side}", False
        if clean == "breast":
            return "pectoral_volume_support", f"chestVolume{side}", False
        if clean == "shoulder":
            return "clavicle_collarbone", f"shoulder{side}", True
        if clean == "upper_arm":
            return "proximal_upper_arm", f"upperArm{side}", True
        if clean == "upper_arm.001":
            return "distal_upper_arm_twist", f"upperArmTwist{side}", True
        if clean == "forearm":
            return "proximal_forearm", f"forearm{side}", True
        if clean == "forearm.001":
            return "distal_forearm_pronation_twist", f"forearmTwist{side}", True
        if clean == "hand":
            return "wrist_carpus", f"hand{side}", True
        if clean.startswith("palm."):
            idx = clean.split(".")[1]
            return f"metacarpal_palm_arch_{idx}", f"palm{idx}{side}", True
        if any(clean.startswith(p) for p in ("thumb.", "f_index.", "f_middle.", "f_ring.", "f_pinky.")):
            fname_raw, seg = clean.split(".")
            fname = fname_raw.removeprefix("f_")
            seg_num = int(seg)
            return f"{fname}_phalanx_{seg_num}", f"{fname}{seg_num}{side}", True
        if clean == "thigh":
            return "proximal_thigh_hip", f"thigh{side}", True
        if clean == "thigh.001":
            return "distal_thigh_turnout_twist", f"thighTwist{side}", True
        if clean == "shin":
            return "proximal_shin_knee", f"shin{side}", True
        if clean == "shin.001":
            return "distal_shin_ankle_twist", f"shinTwist{side}", True
        if clean == "foot":
            return "ankle_arch_foot", f"foot{side}", True
        if clean == "toe":
            return "metatarsal_toes", f"toe{side}", True
        return "anatomical_deform", f"{clean}{side}", False

    gl_conv = Matrix(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))

    entries: list[dict[str, Any]] = []
    for b in rig_obj.data.bones:
        if not (b.use_deform and b.name.startswith("DEF-")):
            continue
        def_parent = _resolve_deform_parent(b)
        role, three_name, req_rt = _role_and_three_name(b.name)

        world_mat_gl = gl_conv @ b.matrix_local @ gl_conv.inverted()
        if def_parent:
            p_world_gl = gl_conv @ rig_obj.data.bones[def_parent].matrix_local @ gl_conv.inverted()
            rel_mat_gl = p_world_gl.inverted() @ world_mat_gl
        else:
            rel_mat_gl = world_mat_gl

        pos_gl = rel_mat_gl.to_translation()
        quat_gl = rel_mat_gl.to_quaternion()

        entries.append({
            "blender_deform_bone": b.name,
            "anatomical_role": role,
            "parent_deform_bone": def_parent,
            "rigify_internal_parent": b.parent.name if b.parent else None,
            "threejs_name": three_name,
            "required_for_runtime_animation": req_rt,
            "rest_transform": {
                "blender_head_m": [round(float(x), 5) for x in b.head_local],
                "blender_tail_m": [round(float(x), 5) for x in b.tail_local],
                "gltf_world_head_m": _to_gltf_pos(b.head_local),
                "gltf_local_translation_m": [round(float(x), 5) for x in pos_gl],
                "gltf_local_quaternion_xyzw": [round(float(quat_gl.x), 5), round(float(quat_gl.y), 5), round(float(quat_gl.z), 5), round(float(quat_gl.w), 5)],
            },
        })

    manifest = {
        "schema_version": "1.0",
        "rig_name": rig_obj.name,
        "rigify_blender_version": bpy.app.version_string,
        "export_rule": "Export ONLY DEF-* deform bones (use_deform=True, export_def_bones=True); strip all CTRL/MCH/ORG bones for WebGL runtime.",
        "deform_bone_count": len(entries),
        "runtime_required_count": sum(1 for e in entries if e["required_for_runtime_animation"]),
        "total_rigify_control_rig_bones": len(rig_obj.data.bones),
        "bones": entries,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    _ensure_d_temp()
    landmarks = json.loads(LANDMARKS_JSON.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(IN_BLEND))

    body_obj = bpy.data.objects["HumanBody_Base"]
    leo_obj = bpy.data.objects["Practice_Leotard"]
    head_children = [bpy.data.objects[n] for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue")]

    # Priority 1.3 pre-step: rebuild clean Practice_Leotard directly from HumanBody_Base quads (+3.2 mm normal offset)
    vert_to_body = _rebuild_conformed_leotard(leo_obj, body_obj, landmarks)

    # Priority 2: Build & generate custom Rigify rig
    metarig = _build_and_align_metarig(landmarks, body_obj)
    bpy.ops.object.select_all(action="DESELECT")
    metarig.select_set(True)
    bpy.context.view_layer.objects.active = metarig
    bpy.ops.pose.rigify_generate()

    rig_obj = [o for o in bpy.data.objects if o.type == "ARMATURE" and o != metarig][0]
    rig_obj.name = "Experimental_Dancer_Rig"
    # Remove intermediate metarig from runtime workspace cleanly
    bpy.data.objects.remove(metarig, do_unlink=True)

    # Ensure strictly DEF-* bones have use_deform=True
    for b in rig_obj.data.bones:
        b.use_deform = b.name.startswith("DEF-")

    # Priority 3: Automatic baseline weights on body ONLY -> anatomical weight sculpting
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    rig_obj.select_set(True)
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    for mod in body_obj.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = False  # Strictly Three.js Linear Blend Skinning!

    _refine_anatomical_weights(body_obj, rig_obj, landmarks)

    # Copy exact refined skin weights 1:1 from mapped body vertices onto Practice_Leotard
    leo_obj.parent = rig_obj
    for mod in list(leo_obj.modifiers):
        if mod.type == "ARMATURE":
            leo_obj.modifiers.remove(mod)
    for vg in list(leo_obj.vertex_groups):
        leo_obj.vertex_groups.remove(vg)

    body_vg_names = {vg.index: vg.name for vg in body_obj.vertex_groups}
    leo_vgs = {vg.name: leo_obj.vertex_groups.new(name=vg.name) for vg in body_obj.vertex_groups}
    for new_vi, orig_vi in vert_to_body.items():
        for g in body_obj.data.vertices[orig_vi].groups:
            if g.weight > 1e-4 and g.group in body_vg_names:
                leo_vgs[body_vg_names[g.group]].add([new_vi], float(g.weight), "REPLACE")

    arm_leo = leo_obj.modifiers.new("Armature", "ARMATURE")
    arm_leo.object = rig_obj
    arm_leo.use_deform_preserve_volume = False
    # Reorder Armature BEFORE Solidify so deformation runs cleanly on base quads first!
    bpy.context.view_layer.objects.active = leo_obj
    bpy.ops.object.modifier_move_to_index(modifier=arm_leo.name, index=0)

    # Bind Eyes & Mouth rigidly to exact DEF-eye.L / DEF-eye.R / DEF-spine.006
    head_bind_map = {
        "Eye_L": "DEF-eye.L",
        "Eye_R": "DEF-eye.R",
        "UpperTeeth": "DEF-spine.006",
        "LowerTeeth": "DEF-spine.006",
        "Tongue": "DEF-spine.006",
    }
    for obj in head_children:
        obj.parent = rig_obj
        for vg in list(obj.vertex_groups):
            obj.vertex_groups.remove(vg)
        vg = obj.vertex_groups.new(name=head_bind_map[obj.name])
        vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        for m in list(obj.modifiers):
            if m.type == "ARMATURE":
                obj.modifiers.remove(m)
        m = obj.modifiers.new("Armature", "ARMATURE")
        m.object = rig_obj
        m.use_deform_preserve_volume = False

    manifest = _export_bone_manifest(rig_obj)

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"PHASE2_BUILD_OK -> {OUT_BLEND} | DEF_BONES={manifest['deform_bone_count']} | RUNTIME_REQ={manifest['runtime_required_count']} | TOTAL_RIG={manifest['total_rigify_control_rig_bones']}")


if __name__ == "__main__":
    main()


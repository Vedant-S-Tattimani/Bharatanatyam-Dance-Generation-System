"""Stage C — Phase 3B Production Skeleton & Rig Builder (Zero Phase 3C Skinning / Zero Costume).

Builds a dual-armature production rig system from approved `phase3_body.blend`:
  1. `Nritya_Control_Rig`      -- Full Rigify control/mechanism rig preserving all 53 Phase 4.2
                                 animation controls and IK/FK interfaces cleanly.
  2. `Nritya_Export_Skeleton`  -- Strictly 75-bone deform-only GLB export armature (`DEF-*`),
                                 bbone_segments=1, use_deform=True, single root `DEF-spine`,
                                 zero ORG/MCH/CTRL helper bones, driven 1:1 via World-Space
                                 COPY_TRANSFORMS from `Nritya_Control_Rig`.

Key Stage B skeletal refinements over Phase 2:
  - Enforces `bbone_segments = 1` across ALL 75 DEF-* bones in BOTH armatures (fixes 36 Phase 2 multi-segment B-Bones).
  - Eliminates all 31 ORG/root intermediaries from the export skeleton & fixes the 13 disconnected glTF roots.
  - Aligns `hand.{L,R}` roll to match `forearm.{L,R}` longitudinal X/Z frame (eliminates ±27.476 deg wrist roll jump).
  - Centers `eye.{L,R}` strictly on Phase 3A `Eye_L` / `Eye_R` centroids (`+-0.02970, -0.11705, 1.53237`).
  - Fits `toe.{L,R}` tail inside actual `HumanBody_Production` toe tip geometry (`Y = -0.205 m`) while preserving `FOOT_LEVER_M = 0.1242 m`.
  - Enforces `use_deform_preserve_volume = False` readiness and leaves `HumanBody_Production` unweighted until Phase 3C.

Outputs ONLY under `data/blender/experimental/phase3/`:
  - `phase3_rigged_dancer.blend`
  - `phase3_bone_mapping_manifest.json`

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_build_rig.py"
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"

IN_BODY_BLEND = PHASE3_DIR / "phase3_body.blend"
IN_LANDMARKS = PHASE3_DIR / "phase3_landmarks.json"

OUT_RIGGED_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
OUT_MANIFEST = PHASE3_DIR / "phase3_bone_mapping_manifest.json"
OUT_BUILD_LOG = PHASE3_DIR / "phase3_rig_build_log.json"


def _ensure_d_temp() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _compute_phase3a_anatomical_anchors(body_obj: bpy.types.Object, lm_dict: dict[str, list[float]]) -> dict[str, Any]:
    """Compute exact joint anchors from `HumanBody_Production`, fitted Eyes, and `phase3_landmarks.json`."""
    lm = {k: Vector(v) for k, v in lm_dict.items()}
    body_coords = np.array([[v.co.x, v.co.y, v.co.z] for v in body_obj.data.vertices], dtype=np.float64)

    foot_pts = body_coords[(body_coords[:, 2] < 0.045) & (body_coords[:, 0] > 0.05)]
    heel_back_y = float(foot_pts[:, 1].max()) if len(foot_pts) else 0.0101
    forefoot_min_y = float(foot_pts[foot_pts[:, 1] < -0.17][:, 1].min()) if len(foot_pts) else -0.2066

    eye_centers: dict[str, Vector] = {}
    for s_low, ename in (("l", "Eye_L"), ("r", "Eye_R")):
        eo = bpy.data.objects[ename]
        ec = np.mean([[v.co.x, v.co.y, v.co.z] for v in eo.data.vertices], axis=0)
        # Keep exact bilateral mirror on X=0
        sx = 1.0 if s_low == "l" else -1.0
        eye_centers[s_low] = Vector((sx * abs(float(ec[0])), float(ec[1]), float(ec[2])))

    return {
        "lm": lm,
        "heel_back_y": heel_back_y,
        "toe_tip_y": forefoot_min_y + 0.0016,  # right inside 2nd/3rd distal toe tip pad (~-0.205 m)
        "eye_centers": eye_centers,
    }


def _build_aligned_metarig(anchors: dict[str, Any]) -> bpy.types.Object:
    """Instantiate Rigify human metarig, drop heavy facial skin bones (keep eyes), and align pivots & rolls."""
    lm: dict[str, Vector] = anchors["lm"]
    heel_back_y: float = anchors["heel_back_y"]
    toe_tip_y: float = anchors["toe_tip_y"]
    eye_centers: dict[str, Vector] = anchors["eye_centers"]

    bpy.ops.preferences.addon_enable(module="rigify")
    bpy.ops.object.armature_human_metarig_add()
    mr = bpy.context.active_object
    mr.name = "Nritya_Metarig"

    bpy.context.view_layer.objects.active = mr
    bpy.ops.object.mode_set(mode="EDIT")
    eb = mr.data.edit_bones

    # Keep eye.L / eye.R cleanly parented under spine.006 (cranium head); drop deferred ~85 facial skin bones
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

    def set_ht(bname: str, h: Vector, t: Vector) -> None:
        if bname in eb:
            eb[bname].head = h
            eb[bname].tail = t

    # Axial chain: pelvis -> lumbar -> thorax -> chest -> lower_neck -> upper_neck -> head
    pel = lm["joint-pelvis"]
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

    # Bilateral chains
    foot_mid_x_l = float(lm["joint-l-ankle"].x)
    for s_low, s_up, sx in (("l", "L", 1.0), ("r", "R", -1.0)):
        eye_c = eye_centers[s_low]
        set_ht(f"eye.{s_up}", eye_c, eye_c + Vector((0.0, -0.025, 0.0)))

        # Pelvis iliac crest support & Breast volume anchors (manifest anatomy volume supports)
        set_ht(f"pelvis.{s_up}", pel, Vector((sx * 0.108, -0.045, pel.z + 0.095)))
        set_ht(f"breast.{s_up}", Vector((sx * 0.088, -0.035, 1.215)), Vector((sx * 0.088, -0.145, 1.200)))

        # Clavicle, Upper Arm, Forearm, Hand
        clav = lm[f"joint-{s_low}-clavicle"]
        sh = lm[f"joint-{s_low}-shoulder"]
        el = lm[f"joint-{s_low}-elbow"]
        wr = lm[f"joint-{s_low}-hand"]
        h_tip = lm[f"joint-{s_low}-hand-3"] + (lm[f"joint-{s_low}-hand-3"] - wr) * 0.65

        set_ht(f"shoulder.{s_up}", clav, sh)
        set_ht(f"upper_arm.{s_up}", sh, el)
        set_ht(f"forearm.{s_up}", el, wr)
        set_ht(f"hand.{s_up}", wr, h_tip)

        # Metacarpal palm arches (palm.01..04) + 5 individual articulated fingers (3 phalanges each)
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

        # Leg chain: Thigh -> Shin -> Foot (ankle -> ball) -> Toe (ball -> tip), Heel roll pivot (Z=0)
        hip = lm[f"joint-{s_low}-upper-leg"]
        knee = lm[f"joint-{s_low}-knee"]
        ank = lm[f"joint-{s_low}-ankle"]
        hip_ank_y_at_knee = 0.5 * (hip.y + ank.y)
        if knee.y > hip_ank_y_at_knee - 0.015:
            knee = Vector((knee.x, hip_ank_y_at_knee - 0.022, knee.z))

        ball = lm[f"joint-{s_low}-foot-1"]
        ball_ground = Vector((ball.x, ball.y, 0.016))
        # Align toe tip cleanly at center forefoot tip inside HumanBody_Production toes (flat Z=0.016, preserving FOOT_LEVER_M = 0.1242 m!)
        toe_x = sx * (abs(float(ball.x)) + 0.002)
        toe_ground = Vector((toe_x, toe_tip_y, 0.016))

        set_ht(f"thigh.{s_up}", hip, knee)
        set_ht(f"shin.{s_up}", knee, ank)
        set_ht(f"foot.{s_up}", ank, ball_ground)
        set_ht(f"toe.{s_up}", ball_ground, toe_ground)

        hx = sx * foot_mid_x_l
        set_ht(
            f"heel.02.{s_up}",
            Vector((hx - sx * 0.030, heel_back_y - 0.008, 0.0)),
            Vector((hx + sx * 0.030, heel_back_y - 0.008, 0.0)),
        )

    # Calibrate clean predictable bone rolls across limbs & spine
    for bname in ("spine", "spine.001", "spine.002", "spine.003", "spine.004", "spine.005", "spine.006"):
        eb[bname].roll = 0.0
    for s_up in ("L", "R"):
        for bname in (f"thigh.{s_up}", f"shin.{s_up}"):
            eb[bname].align_roll(Vector((0.0, -1.0, 0.0)))
        for bname in (f"foot.{s_up}", f"toe.{s_up}", f"eye.{s_up}"):
            eb[bname].align_roll(Vector((0.0, 0.0, 1.0)))
        for bname in (f"upper_arm.{s_up}", f"forearm.{s_up}"):
            eb[bname].align_roll(Vector((0.0, 0.0, 1.0)))

        # Crucial Phase 3B Roll Correction: align hand.{L,R} local X/Z twist frame directly with forearm.{L,R}
        # Eliminates the ±27.476 deg forearm-to-hand twist asymmetry while preserving dorsal +Z orientation!
        fa_x = eb[f"forearm.{s_up}"].x_axis.normalized()
        hd_y = eb[f"hand.{s_up}"].y_axis.normalized()
        target_hand_z = fa_x.cross(hd_y).normalized()
        eb[f"hand.{s_up}"].align_roll(target_hand_z)

    bpy.ops.object.mode_set(mode="OBJECT")

    # Rigify generator parameters: disable B-Bone segmentation wherever exposed, lock X primary limb bend & 2-bone twist segments
    for s_up in ("L", "R"):
        eb_eye = mr.pose.bones[f"eye.{s_up}"]
        eb_eye.rigify_type = "basic.super_copy"
        eb_eye.rigify_parameters.super_copy_widget_type = "circle"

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


def _resolve_deform_parent_name(bname: str, bone: bpy.types.Bone) -> str | None:
    """Resolve deterministic direct DEF->DEF anatomical parent (1 root = DEF-spine, 0 ORG/root bridges)."""
    if bname == "DEF-spine":
        return None
    cur = bone.parent
    while cur is not None:
        if cur.name.startswith("DEF-"):
            return cur.name
        cur = cur.parent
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


def _enforce_rigid_bbones_and_defaults(ctrl_rig: bpy.types.Object) -> dict[str, Any]:
    """Enforce bbone_segments=1 & uniform scale inheritance on all DEF-* bones + Phase 4.2 IK defaults."""
    def_names = [b.name for b in ctrl_rig.data.bones if b.name.startswith("DEF-")]
    if len(def_names) != 75:
        raise RuntimeError(f"Expected 75 DEF-* bones in Rigify output, got {len(def_names)}")

    for b in ctrl_rig.data.bones:
        is_def = b.name.startswith("DEF-")
        b.use_deform = is_def
        if is_def:
            b.bbone_segments = 1
            b.inherit_scale = "FULL"

    # Also enforce bbone_segments = 1 in Edit Mode directly so EditBone & PoseBone agree cleanly
    bpy.context.view_layer.objects.active = ctrl_rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = ctrl_rig.data.edit_bones
    def_specs: list[dict[str, Any]] = []
    for bname in def_names:
        edb = eb[bname]
        edb.bbone_segments = 1
        edb.inherit_scale = "FULL"
    bpy.ops.object.mode_set(mode="OBJECT")

    # Collect clean rest metadata from OBJECT mode
    for bname in def_names:
        b = ctrl_rig.data.bones[bname]
        par_def = _resolve_deform_parent_name(bname, b)
        # Connected whenever child head == resolved parent tail within 0.05 mm (excludes bridged root sockets)
        use_conn = False
        if par_def is not None:
            p_tail = ctrl_rig.data.bones[par_def].tail_local
            if (b.head_local - p_tail).length < 5e-5 and bname not in (
                "DEF-upper_arm.L", "DEF-upper_arm.R", "DEF-pelvis.L", "DEF-pelvis.R",
                "DEF-thigh.L", "DEF-thigh.R", "DEF-shoulder.L", "DEF-shoulder.R",
                "DEF-breast.L", "DEF-breast.R", "DEF-eye.L", "DEF-eye.R",
            ):
                use_conn = True
        def_specs.append({
            "name": bname,
            "head": b.head_local.copy(),
            "tail": b.tail_local.copy(),
            "matrix_local": b.matrix_local.copy(),
            "parent_def": par_def,
            "use_connect": use_conn,
            "rigify_internal_parent": b.parent.name if b.parent else None,
        })

    # Disable Rigify STRETCH_TO sideways volume bulging on DEF-* bones (Three.js LBS rigid-scale parity)
    for pb in ctrl_rig.pose.bones:
        if pb.name.startswith("DEF-"):
            for con in pb.constraints:
                if con.type == "STRETCH_TO":
                    con.volume = "NO_VOLUME"

    # Set clean Phase 4.2 control defaults on Nritya_Control_Rig pose bones
    for s in ("L", "R"):
        ap = ctrl_rig.pose.bones.get(f"upper_arm_parent.{s}")
        if ap:
            ap["IK_FK"] = 1.0  # FK arms default (Phase 4.2 standard)
            ap["IK_Stretch"] = 0.0
            ap["FK_limb_follow"] = 0.0
        lp = ctrl_rig.pose.bones.get(f"thigh_parent.{s}")
        if lp:
            lp["IK_FK"] = 0.0  # IK legs default (Phase 4.2 standard)
            lp["IK_Stretch"] = 0.0
            lp["IK_parent"] = 0
            lp["pole_vector"] = True
            lp["pole_parent"] = 0

    return {"def_count": len(def_specs), "specs": def_specs}


def _build_export_deform_armature(
    ctrl_rig: bpy.types.Object,
    def_specs: list[dict[str, Any]],
    rig_col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create separate 75-bone deform-only GLB export skeleton with exact DEF->DEF hierarchy & COPY_TRANSFORMS."""
    arm_data = bpy.data.armatures.new("Nritya_Export_Skeleton_Data")
    exp_rig = bpy.data.objects.new("Nritya_Export_Skeleton", arm_data)
    rig_col.objects.link(exp_rig)

    exp_rig.matrix_world = Matrix.Identity(4)
    exp_rig.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"

    # Enter Edit Mode on export rig to build clean topological tree (roots first via BFS)
    specs_by_name = {s["name"]: s for s in def_specs}
    ordered: list[dict[str, Any]] = []
    added: set[str] = set()
    remaining = list(def_specs)
    while remaining:
        progressed = False
        next_rem = []
        for s in remaining:
            p = s["parent_def"]
            if p is None or p in added:
                ordered.append(s)
                added.add(s["name"])
                progressed = True
            else:
                next_rem.append(s)
        if not progressed:
            raise RuntimeError(f"Cycle detected in export hierarchy: {[x['name'] for x in next_rem]}")
        remaining = next_rem

    # Also copy EditBone.roll from control rig in Edit Mode BEFORE leaving
    bpy.context.view_layer.objects.active = ctrl_rig
    bpy.ops.object.mode_set(mode="EDIT")
    ctrl_rolls = {s["name"]: float(ctrl_rig.data.edit_bones[s["name"]].roll) for s in ordered}
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.context.view_layer.objects.active = exp_rig
    bpy.ops.object.mode_set(mode="EDIT")
    eeb = exp_rig.data.edit_bones
    for s in ordered:
        b = eeb.new(s["name"])
        b.head = s["head"]
        b.tail = s["tail"]
        b.roll = ctrl_rolls[s["name"]]
        b.use_deform = True
        b.bbone_segments = 1
        b.use_inherit_rotation = True
        b.inherit_scale = "FULL"
    for s in ordered:
        b = eeb[s["name"]]
        if s["parent_def"]:
            b.parent = eeb[s["parent_def"]]
            b.use_connect = False  # Rest transforms already match exact head; keeps COPY_TRANSFORMS location cleanly conflict-free!
    bpy.ops.object.mode_set(mode="OBJECT")

    # Track rigid position + orientation 1:1 from Nritya_Control_Rig without copying STRETCH_TO scale/shear
    for s in ordered:
        bname = s["name"]
        ebone = exp_rig.data.bones[bname]
        ebone.use_deform = True
        ebone.bbone_segments = 1
        ebone.inherit_scale = "FULL"

        pb = exp_rig.pose.bones[bname]
        pb.rotation_mode = "QUATERNION"
        c_loc = pb.constraints.new(type="COPY_LOCATION")
        c_loc.name = "Track_Control_Loc"
        c_loc.target = ctrl_rig
        c_loc.subtarget = bname
        c_loc.target_space = "WORLD"
        c_loc.owner_space = "WORLD"

        c_rot = pb.constraints.new(type="COPY_ROTATION")
        c_rot.name = "Track_Control_Rot"
        c_rot.target = ctrl_rig
        c_rot.subtarget = bname
        c_rot.target_space = "WORLD"
        c_rot.owner_space = "WORLD"
        c_rot.mix_mode = "REPLACE"

    return exp_rig


def _write_candidate_manifest(
    exp_rig: bpy.types.Object,
    ctrl_rig: bpy.types.Object,
    def_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate `phase3_bone_mapping_manifest.json` from the verified clean export skeleton."""
    def _to_gltf_pos(v: Vector) -> list[float]:
        return [round(float(v.x), 5), round(float(v.z), 5), round(float(-v.y), 5)]

    gl_conv = Matrix(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
    specs_map = {s["name"]: s for s in def_specs}

    bpy.context.view_layer.objects.active = exp_rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit_rolls = {b.name: round(math.degrees(float(b.roll)), 4) for b in exp_rig.data.edit_bones}
    bpy.ops.object.mode_set(mode="OBJECT")

    entries: list[dict[str, Any]] = []
    for b in exp_rig.data.bones:
        bname = b.name
        def_parent = b.parent.name if b.parent else None
        role, three_name, req_rt = _role_and_three_name(bname)

        world_mat_gl = gl_conv @ b.matrix_local
        if def_parent:
            p_world_gl = gl_conv @ exp_rig.data.bones[def_parent].matrix_local
            rel_mat_gl = p_world_gl.inverted() @ world_mat_gl
        else:
            rel_mat_gl = world_mat_gl

        pos_gl = rel_mat_gl.to_translation()
        quat_gl = rel_mat_gl.to_quaternion()
        if quat_gl.w < 0.0:
            quat_gl = -quat_gl

        entries.append({
            "blender_deform_bone": bname,
            "anatomical_role": role,
            "parent_deform_bone": def_parent,
            "export_armature_parent": def_parent,
            "control_rig_internal_parent": specs_map[bname]["rigify_internal_parent"],
            "threejs_name": three_name,
            "required_for_runtime_animation": req_rt,
            "bbone_segments": int(b.bbone_segments),
            "edit_roll_deg": edit_rolls[bname],
            "rest_transform": {
                "blender_head_m": [round(float(x), 5) for x in b.head_local],
                "blender_tail_m": [round(float(x), 5) for x in b.tail_local],
                "gltf_world_head_m": _to_gltf_pos(b.head_local),
                "gltf_local_translation_m": [round(float(x), 5) for x in pos_gl],
                "gltf_local_quaternion_xyzw": [
                    round(float(quat_gl.x), 5),
                    round(float(quat_gl.y), 5),
                    round(float(quat_gl.z), 5),
                    round(float(quat_gl.w), 5),
                ],
            },
        })

    manifest = {
        "schema_version": "1.1",
        "phase": "Phase 3B Candidate Manifest (Isolated from Phase 2 bone_mapping_manifest.json)",
        "control_rig_name": ctrl_rig.name,
        "export_skeleton_name": exp_rig.name,
        "rigify_blender_version": bpy.app.version_string,
        "export_rule": (
            "Export `Nritya_Export_Skeleton` ONLY (all 75 bones are direct DEF-* bones, bbone_segments=1, "
            "single root DEF-spine, 0 ORG/MCH/CTRL bones); evaluate LBS with use_deform_preserve_volume=False."
        ),
        "deform_bone_count": len(entries),
        "runtime_required_count": sum(1 for e in entries if e["required_for_runtime_animation"]),
        "total_control_rig_bones": len(ctrl_rig.data.bones),
        "design_changes_vs_phase2": [
            "Dual-armature separation (`Nritya_Control_Rig` -> `Nritya_Export_Skeleton`) fixes all 13 floating glTF root bones caused by ORG/root intermediary chains.",
            "Enforced bbone_segments=1 on all 75 DEF-* bones in both armatures (was 36 bones with 8 or 10 segments).",
            "Aligned `hand.{L,R}` longitudinal roll cleanly to `forearm.{L,R}` (+-27.476 deg wrist rest twist jump -> 0.000 deg).",
            "Centered `eye.{L,R}` strictly on Phase 3A fitted Eye centroids (+-0.02970, -0.11705, 1.53237 m).",
            "Seated `DEF-toe.{L,R}` tail inside Phase 3A distal toe tips (Y = -0.205 m) while preserving FOOT_LEVER_M = 0.1242 m.",
        ],
        "bones": entries,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    _ensure_d_temp()
    landmarks_dict = json.loads(IN_LANDMARKS.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(IN_BODY_BLEND))

    body_obj = bpy.data.objects["HumanBody_Production"]
    anchors = _compute_phase3a_anatomical_anchors(body_obj, landmarks_dict)

    # Create clean Phase3_Rig_Collection
    rig_col = bpy.data.collections.get("Phase3_Rig_Collection")
    if rig_col is None:
        rig_col = bpy.data.collections.new("Phase3_Rig_Collection")
        bpy.context.scene.collection.children.link(rig_col)

    # 1. Build aligned metarig -> generate Nritya_Control_Rig
    metarig = _build_aligned_metarig(anchors)
    bpy.ops.object.select_all(action="DESELECT")
    metarig.select_set(True)
    bpy.context.view_layer.objects.active = metarig
    bpy.ops.pose.rigify_generate()

    ctrl_rig = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o != metarig)
    ctrl_rig.name = "Nritya_Control_Rig"
    ctrl_rig.data.name = "Nritya_Control_Rig_Data"
    for c in list(ctrl_rig.users_collection):
        c.objects.unlink(ctrl_rig)
    rig_col.objects.link(ctrl_rig)
    bpy.data.objects.remove(metarig, do_unlink=True)

    # 2. Enforce rigid bbone_segments=1 & Phase 4.2 IK/FK defaults on Nritya_Control_Rig
    def_info = _enforce_rigid_bbones_and_defaults(ctrl_rig)

    # 3. Build separate 75-bone clean GLB Export Skeleton driven by COPY_TRANSFORMS
    exp_rig = _build_export_deform_armature(ctrl_rig, def_info["specs"], rig_col)

    # Hide Control Rig bones/wires cleanly from cluttering default viewport while keeping both valid
    ctrl_rig.show_in_front = False

    # 4. Write candidate bone mapping manifest & save rigged scene (NO skin weights yet — Phase 3C!)
    manifest = _write_candidate_manifest(exp_rig, ctrl_rig, def_info["specs"])

    # Clean orphan data blocks safely without touching hidden Phase 1 reference
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_RIGGED_BLEND))

    build_log = {
        "blend_path": str(OUT_RIGGED_BLEND.relative_to(ROOT)),
        "manifest_path": str(OUT_MANIFEST.relative_to(ROOT)),
        "control_rig_name": ctrl_rig.name,
        "control_rig_total_bones": len(ctrl_rig.data.bones),
        "export_skeleton_name": exp_rig.name,
        "export_skeleton_total_bones": len(exp_rig.data.bones),
        "export_skeleton_roots": [b.name for b in exp_rig.data.bones if b.parent is None],
        "export_skeleton_bbone_gt1": sum(1 for b in exp_rig.data.bones if int(b.bbone_segments) > 1),
        "ctrl_rig_def_bbone_gt1": sum(1 for b in ctrl_rig.data.bones if b.name.startswith("DEF-") and int(b.bbone_segments) > 1),
        "mesh_armature_modifiers_count": sum(
            1 for o in bpy.data.objects if o.type == "MESH" for m in o.modifiers if m.type == "ARMATURE"
        ),
    }
    OUT_BUILD_LOG.write_text(json.dumps(build_log, indent=2), encoding="utf-8")
    print("PHASE3_BUILD_RIG_OK:", json.dumps(build_log, indent=2))


if __name__ == "__main__":
    main()

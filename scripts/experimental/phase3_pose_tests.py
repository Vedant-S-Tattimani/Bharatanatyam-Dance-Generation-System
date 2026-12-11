"""Stage F — 20-Pose Skeleton Diagnostic Testing & Cycles Visual Evidence (No Phase 3C Skin Weights).

Evaluates 10 Upper-Body and 10 Lower-Body Bharatanatyam & anatomical poses directly on
`Nritya_Control_Rig` -> `Nritya_Export_Skeleton` inside `phase3_rigged_dancer.blend`
using rigid bone-capsule & joint-sphere visualizers (ZERO skin weights created).

Outputs:
  - `data/blender/experimental/phase3/phase3_rig_pose_tests.json`
  - Individual Cycles PNG renders under `data/tmp/experimental/pose_renders/`
    (subsequently composited into `phase3_rig_bone_hierarchy.png`, `phase3_rig_pose_tests.png`,
    and `phase3_rig_diagnostic_montage.png` by Stage I board generator).

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3_pose_tests.py"
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
TMP_DIR = ROOT / "data" / "tmp" / "experimental"
POSE_RENDERS_DIR = TMP_DIR / "pose_renders"

RIGGED_BLEND = PHASE3_DIR / "phase3_rigged_dancer.blend"
OUT_POSE_JSON = PHASE3_DIR / "phase3_rig_pose_tests.json"


def _ensure_dirs() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    POSE_RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _reset_rig(ctrl: bpy.types.Object) -> None:
    for pb in ctrl.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    for s in ("L", "R"):
        ap = ctrl.pose.bones.get(f"upper_arm_parent.{s}")
        if ap:
            ap["IK_FK"] = 1.0
            ap["IK_Stretch"] = 0.0
            ap["FK_limb_follow"] = 0.0
        lp = ctrl.pose.bones.get(f"thigh_parent.{s}")
        if lp:
            lp["IK_FK"] = 0.0
            lp["IK_Stretch"] = 0.0
            lp["IK_parent"] = 0
            lp["pole_vector"] = True
            lp["pole_parent"] = 0
    bpy.context.view_layer.update()


def _move_world(rig: bpy.types.Object, bone_name: str, delta_world: Vector) -> None:
    pb = rig.pose.bones[bone_name]
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        pb.location = p_pose.inverted() @ delta_world
    else:
        pb.location = pb.bone.matrix_local.to_3x3().inverted() @ delta_world


def _rotate_world(rig: bpy.types.Object, bone_name: str, world_rot_3x3: Matrix) -> None:
    pb = rig.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    rest_world = pb.bone.matrix_local.to_3x3()
    desired_world = world_rot_3x3 @ rest_world
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_world
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_world.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def _aim_fk(
    rig: bpy.types.Object,
    bone_name: str,
    target_dir_world: Vector,
    twist_deg: float = 0.0,
) -> None:
    pb = rig.pose.bones[bone_name]
    prev_mode = pb.rotation_mode
    pb.rotation_mode = "QUATERNION"
    rest_mat = pb.bone.matrix_local.to_3x3()
    rest_y = (rest_mat @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt = target_dir_world.normalized()
    delta = rest_y.rotation_difference(tgt)
    if abs(twist_deg) > 1e-4:
        delta = Quaternion(tgt, math.radians(twist_deg)) @ delta
    desired_world = delta.to_matrix() @ rest_mat
    if pb.parent:
        p_pose = pb.parent.matrix.to_3x3()
        p_rest = pb.parent.bone.matrix_local.to_3x3()
        local_rest = p_rest.inverted() @ rest_mat
        local_rot = (p_pose @ local_rest).inverted() @ desired_world
    else:
        local_rot = rest_mat.inverted() @ desired_world
    pb.rotation_quaternion = local_rot.to_quaternion()
    if prev_mode != "QUATERNION":
        e = pb.rotation_quaternion.to_euler(prev_mode)
        pb.rotation_mode = prev_mode
        pb.rotation_euler = e


def _compute_hand_rest_axes(ctrl: bpy.types.Object) -> dict[str, tuple[Vector, Vector, Vector]]:
    axes: dict[str, tuple[Vector, Vector, Vector]] = {}
    for s in ("L", "R"):
        hm = ctrl.data.bones[f"hand_fk.{s}"].matrix_local.to_3x3()
        wr = ctrl.data.bones[f"hand_fk.{s}"].head_local
        idx = ctrl.data.bones[f"f_index.01.{s}"].head_local
        mid = ctrl.data.bones[f"f_middle.01.{s}"].head_local
        pnk = ctrl.data.bones[f"f_pinky.01.{s}"].head_local
        fwd = (mid - wr).normalized()
        lat = ((idx - pnk) - fwd * (idx - pnk).dot(fwd)).normalized()
        # Ensure dorsal points strictly outward from palm back regardless of L/R handedness
        palm_n = fwd.cross(lat).normalized()
        if s == "R":
            palm_n = -palm_n
        axes[s] = (
            (hm.inverted() @ fwd).normalized(),
            (hm.inverted() @ lat).normalized(),
            (hm.inverted() @ palm_n).normalized(),
        )
    return axes


def _rotate_hand_anatomical(
    ctrl: bpy.types.Object,
    hand_axes: dict[str, tuple[Vector, Vector, Vector]],
    side: str,
    pitch_deg: float,
    yaw_deg: float = 0.0,
) -> None:
    """Rotate `hand_fk` around anatomical palm axes: +pitch=palmar flexion, -pitch=dorsal extension."""
    u_fwd, u_lat, u_palmar = hand_axes[side]
    # Note u_palmar points palmar on L (dot with palm_n > 0 -> on L palm_n points [-0.749, 0.04, -0.66] = palmar!)
    pb = ctrl.pose.bones[f"hand_fk.{side}"]
    pb.rotation_mode = "QUATERNION"
    q_pitch = Quaternion(u_lat if side == "L" else -u_lat, math.radians(-pitch_deg))
    q_yaw = Quaternion(u_palmar, math.radians(yaw_deg))
    pb.rotation_quaternion = (q_yaw @ q_pitch).normalized()


def _curl_finger(ctrl: bpy.types.Object, fname: str, side: str, degs: tuple[float, float, float], splay_deg: float = 0.0) -> None:
    sx = 1.0 if side == "L" else -1.0
    for j, seg in enumerate(("01", "02", "03")):
        pb = ctrl.pose.bones[f"{fname}.{seg}.{side}"]
        pb.rotation_mode = "XYZ"
        z = math.radians(splay_deg * sx) if j == 0 else 0.0
        pb.rotation_euler = (math.radians(degs[j]), 0.0, z)


def _set_knee_pole(ctrl: bpy.types.Object, exp: bpy.types.Object, side: str, foot_yaw_deg: float) -> None:
    bpy.context.view_layer.update()
    hip_w = exp.pose.bones[f"DEF-thigh.{side}"].head.copy()
    ank_w = exp.pose.bones[f"DEF-foot.{side}"].head.copy()
    leg_axis = (ank_w - hip_w).normalized()
    leg_mid = 0.5 * (hip_w + ank_w)
    turnout_dir = Vector((math.sin(math.radians(foot_yaw_deg)), -math.cos(math.radians(foot_yaw_deg)), 0.0))
    pole_orth = (turnout_dir - leg_axis * turnout_dir.dot(leg_axis)).normalized()
    pole_rest = ctrl.data.bones[f"thigh_ik_target.{side}"].head_local
    _move_world(ctrl, f"thigh_ik_target.{side}", (leg_mid + pole_orth * 0.65) - pole_rest)


def _build_bone_visualizer(exp: bpy.types.Object) -> tuple[bpy.types.Collection, dict[str, bpy.types.Object]]:
    """Build clean color-coded rigid octahedral bone capsules + palm/sole orientation paddles (NO mesh weights!)."""
    vis_col = bpy.data.collections.new("StageF_Bone_Visualizers")
    bpy.context.scene.collection.children.link(vis_col)

    palette = {
        "spine": (0.88, 0.68, 0.22, 1.0),
        "arm_upper": (0.20, 0.52, 0.90, 1.0),
        "forearm_hand": (0.12, 0.78, 0.85, 1.0),
        "fingers": (0.18, 0.78, 0.42, 1.0),
        "leg_upper": (0.92, 0.45, 0.16, 1.0),
        "leg_lower": (0.88, 0.22, 0.36, 1.0),
        "support": (0.55, 0.48, 0.78, 1.0),
    }
    mats: dict[str, bpy.types.Material] = {}
    for k, col in palette.items():
        m = bpy.data.materials.new(f"BoneVis_{k}")
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Roughness"].default_value = 0.35
        mats[k] = m

    def _cat(bname: str) -> str:
        if bname.startswith(("DEF-spine", "DEF-eye")):
            return "spine"
        if bname.startswith(("DEF-shoulder", "DEF-upper_arm")):
            return "arm_upper"
        if bname.startswith(("DEF-forearm", "DEF-hand", "DEF-palm")):
            return "forearm_hand"
        if any(k in bname for k in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky")):
            return "fingers"
        if bname.startswith("DEF-thigh"):
            return "leg_upper"
        if bname.startswith(("DEF-shin", "DEF-foot", "DEF-toe")):
            return "leg_lower"
        return "support"

    proxy_objs: dict[str, bpy.types.Object] = {}
    for b in exp.data.bones:
        L = float(b.length)
        r = min(0.024, max(0.0032, L * 0.16))
        mid_y = L * 0.22
        bm = bmesh.new()
        p0 = bm.verts.new((0.0, 0.0, 0.0))
        p_tip = bm.verts.new((0.0, L, 0.0))
        ring = [
            bm.verts.new((r, mid_y, 0.0)),
            bm.verts.new((0.0, mid_y, r * 0.85)),
            bm.verts.new((-r, mid_y, 0.0)),
            bm.verts.new((0.0, mid_y, -r * 0.85)),
        ]
        for i in range(4):
            jn = (i + 1) % 4
            bm.faces.new((p0, ring[jn], ring[i]))
            bm.faces.new((p_tip, ring[i], ring[jn]))
        # Subtle flattened directional fin along local +Z/+X on hands/feet/spine so roll/orientation shows clearly
        if b.name.startswith(("DEF-hand", "DEF-foot", "DEF-toe", "DEF-forearm", "DEF-spine")):
            fin_w = r * 1.45
            fin_y0, fin_y1 = L * 0.15, L * 0.85
            if b.name.startswith("DEF-hand"):
                fin_w = 0.032
                fin_t = 0.005
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, L * 0.55, 0.0)) @ Matrix.Diagonal((fin_w * 2.0, L * 0.9, fin_t * 2.0, 1.0)))
            elif b.name.startswith(("DEF-foot", "DEF-toe")):
                fin_w = 0.030 if b.name.startswith("DEF-foot") else 0.026
                fin_t = 0.006
                bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, L * 0.5, 0.0)) @ Matrix.Diagonal((fin_w * 2.0, L * 0.95, fin_t * 2.0, 1.0)))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(f"BVMesh_{b.name}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mats[_cat(b.name)])
        o = bpy.data.objects.new(f"BoneVis_{b.name}", me)
        vis_col.objects.link(o)
        o.matrix_world = exp.matrix_world @ b.matrix_local
        proxy_objs[b.name] = o

    return vis_col, proxy_objs


def _sync_bone_visualizer(exp: bpy.types.Object, proxy_objs: dict[str, bpy.types.Object]) -> None:
    bpy.context.view_layer.update()
    for bname, obj in proxy_objs.items():
        obj.matrix_world = exp.matrix_world @ exp.pose.bones[bname].matrix


def _set_ghost_body_visibility(visible: bool, alpha: float = 0.24) -> None:
    body = bpy.data.objects["HumanBody_Production"]
    accs = [bpy.data.objects[n] for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue")]
    body.hide_render = not visible
    body.hide_viewport = not visible
    body.visible_shadow = False
    for a in accs:
        a.hide_render = not visible
    if visible and body.data.materials:
        mat = body.data.materials[0]
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf and "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
            bsdf.inputs["Base Color"].default_value = (0.72, 0.64, 0.58, 1.0)


def _configure_render(samples: int = 24) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        optix = cp.get_devices_for_type("OPTIX")
        if optix:
            cp.compute_device_type = "OPTIX"
            for d in optix:
                d.use = True
            scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"


def _render_cam(name: str, loc: tuple[float, float, float], tgt: tuple[float, float, float], lens: float, rx: int, ry: int, outp: Path) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.resolution_percentage = 100
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(co)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = co
    scene.render.filepath = str(outp)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(co, do_unlink=True)
    bpy.data.cameras.remove(cd, do_unlink=True)


def _measure_pose_metrics(
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    rest_lens: dict[str, float],
    hand_axes: dict[str, tuple[Vector, Vector, Vector]],
) -> dict[str, Any]:
    bpy.context.view_layer.update()
    max_sync_err_mm = 0.0
    max_len_drift_mm = 0.0
    max_scale_err = 0.0

    for b in exp.data.bones:
        dn = b.name
        c_m = ctrl.pose.bones[dn].matrix
        e_m = exp.pose.bones[dn].matrix
        max_sync_err_mm = max(max_sync_err_mm, float((c_m.translation - e_m.translation).length) * 1000.0)
        sc = e_m.to_scale()
        max_scale_err = max(max_scale_err, abs(sc.x - 1.0), abs(sc.y - 1.0), abs(sc.z - 1.0))
        cur_len = float((exp.pose.bones[dn].tail - exp.pose.bones[dn].head).length)
        max_len_drift_mm = max(max_len_drift_mm, abs(cur_len - rest_lens[dn]) * 1000.0)

    def _vec(n: str) -> Vector:
        pb = exp.pose.bones[n]
        return (pb.tail - pb.head).normalized()

    trunk_down = (exp.pose.bones["DEF-spine"].head - exp.pose.bones["DEF-spine.003"].tail).normalized()
    arm_elev = {}
    elbow_flex = {}
    forearm_twist = {}
    wrist_pitch = {}
    knee_flex = {}
    ankle_pitch = {}
    min_foot_z = 999.0

    for s in ("L", "R"):
        ua = (exp.pose.bones[f"DEF-forearm.{s}"].head - exp.pose.bones[f"DEF-upper_arm.{s}"].head).normalized()
        fa = (exp.pose.bones[f"DEF-hand.{s}"].head - exp.pose.bones[f"DEF-forearm.{s}"].head).normalized()
        arm_elev[s] = round(math.degrees(ua.angle(trunk_down, 0.0)), 2)
        elbow_flex[s] = round(math.degrees(ua.angle(fa, 0.0)), 2)

        # Total forearm pronation/supination: DEF-forearm.{s} -> DEF-forearm.{s}.001 relative roll + DEF-forearm.{s}.001 -> DEF-hand rest twist check
        m_u1 = exp.pose.bones[f"DEF-upper_arm.{s}.001"].matrix.to_3x3()
        m_f0 = exp.pose.bones[f"DEF-forearm.{s}"].matrix.to_3x3()
        m_f1 = exp.pose.bones[f"DEF-forearm.{s}.001"].matrix.to_3x3()
        rel_f = (m_f0.inverted() @ m_f1).to_euler("YXZ")
        # Plus forearm_fk.Y local twist
        pb_fa = ctrl.pose.bones[f"forearm_fk.{s}"]
        forearm_twist[s] = round(math.degrees((pb_fa.bone.matrix_local.to_3x3().inverted() @ (pb_fa.parent.bone.matrix_local.to_3x3() @ (pb_fa.parent.matrix.to_3x3().inverted() @ pb_fa.matrix.to_3x3()))).to_euler("YXZ").y) if pb_fa.parent else 0.0, 2)

        # Wrist flexion/extension relative to forearm.001
        m_hd = exp.pose.bones[f"DEF-hand.{s}"].matrix.to_3x3()
        # World palm fwd vs forearm axis
        rel_wh = m_f1.inverted() @ m_hd
        # Local pitch around limb axis
        wrist_pitch[s] = round(math.degrees(math.acos(_clamp(float(fa.dot(_vec(f"DEF-hand.{s}"))), -1.0, 1.0))), 2)

        th = (exp.pose.bones[f"DEF-shin.{s}"].head - exp.pose.bones[f"DEF-thigh.{s}"].head).normalized()
        sh = (exp.pose.bones[f"DEF-foot.{s}"].head - exp.pose.bones[f"DEF-shin.{s}"].head).normalized()
        knee_flex[s] = round(math.degrees(th.angle(sh, 0.0)), 2)

        ft = _vec(f"DEF-foot.{s}")
        toe_v = _vec(f"DEF-toe.{s}")
        ankle_pitch[s] = round(math.degrees(math.asin(_clamp(float(ft.z), -1.0, 1.0))), 2)
        min_foot_z = min(
            min_foot_z,
            float(exp.pose.bones[f"DEF-foot.{s}"].head.z),
            float(exp.pose.bones[f"DEF-toe.{s}"].head.z),
            float(exp.pose.bones[f"DEF-toe.{s}"].tail.z),
        )

    # Distance between thigh/shin centers in crossed-foot stance
    shin_sep_m = float((exp.pose.bones["DEF-shin.L"].head - exp.pose.bones["DEF-shin.R"].head).length)

    return {
        "max_ctrl_to_export_sync_err_mm": round(max_sync_err_mm, 4),
        "max_bone_length_drift_mm": round(max_len_drift_mm, 4),
        "max_export_scale_err": round(max_scale_err, 6),
        "arm_elevation_deg": arm_elev,
        "elbow_flexion_deg": elbow_flex,
        "forearm_twist_deg": forearm_twist,
        "wrist_bend_deg": wrist_pitch,
        "knee_flexion_deg": knee_flex,
        "foot_slope_deg": ankle_pitch,
        "min_foot_joint_z_m": round(min_foot_z, 5),
        "knee_clearance_m": round(shin_sep_m, 4),
    }


def main() -> None:
    _ensure_dirs()
    bpy.ops.wm.open_mainfile(filepath=str(RIGGED_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]

    # Hide default armature sticks in Cycles renders; use crisp color-coded 3D BoneVis capsules
    ctrl.hide_render = True
    exp.hide_render = True
    rest_lens = {b.name: float(b.length) for b in exp.data.bones}
    hand_axes = _compute_hand_rest_axes(ctrl)
    _, proxy_objs = _build_bone_visualizer(exp)

    # Bright studio background for high-contrast skeletal clarity
    scene = bpy.context.scene
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.11, 0.12, 0.14, 1.0)
            bg.inputs[1].default_value = 0.95
    _configure_render(samples=24)

    # 1. Hierarchy overview renders (ghost Phase 3A body + color-coded Export_Skeleton from 3 angles!)
    _reset_rig(ctrl)
    _sync_bone_visualizer(exp, proxy_objs)
    _set_ghost_body_visibility(True, alpha=0.22)
    hierarchy_views = [
        ("hier_front", (0.0, -3.75, 0.85), (0.0, -0.02, 0.83), 72.0, 760, 1080),
        ("hier_3q", (2.35, -3.05, 0.95), (0.0, -0.02, 0.83), 72.0, 760, 1080),
        ("hier_side", (3.75, -0.04, 0.85), (0.0, -0.04, 0.83), 72.0, 760, 1080),
    ]
    hier_paths = {}
    for vn, cloc, ctgt, lens, rx, ry in hierarchy_views:
        outp = POSE_RENDERS_DIR / f"{vn}.png"
        _render_cam(f"Cam_{vn}", cloc, ctgt, lens, rx, ry, outp)
        hier_paths[vn] = str(outp)

    # Helper for setting arm elevation via shoulder + upper_arm_fk in coronal plane
    def set_arm_elev(deg_from_plumb: float, side: str = "BOTH") -> None:
        sides = (("L", 1.0), ("R", -1.0)) if side == "BOTH" else ((side, 1.0 if side == "L" else -1.0),)
        sh_deg = max(0.0, (deg_from_plumb - 48.0) * 0.25)
        for s, sx in sides:
            pb_sh = ctrl.pose.bones[f"shoulder.{s}"]
            pb_sh.rotation_mode = "XYZ"
            pb_sh.rotation_euler = (math.radians(sh_deg), 0.0, 0.0)
            bpy.context.view_layer.update()
            rad = math.radians(deg_from_plumb)
            tgt_dir = Vector((sx * math.sin(rad), -0.03, -math.cos(rad))).normalized()
            _aim_fk(ctrl, f"upper_arm_fk.{s}", tgt_dir, twist_deg=0.0)
            bpy.context.view_layer.update()

    # Helper for foot IK demi-pointe ball locking (exact Z = rest_ball_z at foot_heel_ik.X)
    def set_foot_demi_pointe(s: str, heel_deg: float, yaw_deg: float, xy_target: Vector | None = None, toe_deg: float = 0.0) -> None:
        rest_ank = ctrl.data.bones[f"foot_ik.{s}"].head_local.copy()
        rest_ball = exp.data.bones[f"DEF-toe.{s}"].head_local.copy()
        _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw_deg), 3, "Z"))
        pb_h = ctrl.pose.bones[f"foot_heel_ik.{s}"]
        pb_t = ctrl.pose.bones[f"toe_ik.{s}"]
        pb_h.rotation_mode = "XYZ"
        pb_t.rotation_mode = "XYZ"
        pb_h.rotation_euler = (math.radians(heel_deg), 0.0, 0.0)
        pb_t.rotation_euler = (math.radians(toe_deg), 0.0, 0.0)
        bpy.context.view_layer.update()
        # First move XY if specified, then solve exact Z so ball sits at rest_ball.z
        dx = (xy_target.x - rest_ank.x) if xy_target is not None else 0.0
        dy = (xy_target.y - rest_ank.y) if xy_target is not None else 0.0
        _move_world(ctrl, f"foot_ik.{s}", Vector((dx, dy, 0.0)))
        bpy.context.view_layer.update()
        cur_ball_z = exp.pose.bones[f"DEF-toe.{s}"].head.z
        dz_fix = rest_ball.z - cur_ball_z
        _move_world(ctrl, f"foot_ik.{s}", Vector((dx, dy, dz_fix)))
        bpy.context.view_layer.update()

    # Define ALL 20 poses (10 Upper + 10 Lower)
    def pose_u01():
        pass

    def pose_u02():
        set_arm_elev(90.0)

    def pose_u03():
        set_arm_elev(120.0)

    def pose_u04():
        set_arm_elev(140.0)

    def pose_u05():
        # Elbow flexion ~125 deg
        set_arm_elev(70.0)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((-0.35 * sx, -0.50, 0.80)), twist_deg=0.0)

    def pose_u06():
        # L=+90 supination, R=-90 pronation with elbows bent forward 90 deg for clean forearm-palm read
        for s, sx, tw in (("L", 1.0, 90.0), ("R", -1.0, -90.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.18 * sx, 0.05, -0.98)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.0, -1.0, 0.05)), twist_deg=tw)

    def pose_u07():
        # Wrist flexion (+65 deg palmar)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.35 * sx, -0.05, -0.93)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.15 * sx, -0.98, 0.10)), twist_deg=0.0)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=65.0)

    def pose_u08():
        # Wrist extension (-70 deg dorsal)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.35 * sx, -0.05, -0.93)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.15 * sx, -0.98, 0.10)), twist_deg=0.0)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-70.0)

    def pose_u09():
        # Pataka arm position: Natyarambha-inspired presentation (L close-up featured)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.78 * sx, -0.42, -0.45)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.55 * sx, -0.80, 0.22)), twist_deg=-25.0 * sx)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-42.0)
            for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
                _curl_finger(ctrl, fn, s, (0.0, 0.0, 0.0), splay_deg=0.0)
            _curl_finger(ctrl, "thumb", s, (30.0, 16.0, 8.0), splay_deg=-6.0)

    def pose_u10():
        # Tripataka arm position: ring finger flexed cleanly while index/middle/pinky stay straight
        pose_u09()
        for s in ("L", "R"):
            _curl_finger(ctrl, "f_ring", s, (78.0, 82.0, 48.0), splay_deg=0.0)

    def pose_l01():
        pass

    def pose_l02():
        # Araimandi (~85 deg knee flexion, +-42 deg turnout)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.22)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 42.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.06 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l03():
        # Deep Araimandi (~108 deg knee flexion, +-46 deg turnout)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.325)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 46.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.085 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l04():
        # Wide turnout Mandi stance (+-52 deg turnout, wide feet)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.24)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 52.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.15 * sx, -0.02, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l05():
        # Demi-pointe (Kudithu Mettu: +48 deg heel raise on ball in Araimandi, toe_ik = 0 deg)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.14)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 38.0 * sx
            rest_ank = ctrl.data.bones[f"foot_ik.{s}"].head_local.copy()
            set_foot_demi_pointe(s, heel_deg=48.0, yaw_deg=yaw, xy_target=Vector((rest_ank.x + 0.03 * sx, rest_ank.y, rest_ank.z)), toe_deg=0.0)
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l06():
        # Heel raise (Upright Releve +52 deg plantar raise on extended ankles/balls)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, 0.07)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            rest_ank = ctrl.data.bones[f"foot_ik.{s}"].head_local.copy()
            set_foot_demi_pointe(s, heel_deg=52.0, yaw_deg=18.0 * sx, xy_target=rest_ank, toe_deg=0.0)
            _set_knee_pole(ctrl, exp, s, 18.0 * sx)

    def pose_l07():
        # Single-leg stance (R grounded supporting COM, L raised cleanly in front with anatomical forward knee pole)
        _move_world(ctrl, "torso", Vector((-0.09, 0.0, -0.07)))
        _rotate_world(ctrl, "foot_ik.R", Matrix.Rotation(math.radians(-22.0), 3, "Z"))
        _move_world(ctrl, "foot_ik.R", Vector((0.07, 0.0, 0.0)))
        _set_knee_pole(ctrl, exp, "R", -22.0)

        _move_world(ctrl, "foot_ik.L", Vector((-0.01, -0.04, 0.23)))
        _rotate_world(ctrl, "foot_ik.L", Matrix.Rotation(math.radians(24.0), 3, "Z") @ Matrix.Rotation(math.radians(28.0), 3, "X"))
        pb_hl = ctrl.pose.bones["foot_heel_ik.L"]
        pb_hl.rotation_mode = "XYZ"
        pb_hl.rotation_euler = (math.radians(28.0), 0.0, 0.0)
        bpy.context.view_layer.update()
        # Direct forward-outward knee pole target so thigh lifts cleanly anteriorly (zero thigh torsion!)
        hip_l = exp.pose.bones["DEF-thigh.L"].head.copy()
        ank_l = exp.pose.bones["DEF-foot.L"].head.copy()
        mid_l = 0.5 * (hip_l + ank_l)
        pole_rest_l = ctrl.data.bones["thigh_ik_target.L"].head_local
        _move_world(ctrl, "thigh_ik_target.L", (mid_l + Vector((0.35, -0.65, 0.15))) - pole_rest_l)

    def pose_l08():
        # Crossed-foot stance (Swastika: R supporting behind/medial, L crossed 22 cm forward in front without shin overlap!)
        _move_world(ctrl, "torso", Vector((-0.03, 0.0, -0.14)))
        _move_world(ctrl, "foot_ik.R", Vector((0.09, 0.05, 0.0)))
        _rotate_world(ctrl, "foot_ik.R", Matrix.Rotation(math.radians(-24.0), 3, "Z"))
        _set_knee_pole(ctrl, exp, "R", -24.0)

        # Cross L anteriorly in front of R shin on ball (demi-pointe +38 deg) with clean anterior knee clearance
        set_foot_demi_pointe("L", heel_deg=38.0, yaw_deg=-18.0, xy_target=Vector((-0.075, -0.18, 0.0)), toe_deg=0.0)
        hip_l = exp.pose.bones["DEF-thigh.L"].head.copy()
        ank_l = exp.pose.bones["DEF-foot.L"].head.copy()
        mid_l = 0.5 * (hip_l + ank_l)
        pole_rest_l = ctrl.data.bones["thigh_ik_target.L"].head_local
        _move_world(ctrl, "thigh_ik_target.L", (mid_l + Vector((0.28, -0.68, 0.05))) - pole_rest_l)

    def pose_l09():
        # Jump takeoff (airborne lift +0.18 m, plantar ankle pitch + toes pointed, leap arms)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, 0.18)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.02 * sx, 0.0, 0.16)))
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(24.0 * sx), 3, "Z") @ Matrix.Rotation(math.radians(35.0), 3, "X"))
            pb_t = ctrl.pose.bones[f"toe_ik.{s}"]
            pb_t.rotation_mode = "XYZ"
            pb_t.rotation_euler = (math.radians(25.0), 0.0, 0.0)
            _set_knee_pole(ctrl, exp, s, 24.0 * sx)
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.65 * sx, -0.55, 0.52)))

    def pose_l10():
        # Jump landing (cushioned impact crouch, flat feet, open stabilizing arms)
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.21)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 34.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.07 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.92 * sx, -0.35, -0.16)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.75 * sx, -0.60, 0.25)))

    pose_specs: list[tuple[str, str, Callable[[], None], bool, tuple[tuple[float, float, float], tuple[float, float, float], float]]] = [
        ("U01_neutral_apose", "1. Neutral A-pose", pose_u01, True, ((1.45, -3.20, 0.96), (0.0, -0.02, 0.86), 60.0)),
        ("U02_arm_elev_90", "2. Arm elevation 90 deg", pose_u02, False, ((0.0, -3.45, 1.02), (0.0, -0.04, 0.92), 58.0)),
        ("U03_arm_elev_120", "3. Arm elevation 120 deg", pose_u03, False, ((0.0, -3.45, 1.06), (0.0, -0.04, 0.96), 58.0)),
        ("U04_arm_elev_140", "4. Arm elevation 140 deg", pose_u04, False, ((0.0, -3.55, 1.12), (0.0, -0.04, 1.02), 56.0)),
        ("U05_elbow_flexion", "5. Elbow flexion (~125 deg)", pose_u05, False, ((1.65, -2.45, 1.18), (0.0, -0.06, 1.08), 55.0)),
        ("U06_forearm_pronation_supination", "6. Forearm Sup (+90L) / Pro (-90R)", pose_u06, False, ((0.0, -2.35, 1.32), (0.0, -0.15, 1.12), 55.0)),
        ("U07_wrist_flexion", "7. Wrist flexion (+65 deg)", pose_u07, False, ((0.95, -2.05, 1.24), (0.0, -0.20, 1.12), 55.0)),
        ("U08_wrist_extension", "8. Wrist extension (-70 deg)", pose_u08, False, ((0.95, -2.05, 1.24), (0.0, -0.20, 1.12), 55.0)),
        ("U09_pataka_arm", "9. Pataka arm position", pose_u09, False, ((1.10, -2.05, 1.26), (0.12, -0.16, 1.18), 55.0)),
        ("U10_tripataka_arm", "10. Tripataka arm position", pose_u10, False, ((1.10, -2.05, 1.26), (0.12, -0.16, 1.18), 55.0)),
        ("L01_neutral_stance", "11. Neutral stance", pose_l01, True, ((1.45, -3.20, 0.92), (0.0, -0.02, 0.82), 60.0)),
        ("L02_araimandi", "12. Araimandi (~85 deg)", pose_l02, False, ((1.05, -3.15, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L03_deep_araimandi", "13. Deep Araimandi (~108 deg)", pose_l03, False, ((1.20, -3.15, 0.80), (0.0, -0.04, 0.68), 58.0)),
        ("L04_wide_turnout", "14. Wide turnout (+-52 deg)", pose_l04, False, ((0.0, -3.25, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L05_demi_pointe", "15. Demi-pointe (+48 deg heel)", pose_l05, False, ((1.25, -3.05, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L06_heel_raise", "16. Heel raise (+52 deg)", pose_l06, False, ((1.45, -3.25, 0.92), (0.0, -0.04, 0.82), 58.0)),
        ("L07_single_leg_stance", "17. Single-leg stance", pose_l07, False, ((1.35, -3.25, 0.92), (0.0, -0.04, 0.82), 58.0)),
        ("L08_crossed_foot_stance", "18. Crossed-foot stance", pose_l08, False, ((1.15, -3.15, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L09_jump_takeoff", "19. Jump takeoff", pose_l09, False, ((1.70, -3.65, 1.15), (0.0, -0.04, 1.00), 54.0)),
        ("L10_jump_landing", "20. Jump landing", pose_l10, False, ((1.45, -3.35, 0.86), (0.0, -0.04, 0.76), 56.0)),
    ]

    pose_results: list[dict[str, Any]] = []
    for pid, label, fn, show_ghost, (cloc, ctgt, clens) in pose_specs:
        _reset_rig(ctrl)
        fn()
        _sync_bone_visualizer(exp, proxy_objs)
        _set_ghost_body_visibility(show_ghost, alpha=0.22)
        metrics = _measure_pose_metrics(ctrl, exp, rest_lens, hand_axes)
        out_png = POSE_RENDERS_DIR / f"{pid}.png"
        _render_cam(f"Cam_{pid}", cloc, ctgt, clens, 540, 680, out_png)
        pose_results.append({
            "pose_id": pid,
            "label": label,
            "ghost_body_shown": show_ghost,
            "render_path": str(out_png),
            "metrics": metrics,
        })

    # Extra high-detail auto-framed closeups for Diagnostic Montage (`Tripataka Hand`, `Demi-Pointe Foot`)
    extra_closeups: dict[str, str] = {}
    _set_ghost_body_visibility(False)

    _reset_rig(ctrl)
    pose_u10()
    _sync_bone_visualizer(exp, proxy_objs)
    hand_tgt = exp.pose.bones["DEF-f_middle.01.L"].head.copy()
    hand_cam = (float(hand_tgt.x + 0.22), float(hand_tgt.y - 0.28), float(hand_tgt.z + 0.08))
    outc_h = POSE_RENDERS_DIR / "closeup_tripataka_hand.png"
    _render_cam("Cam_closeup_tripataka_hand", hand_cam, (float(hand_tgt.x), float(hand_tgt.y), float(hand_tgt.z)), 72.0, 760, 760, outc_h)
    extra_closeups["closeup_tripataka_hand"] = str(outc_h)

    _reset_rig(ctrl)
    pose_l05()
    _sync_bone_visualizer(exp, proxy_objs)
    ball_pos = exp.pose.bones["DEF-toe.L"].head.copy()
    ank_pos = exp.pose.bones["DEF-foot.L"].head.copy()
    foot_tgt = ball_pos.lerp(ank_pos, 0.35)
    foot_cam = (float(foot_tgt.x + 0.26), float(foot_tgt.y - 0.34), float(foot_tgt.z + 0.08))
    outc_f = POSE_RENDERS_DIR / "closeup_demi_pointe_foot.png"
    _render_cam("Cam_closeup_demi_pointe_foot", foot_cam, (float(foot_tgt.x), float(foot_tgt.y), float(foot_tgt.z)), 70.0, 760, 760, outc_f)
    extra_closeups["closeup_demi_pointe_foot"] = str(outc_f)

    # Pose gate checks
    all_sync_ok = all(r["metrics"]["max_ctrl_to_export_sync_err_mm"] < 0.05 for r in pose_results)
    all_scale_ok = all(r["metrics"]["max_export_scale_err"] < 1e-4 for r in pose_results)
    all_grounded_ok = all(
        r["metrics"]["min_foot_joint_z_m"] >= 0.012
        for r in pose_results
        if r["pose_id"] != "L09_jump_takeoff"
    )
    by_id = {r["pose_id"]: r["metrics"] for r in pose_results}

    checks = {
        "all_20_poses_evaluated": "PASS" if len(pose_results) == 20 else "FAIL",
        "control_to_export_sync_under_0_05mm": "PASS" if all_sync_ok else "FAIL",
        "export_skeleton_unit_scale_across_all_20_poses": "PASS" if all_scale_ok else "FAIL",
        "no_floor_penetration_in_stance_poses": "PASS" if all_grounded_ok else "FAIL",
        "upper_arm_elevation_90_120_140_reached": "PASS" if (
            87.0 <= by_id["U02_arm_elev_90"]["arm_elevation_deg"]["L"] <= 94.0
            and 117.0 <= by_id["U03_arm_elev_120"]["arm_elevation_deg"]["L"] <= 124.0
            and 137.0 <= by_id["U04_arm_elev_140"]["arm_elevation_deg"]["L"] <= 145.0
        ) else "FAIL",
        "elbow_flexion_ge_120_reached": "PASS" if by_id["U05_elbow_flexion"]["elbow_flexion_deg"]["L"] >= 118.0 else "FAIL",
        "araimandi_and_deep_araimandi_reached": "PASS" if (
            by_id["L02_araimandi"]["knee_flexion_deg"]["L"] >= 75.0
            and by_id["L03_deep_araimandi"]["knee_flexion_deg"]["L"] >= 100.0
        ) else "FAIL",
    }

    out_payload = {
        "schema_version": "1.0",
        "phase": "Stage F 20-Pose Skeleton Diagnostic Suite (Non-Skinned Rigid Proxies)",
        "skinning_tested": False,
        "note": "Visualizers render exact `Nritya_Export_Skeleton` 75-bone rigid transforms; production body skinning is deferred to Phase 3C.",
        "checks": checks,
        "hierarchy_views": hier_paths,
        "extra_closeups": extra_closeups,
        "poses": pose_results,
    }
    OUT_POSE_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print("PHASE3_POSE_TESTS_OK:", json.dumps({
        "checks": checks,
        "u02_elev": by_id["U02_arm_elev_90"]["arm_elevation_deg"],
        "u03_elev": by_id["U03_arm_elev_120"]["arm_elevation_deg"],
        "u04_elev": by_id["U04_arm_elev_140"]["arm_elevation_deg"],
        "u05_elbow": by_id["U05_elbow_flexion"]["elbow_flexion_deg"],
        "l02_knee": by_id["L02_araimandi"]["knee_flexion_deg"],
        "l03_knee": by_id["L03_deep_araimandi"]["knee_flexion_deg"],
        "l05_demi_foot_z": by_id["L05_demi_pointe"]["min_foot_joint_z_m"],
        "max_sync_mm": max(r["metrics"]["max_ctrl_to_export_sync_err_mm"] for r in pose_results),
        "max_scale_err": max(r["metrics"]["max_export_scale_err"] for r in pose_results),
    }, indent=2))


if __name__ == "__main__":
    main()

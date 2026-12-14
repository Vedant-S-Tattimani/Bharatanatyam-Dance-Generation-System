"""Shared 20-Pose Bharatanatyam & Anatomical Test Library for Phase 3B/3C & Part C Runtime Lab.

Reuses low-level IK/FK rig helpers cleanly from `phase3_pose_tests.py` so Phase 3B skeleton
checks, Phase 3C skinning deformation checks, and Part C Three.js parity checks evaluate
the exact same deterministic 20 poses without duplicated pose code.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import bpy
from mathutils import Matrix, Vector

from phase3_pose_tests import (
    _aim_fk,
    _compute_hand_rest_axes,
    _curl_finger,
    _move_world,
    _reset_rig,
    _rotate_hand_anatomical,
    _rotate_world,
    _set_knee_pole,
)

# Canonical 9-pose subset required for Part C Three.js Runtime Parity (plus Neutral)
PART_C_PARITY_POSE_IDS = (
    "U01_neutral_apose",
    "L02_araimandi",
    "L03_deep_araimandi",
    "U04_arm_elev_140",
    "U05_elbow_flexion",
    "U07_wrist_flexion",
    "L05_demi_pointe",
    "L06_heel_raise",
    "L10_jump_landing",
)


def build_pose_specs(
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    hand_axes: dict[str, tuple[Vector, Vector, Vector]],
) -> list[tuple[str, str, Callable[[], None], bool, tuple[tuple[float, float, float], tuple[float, float, float], float]]]:
    """Return ordered list of (pose_id, label, apply_fn, is_symmetric, camera_spec)."""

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
        dx = (xy_target.x - rest_ank.x) if xy_target is not None else 0.0
        dy = (xy_target.y - rest_ank.y) if xy_target is not None else 0.0
        _move_world(ctrl, f"foot_ik.{s}", Vector((dx, dy, 0.0)))
        bpy.context.view_layer.update()
        cur_ball_z = exp.pose.bones[f"DEF-toe.{s}"].head.z
        _move_world(ctrl, f"foot_ik.{s}", Vector((dx, dy, rest_ball.z - cur_ball_z)))
        bpy.context.view_layer.update()

    def pose_u01() -> None:
        pass

    def pose_u02() -> None:
        set_arm_elev(90.0)

    def pose_u03() -> None:
        set_arm_elev(120.0)

    def pose_u04() -> None:
        set_arm_elev(140.0)

    def pose_u05() -> None:
        set_arm_elev(70.0)
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((-0.35 * sx, -0.50, 0.80)), twist_deg=0.0)

    def pose_u06() -> None:
        for s, sx, tw in (("L", 1.0, 90.0), ("R", -1.0, -90.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.18 * sx, 0.05, -0.98)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.0, -1.0, 0.05)), twist_deg=tw)

    def pose_u07() -> None:
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.35 * sx, -0.05, -0.93)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.15 * sx, -0.98, 0.10)), twist_deg=0.0)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=65.0)

    def pose_u08() -> None:
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.35 * sx, -0.05, -0.93)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.15 * sx, -0.98, 0.10)), twist_deg=0.0)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-70.0)

    def pose_u09() -> None:
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.78 * sx, -0.42, -0.45)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.55 * sx, -0.80, 0.22)), twist_deg=-25.0 * sx)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-42.0)
            for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
                _curl_finger(ctrl, fn, s, (0.0, 0.0, 0.0), splay_deg=0.0)
            _curl_finger(ctrl, "thumb", s, (30.0, 16.0, 8.0), splay_deg=-6.0)

    def pose_u10() -> None:
        pose_u09()
        for s in ("L", "R"):
            _curl_finger(ctrl, "f_ring", s, (78.0, 82.0, 48.0), splay_deg=0.0)

    def pose_l01() -> None:
        pass

    def pose_l02() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.22)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 42.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.06 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l03() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.325)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 46.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.085 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l04() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.24)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 52.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.15 * sx, -0.02, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l05() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.14)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 38.0 * sx
            rest_ank = ctrl.data.bones[f"foot_ik.{s}"].head_local.copy()
            set_foot_demi_pointe(s, heel_deg=48.0, yaw_deg=yaw, xy_target=Vector((rest_ank.x + 0.03 * sx, rest_ank.y, rest_ank.z)), toe_deg=0.0)
            _set_knee_pole(ctrl, exp, s, yaw)

    def pose_l06() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, 0.07)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            rest_ank = ctrl.data.bones[f"foot_ik.{s}"].head_local.copy()
            set_foot_demi_pointe(s, heel_deg=52.0, yaw_deg=18.0 * sx, xy_target=rest_ank, toe_deg=0.0)
            _set_knee_pole(ctrl, exp, s, 18.0 * sx)

    def pose_l07() -> None:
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
        hip_l = exp.pose.bones["DEF-thigh.L"].head.copy()
        ank_l = exp.pose.bones["DEF-foot.L"].head.copy()
        mid_l = 0.5 * (hip_l + ank_l)
        pole_rest_l = ctrl.data.bones["thigh_ik_target.L"].head_local
        _move_world(ctrl, "thigh_ik_target.L", (mid_l + Vector((0.35, -0.65, 0.15))) - pole_rest_l)

    def pose_l08() -> None:
        _move_world(ctrl, "torso", Vector((-0.03, 0.0, -0.14)))
        _move_world(ctrl, "foot_ik.R", Vector((0.09, 0.05, 0.0)))
        _rotate_world(ctrl, "foot_ik.R", Matrix.Rotation(math.radians(-24.0), 3, "Z"))
        _set_knee_pole(ctrl, exp, "R", -24.0)

        set_foot_demi_pointe("L", heel_deg=38.0, yaw_deg=-18.0, xy_target=Vector((-0.075, -0.18, 0.0)), toe_deg=0.0)
        hip_l = exp.pose.bones["DEF-thigh.L"].head.copy()
        ank_l = exp.pose.bones["DEF-foot.L"].head.copy()
        mid_l = 0.5 * (hip_l + ank_l)
        pole_rest_l = ctrl.data.bones["thigh_ik_target.L"].head_local
        _move_world(ctrl, "thigh_ik_target.L", (mid_l + Vector((0.28, -0.68, 0.05))) - pole_rest_l)

    def pose_l09() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, 0.18)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.02 * sx, 0.0, 0.16)))
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(24.0 * sx), 3, "Z") @ Matrix.Rotation(math.radians(35.0), 3, "X"))
            pb_t = ctrl.pose.bones[f"toe_ik.{s}"]
            pb_t.rotation_mode = "XYZ"
            pb_t.rotation_euler = (math.radians(25.0), 0.0, 0.0)
            _set_knee_pole(ctrl, exp, s, 24.0 * sx)
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.65 * sx, -0.55, 0.52)))

    def pose_l10() -> None:
        _move_world(ctrl, "torso", Vector((0.0, 0.0, -0.21)))
        for s, sx in (("L", 1.0), ("R", -1.0)):
            yaw = 34.0 * sx
            _rotate_world(ctrl, f"foot_ik.{s}", Matrix.Rotation(math.radians(yaw), 3, "Z"))
            _move_world(ctrl, f"foot_ik.{s}", Vector((0.07 * sx, 0.0, 0.0)))
            _set_knee_pole(ctrl, exp, s, yaw)
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.92 * sx, -0.35, -0.16)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.75 * sx, -0.60, 0.25)))

    return [
        ("U01_neutral_apose", "1. Neutral A-pose", pose_u01, True, ((1.45, -3.20, 0.96), (0.0, -0.02, 0.86), 60.0)),
        ("U02_arm_elev_90", "2. Arm elevation 90 deg", pose_u02, True, ((0.0, -3.45, 1.02), (0.0, -0.04, 0.92), 58.0)),
        ("U03_arm_elev_120", "3. Arm elevation 120 deg", pose_u03, True, ((0.0, -3.45, 1.06), (0.0, -0.04, 0.96), 58.0)),
        ("U04_arm_elev_140", "4. Arm elevation 140 deg", pose_u04, True, ((0.0, -3.55, 1.12), (0.0, -0.04, 1.02), 56.0)),
        ("U05_elbow_flexion", "5. Elbow flexion (~125 deg)", pose_u05, True, ((1.65, -2.45, 1.18), (0.0, -0.06, 1.08), 55.0)),
        ("U06_forearm_pronation_supination", "6. Forearm Sup (+90L) / Pro (-90R)", pose_u06, False, ((0.0, -2.35, 1.32), (0.0, -0.15, 1.12), 55.0)),
        ("U07_wrist_flexion", "7. Wrist flexion (+65 deg)", pose_u07, True, ((0.95, -2.05, 1.24), (0.0, -0.20, 1.12), 55.0)),
        ("U08_wrist_extension", "8. Wrist extension (-70 deg)", pose_u08, True, ((0.95, -2.05, 1.24), (0.0, -0.20, 1.12), 55.0)),
        ("U09_pataka_arm", "9. Pataka arm position", pose_u09, True, ((1.10, -2.05, 1.26), (0.12, -0.16, 1.18), 55.0)),
        ("U10_tripataka_arm", "10. Tripataka arm position", pose_u10, True, ((1.10, -2.05, 1.26), (0.12, -0.16, 1.18), 55.0)),
        ("L01_neutral_stance", "11. Neutral stance", pose_l01, True, ((1.45, -3.20, 0.92), (0.0, -0.02, 0.82), 60.0)),
        ("L02_araimandi", "12. Araimandi", pose_l02, True, ((1.05, -3.15, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L03_deep_araimandi", "13. Deep Araimandi", pose_l03, True, ((1.20, -3.15, 0.80), (0.0, -0.04, 0.68), 58.0)),
        ("L04_wide_turnout", "14. Wide turnout (+-52 deg)", pose_l04, True, ((0.0, -3.25, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L05_demi_pointe", "15. Demi-pointe (+48 deg heel)", pose_l05, True, ((1.25, -3.05, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L06_heel_raise", "16. Heel raise (+52 deg)", pose_l06, True, ((1.45, -3.25, 0.92), (0.0, -0.04, 0.82), 58.0)),
        ("L07_single_leg_stance", "17. Single-leg stance", pose_l07, False, ((1.35, -3.25, 0.92), (0.0, -0.04, 0.82), 58.0)),
        ("L08_crossed_foot_stance", "18. Crossed-foot stance", pose_l08, False, ((1.15, -3.15, 0.84), (0.0, -0.04, 0.72), 58.0)),
        ("L09_jump_takeoff", "19. Jump takeoff", pose_l09, True, ((1.70, -3.65, 1.15), (0.0, -0.04, 1.00), 54.0)),
        ("L10_jump_landing", "20. Jump landing", pose_l10, True, ((1.45, -3.35, 0.86), (0.0, -0.04, 0.76), 56.0)),
    ]


def apply_named_pose(
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    pose_id: str,
    hand_axes: dict[str, tuple[Vector, Vector, Vector]] | None = None,
) -> None:
    if hand_axes is None:
        hand_axes = _compute_hand_rest_axes(ctrl)
    specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hand_axes)}
    _reset_rig(ctrl)
    specs[pose_id]()
    bpy.context.view_layer.update()


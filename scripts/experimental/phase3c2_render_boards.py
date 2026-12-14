"""Phase 3C.2 Part F — Consistent 11-View Before/After Visual Evidence Renderer.

Compares `BEFORE = Phase 3C.1` (`phase3c1_dancer.blend`, `phase3c1_retarget_01..04.blend`)
against `AFTER = Phase 3C.2` (`phase3c2_dancer.blend`, `phase3c2_retarget_01..04.blend`) under
identical EEVEE lighting, cameras, and timestamps covering ALL 11 mandated Part F views:
  1. Full-body front (`04_srija f086`)
  2. Full-body side (`01_nattadavu f074`)
  3. Three-quarter (`L03_deep_araimandi`)
  4. Shoulder & axilla (`U04_arm_elev_140`, `U04b_arm_elev_160`, `04_srija f086`)
  5. Elbow & forearm (`U05_elbow_flexion`)
  6. Pataka (`U09_pataka_arm` unrelaxed canonical)
  7. Tripataka (`U10_tripataka_arm` unrelaxed canonical)
  8. Anjali (`02_kudithu f148` crossed + `U11_anjali_clasp` symmetric)
  9. Araimandi (`L03_deep_araimandi` hip/knee front)
 10. Knee & popliteal (`L03_deep_araimandi` posterior/oblique fold close-up)
 11. Feet & toes (`02_kudithu f022` phantom skate event + `L05_demi_pointe`)

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_render_boards.py"
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys as apply_p3c1_psd  # noqa: E402
from phase3c2_psd_math import apply_axilla_psd_keys as apply_p3c2_psd  # noqa: E402
from phase3c2_validate_all import _pose_anjali_clasp, _pose_elev_160  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
BOARDS_TMP = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "boards"


def _prep_scene(rx: int, ry: int) -> bpy.types.Object:
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    body = bpy.data.objects["HumanBody_Production"]
    for o in bpy.data.objects:
        if o.type == "ARMATURE" or o.name.startswith("HumanBody_Phase1"):
            o.hide_render = True
    body.hide_render = False
    body.hide_viewport = False
    for m in bpy.data.materials:
        if m.name == "Phase3A_Anatomy_Neutral" and m.use_nodes:
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.72, 0.54, 0.45, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.42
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

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.image_settings.file_format = "PNG"

    cam_obj = bpy.data.objects.get("Board_Cam")
    if cam_obj is None:
        cd = bpy.data.cameras.new("Board_Cam")
        cam_obj = bpy.data.objects.new("Board_Cam", cd)
        scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _shoot(cam: bpy.types.Object, loc: tuple[float, float, float], tgt: tuple[float, float, float], lens: float, rx: int, ry: int, path: Path) -> None:
    bpy.context.scene.render.resolution_x = rx
    bpy.context.scene.render.resolution_y = ry
    cam.data.lens = lens
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    BOARDS_TMP.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(BOARDS_TMP.parent)
    os.environ["TMP"] = str(BOARDS_TMP.parent)

    cam_specs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, int, int]] = {}
    saved_paths: dict[str, dict[str, str]] = {}

    sides_cfg = [
        (
            "before",
            P3C1_DIR / "phase3c1_dancer.blend",
            apply_p3c1_psd,
            {
                "01_natt": P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend",
                "02_kud": P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend",
                "04_srija": P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend",
            },
        ),
        (
            "after",
            P3C2_DIR / "phase3c2_dancer.blend",
            apply_p3c2_psd,
            {
                "01_natt": P3C2_DIR / "phase3c2_retarget_01_nattadavu_araimandi.blend",
                "02_kud": P3C2_DIR / "phase3c2_retarget_02_kudithu_mettu.blend",
                "04_srija": P3C2_DIR / "phase3c2_retarget_04_srija_jathi_sequence.blend",
            },
        ),
    ]

    for tag, dancer_blend, psd_fn, clip_map in sides_cfg:
        bpy.ops.wm.open_mainfile(filepath=str(dancer_blend))
        cam = _prep_scene(720, 720)
        ctrl = bpy.data.objects["Nritya_Control_Rig"]
        exp = bpy.data.objects["Nritya_Export_Skeleton"]
        body = bpy.data.objects["HumanBody_Production"]
        hax = _compute_hand_rest_axes(ctrl)
        specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hax)}
        specs["U04b_arm_elev_160"] = lambda: _pose_elev_160(ctrl)
        specs["U11_anjali_clasp"] = lambda: _pose_anjali_clasp(ctrl, exp, body, hax)

        static_jobs = [
            ("neutral_apose", "U01_neutral_apose", ((1.10, -2.55, 1.05), (0.0, 0.0, 0.85), 54.0, 620, 780)),
            ("threeq_araimandi", "L03_deep_araimandi", ((1.20, -2.50, 1.05), (0.0, 0.0, 0.72), 54.0, 620, 780)),
            ("shoulder_140", "U04_arm_elev_140", ((0.44, -0.78, 1.32), (0.15, -0.02, 1.28), 60.0, 720, 720)),
            ("shoulder_160", "U04b_arm_elev_160", ((0.44, -0.78, 1.34), (0.15, -0.02, 1.30), 60.0, 720, 720)),
            ("elbow_flex", "U05_elbow_flexion", ((0.58, -0.62, 1.24), (0.30, -0.04, 1.14), 68.0, 720, 720)),
            ("araimandi_knee_hip", "L03_deep_araimandi", ((0.0, -1.20, 0.44), (0.0, -0.04, 0.36), 54.0, 720, 720)),
            ("knee_popliteal_back", "L03_deep_araimandi", ((0.65, 0.85, 0.34), (0.20, 0.0, 0.32), 62.0, 720, 720)),
        ]
        for key, pid, cspec in static_jobs:
            _reset_rig(ctrl)
            specs[pid]()
            bpy.context.view_layer.update()
            psd_fn(body, exp)
            bpy.context.view_layer.update()
            if key not in cam_specs:
                cam_specs[key] = cspec
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam, *cam_specs[key], outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

        # Auto-framed Pataka, Tripataka, Anjali Chest Clasp, Demi-pointe
        for key, pid, bone_name, offset, lens in (
            ("mudra_pataka", "U09_pataka_arm", "DEF-f_middle.01.L", (0.20, -0.26, 0.07), 72.0),
            ("mudra_tripataka", "U10_tripataka_arm", "DEF-f_middle.01.L", (0.20, -0.26, 0.07), 72.0),
            ("anjali_sym", "U11_anjali_clasp", "__BIMANUAL_MID__", (0.14, -0.44, 0.03), 56.0),
            ("foot_demi_pointe", "L05_demi_pointe", "DEF-toe.L", (0.28, -0.34, 0.08), 68.0),
            ("full_demi_pointe", "L05_demi_pointe", "DEF-pelvis.L", (1.05, -2.45, 0.12), 54.0),
        ):
            _reset_rig(ctrl)
            specs[pid]()
            bpy.context.view_layer.update()
            psd_fn(body, exp)
            bpy.context.view_layer.update()
            if key not in cam_specs:
                if bone_name == "__BIMANUAL_MID__":
                    jt = 0.5 * (exp.pose.bones["DEF-f_middle.01.L"].head.copy() + exp.pose.bones["DEF-f_middle.01.R"].head.copy())
                else:
                    jt = exp.pose.bones[bone_name].head.copy()
                cam_specs[key] = ((float(jt.x + offset[0]), float(jt.y + offset[1]), float(jt.z + offset[2])), (float(jt.x), float(jt.y), float(jt.z)), lens, 720, 720)
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam, *cam_specs[key], outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

        # Motion Clip Comparison Shots (`3C.1` vs `3C.2`)
        motion_shots = [
            ("front_srija_f086", "04_srija", 86, lambda exp_o: (
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), -2.75, 0.96),
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), 0.0, 0.88),
                54.0, 620, 780,
            )),
            ("shoulder_srija_f086", "04_srija", 86, lambda exp_o: (
                (float(exp_o.pose.bones["DEF-upper_arm.R"].head.x - 0.14), float(exp_o.pose.bones["DEF-upper_arm.R"].head.y - 0.62), float(exp_o.pose.bones["DEF-upper_arm.R"].head.z + 0.08)),
                (float(exp_o.pose.bones["DEF-upper_arm.R"].head.x + 0.03), float(exp_o.pose.bones["DEF-upper_arm.R"].head.y), float(exp_o.pose.bones["DEF-upper_arm.R"].head.z + 0.05)),
                66.0, 720, 720,
            )),
            ("side_nattadavu_f074", "01_natt", 74, lambda exp_o: (
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x) + 2.55, -0.35, 0.88),
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), 0.0, 0.80),
                54.0, 620, 780,
            )),
            ("anjali_kudithu_f148", "02_kud", 148, lambda exp_o: (
                (float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.x + exp_o.pose.bones["DEF-hand.R"].head.x) + 0.12), float(exp_o.pose.bones["DEF-hand.L"].head.y - 0.40), float(exp_o.pose.bones["DEF-hand.L"].head.z + 0.03)),
                (float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.x + exp_o.pose.bones["DEF-hand.R"].head.x)), float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.y + exp_o.pose.bones["DEF-hand.R"].head.y) - 0.04), float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.z + exp_o.pose.bones["DEF-hand.R"].head.z) + 0.02)),
                72.0, 720, 720,
            )),
            ("foot_kudithu_f022", "02_kud", 22, lambda exp_o: (
                (float(0.5 * (exp_o.pose.bones["DEF-toe.L"].head.x + exp_o.pose.bones["DEF-toe.R"].head.x) + 0.35), float(exp_o.pose.bones["DEF-toe.L"].head.y - 0.95), 0.24),
                (float(0.5 * (exp_o.pose.bones["DEF-toe.L"].head.x + exp_o.pose.bones["DEF-toe.R"].head.x)), -0.04, 0.12),
                62.0, 720, 720,
            )),
        ]
        for key, ctag, fr, cam_fn in motion_shots:
            bpy.ops.wm.open_mainfile(filepath=str(clip_map[ctag]))
            cam_m = _prep_scene(720, 720)
            bpy.context.scene.frame_set(fr)
            bpy.context.view_layer.update()
            exp_m = bpy.data.objects["Nritya_Export_Skeleton"]
            if key not in cam_specs:
                cam_specs[key] = cam_fn(exp_m)
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam_m, *cam_specs[key], outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

    manifest = P3C2_DIR / "phase3c2_board_renders_manifest.json"
    manifest.write_text(json.dumps(saved_paths, indent=2), encoding="utf-8")
    print("PHASE3C2_BOARD_RENDERS_OK:", len(saved_paths), "pairs rendered")


if __name__ == "__main__":
    main()


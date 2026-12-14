"""Part E — Consistent Before/After Visual Evidence Renderer (`BEFORE = Phase 3C/4.2` vs `AFTER = Phase 3C.1`).

Renders matched-camera, matched-lighting, matched-timestamp pairs under identical EEVEE settings:
  - Full-body Front (`04_srija f086`), Side (`01_nattadavu f074`), Three-Quarter (`L03_deep_araimandi`)
  - Shoulder Close-ups (`U04_arm_elev_140`, `04_srija f086`)
  - Elbow Close-up (`U05_elbow_flexion`)
  - Hand & Mudra Close-ups (`U09_pataka_arm`, `U10_tripataka_arm`, `02_kudithu f148 Anjali`)
  - Knee/Hip & Foot/Toe Close-ups (`L03_deep_araimandi`, `L05_demi_pointe`, `01_nattadavu f074` transition)

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c1_render_boards.py"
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
from phase3_motion_regression import _apply_frame_pose, _compute_hand_conjugation_quats, _sample_phase42_clip  # noqa: E402
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _curl_finger, _reset_rig  # noqa: E402
from phase3c1_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
PHASE3_DIR = EXP_DIR / "phase3"
PHASE3C1_DIR = EXP_DIR / "phase3c1"
BOARDS_TMP = ROOT / "data" / "tmp" / "experimental" / "phase3c1" / "boards"

BASE_BLEND = PHASE3_DIR / "phase3_skinned_dancer.blend"
C1_BLEND = PHASE3C1_DIR / "phase3c1_dancer.blend"


def _prep_scene(rx: int, ry: int) -> bpy.types.Object:
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    body = bpy.data.objects["HumanBody_Production"]
    body.hide_render = False
    body.hide_viewport = False
    for o in bpy.data.objects:
        if o.name.startswith("HumanBody_Phase1"):
            o.hide_render = True
            o.hide_viewport = True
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

    cq = _compute_hand_conjugation_quats()
    s_natt = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend")
    s_kud = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend")
    s_srija = _sample_phase42_clip(EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend")

    # Compute exact dynamic camera targets cleanly from BEFORE poses so BEFORE & AFTER match 1:1
    cam_specs: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, int, int]] = {}
    saved_paths: dict[str, dict[str, str]] = {}

    def _run_side(tag: str, blend_path: Path, is_c1: bool, clip_map: dict[str, tuple[str, int, Any]]) -> None:
        # 1. Static Pose Suite views (U04, U05, U09, U10, L03, L05)
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        cam = _prep_scene(720, 720)
        ctrl = bpy.data.objects["Nritya_Control_Rig"]
        exp = bpy.data.objects["Nritya_Export_Skeleton"]
        body = bpy.data.objects["HumanBody_Production"]
        hax = _compute_hand_rest_axes(ctrl)
        specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, hax)}

        pose_jobs = [
            ("neutral_apose", "U01_neutral_apose", lambda: ((1.10, -2.55, 1.05), (0.0, 0.0, 0.85), 54.0, 620, 780)),
            ("threeq_araimandi", "L03_deep_araimandi", lambda: ((1.20, -2.50, 1.05), (0.0, 0.0, 0.72), 54.0, 620, 780)),
            ("shoulder_140", "U04_arm_elev_140", lambda: ((0.40, -0.78, 1.38), (0.16, -0.02, 1.28), 65.0, 720, 720)),
            ("elbow_flex", "U05_elbow_flexion", lambda: ((0.58, -0.62, 1.24), (0.30, -0.04, 1.14), 68.0, 720, 720)),
            ("araimandi_knee_hip", "L03_deep_araimandi", lambda: ((0.0, -1.18, 0.44), (0.0, -0.04, 0.36), 54.0, 720, 720)),
        ]
        for key, pid, cam_fn in pose_jobs:
            _reset_rig(ctrl)
            specs[pid]()
            if is_c1:
                bpy.context.view_layer.update()
                apply_axilla_psd_keys(body, exp)
            bpy.context.view_layer.update()
            if key not in cam_specs:
                cam_specs[key] = cam_fn()
            c_loc, c_tgt, c_lens, rx, ry = cam_specs[key]
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam, c_loc, c_tgt, c_lens, rx, ry, outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

        # U09 Pataka, U10 Tripataka & L05 Demi-Pointe auto-framed around left joint
        for key, pid, bone_name, offset, lens in (
            ("mudra_pataka", "U09_pataka_arm", "DEF-f_middle.01.L", (0.20, -0.26, 0.07), 72.0),
            ("mudra_tripataka", "U10_tripataka_arm", "DEF-f_middle.01.L", (0.20, -0.26, 0.07), 72.0),
            ("foot_demi_pointe", "L05_demi_pointe", "DEF-toe.L", (0.28, -0.34, 0.08), 68.0),
            ("full_demi_pointe", "L05_demi_pointe", "DEF-pelvis.L", (1.05, -2.45, 0.12), 54.0),
        ):
            _reset_rig(ctrl)
            specs[pid]()
            if is_c1 and pid in ("U09_pataka_arm", "U10_tripataka_arm"):
                for s in ("L", "R"):
                    _curl_finger(ctrl, "thumb", s, (14.0, 8.0, 4.0), splay_deg=14.0)
                if pid == "U10_tripataka_arm":
                    for s in ("L", "R"):
                        _curl_finger(ctrl, "f_ring", s, (45.0, 70.0, 25.0), splay_deg=0.0)
            if is_c1:
                bpy.context.view_layer.update()
                apply_axilla_psd_keys(body, exp)
            bpy.context.view_layer.update()
            if key not in cam_specs:
                jt = exp.pose.bones[bone_name].head.copy()
                cam_specs[key] = ((float(jt.x + offset[0]), float(jt.y + offset[1]), float(jt.z + offset[2])), (float(jt.x), float(jt.y), float(jt.z)), lens, 720, 720)
            c_loc, c_tgt, c_lens, rx, ry = cam_specs[key]
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam, c_loc, c_tgt, c_lens, rx, ry, outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

        # 2. Motion Clip Shots (identical frame indices!)
        motion_shots = [
            ("front_srija_f086", "04_srija", 86, "DEF-spine", lambda exp_o: (
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), -2.75, 0.96),
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), 0.0, 0.88),
                54.0, 620, 780,
            )),
            ("shoulder_srija_f086", "04_srija", 86, "DEF-upper_arm.R", lambda exp_o: (
                (float(exp_o.pose.bones["DEF-upper_arm.R"].head.x - 0.14), float(exp_o.pose.bones["DEF-upper_arm.R"].head.y - 0.62), float(exp_o.pose.bones["DEF-upper_arm.R"].head.z + 0.08)),
                (float(exp_o.pose.bones["DEF-upper_arm.R"].head.x + 0.03), float(exp_o.pose.bones["DEF-upper_arm.R"].head.y), float(exp_o.pose.bones["DEF-upper_arm.R"].head.z + 0.05)),
                66.0, 720, 720,
            )),
            ("side_nattadavu_f074", "01_natt", 74, "DEF-spine", lambda exp_o: (
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x) + 2.55, -0.35, 0.88),
                (float(exp_o.pose.bones["DEF-spine"].matrix.translation.x), 0.0, 0.80),
                54.0, 620, 780,
            )),
            ("foot_nattadavu_f074", "01_natt", 74, "DEF-foot.R", lambda exp_o: (
                (float(exp_o.pose.bones["DEF-foot.R"].head.x + 0.48), float(exp_o.pose.bones["DEF-foot.R"].head.y - 0.56), 0.18),
                (float(exp_o.pose.bones["DEF-foot.R"].head.x), float(exp_o.pose.bones["DEF-foot.R"].head.y - 0.04), 0.07),
                64.0, 720, 720,
            )),
            ("anjali_kudithu_f148", "02_kud", 148, "DEF-hand.L", lambda exp_o: (
                (float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.x + exp_o.pose.bones["DEF-hand.R"].head.x) + 0.14), float(exp_o.pose.bones["DEF-hand.L"].head.y - 0.42), float(exp_o.pose.bones["DEF-hand.L"].head.z + 0.04)),
                (float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.x + exp_o.pose.bones["DEF-hand.R"].head.x)), float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.y + exp_o.pose.bones["DEF-hand.R"].head.y) - 0.04), float(0.5 * (exp_o.pose.bones["DEF-hand.L"].head.z + exp_o.pose.bones["DEF-hand.R"].head.z) + 0.02)),
                72.0, 720, 720,
            )),
        ]

        for key, ctag, fr, _, cam_fn in motion_shots:
            src_info = clip_map[ctag]
            if isinstance(src_info, Path):
                bpy.ops.wm.open_mainfile(filepath=str(src_info))
                cam_m = _prep_scene(720, 720)
                bpy.context.scene.frame_set(fr)
                bpy.context.view_layer.update()
                exp_m = bpy.data.objects["Nritya_Export_Skeleton"]
            else:
                bpy.ops.wm.open_mainfile(filepath=str(blend_path))
                cam_m = _prep_scene(720, 720)
                ctrl_m = bpy.data.objects["Nritya_Control_Rig"]
                exp_m = bpy.data.objects["Nritya_Export_Skeleton"]
                _apply_frame_pose(ctrl_m, src_info[fr]["ctrl"], cq)
                bpy.context.view_layer.update()

            if key not in cam_specs:
                cam_specs[key] = cam_fn(exp_m)
            c_loc, c_tgt, c_lens, rx, ry = cam_specs[key]
            outp = BOARDS_TMP / f"{key}_{tag}.png"
            _shoot(cam_m, c_loc, c_tgt, c_lens, rx, ry, outp)
            saved_paths.setdefault(key, {})[tag] = str(outp.relative_to(ROOT))

    _run_side(
        "before",
        BASE_BLEND,
        False,
        {"01_natt": s_natt, "02_kud": s_kud, "04_srija": s_srija},
    )
    _run_side(
        "after",
        C1_BLEND,
        True,
        {
            "01_natt": PHASE3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend",
            "02_kud": PHASE3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend",
            "04_srija": PHASE3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend",
        },
    )

    manifest = PHASE3C1_DIR / "phase3c1_board_renders_manifest.json"
    manifest.write_text(json.dumps(saved_paths, indent=2), encoding="utf-8")
    print("PHASE3C1_BOARD_RENDERS_OK:", len(saved_paths), "pairs rendered")


if __name__ == "__main__":
    main()

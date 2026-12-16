"""An original, non-training Blender fixture for reassuring the Nritya rig.

An intentionally planted, authored five-second exercise probes independent
hands, finger shapes, timed expressions and retargeting controls. It is not an
expert-approved adavu, is not copied from a performance, and is not loaded by
the Studio planner. Re-run with a new -- output name to keep the source intact.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_nritya_human_revision import ARM, BODY, CONTROL, camera_at, render, show_pose
from phase3_pose_library import build_pose_specs
from phase3_pose_tests import _aim_fk, _compute_hand_rest_axes, _curl_finger, _move_world, _rotate_hand_anatomical, _rotate_world

FPS = 24
BPM = 96
FRAME_END = 121
FACE_KEYS = ("NR_Blink_L", "NR_Blink_R", "NR_Smile_L", "NR_Smile_R", "NR_Brow_L", "NR_Brow_R", "NR_Jaw")
# frame, reach side/bias, lift, ring curl side, eye cue, facial timing.
BEATS = (
    (1, 0, .18, 0, 0, (.05, .04, .10, .09, .12, .11, .01)),
    (12, 1, .28, 0, 15, (.02, .03, .12, .10, .24, .14, .01)),
    (19, 1, .79, -1, 23, (.03, .02, .32, .14, .57, .20, .02)),
    (29, 1, .79, -1, 23, (.07, .04, .35, .15, .51, .19, .04)),
    (36, 0, .32, 0, 6, (.44, .23, .20, .19, .28, .24, .02)),
    (46, -1, .36, 0, -16, (.03, .04, .13, .19, .15, .38, .01)),
    (62, -1, .77, 1, -22, (.03, .04, .15, .34, .23, .60, .02)),
    (74, -1, .77, 1, -22, (.03, .04, .14, .36, .20, .55, .03)),
    (90, 0, .43, 0, -8, (.22, .38, .19, .24, .25, .32, .02)),
    (106, 0, .20, 0, 0, (.05, .05, .11, .12, .13, .15, .01)),
    (121, 0, .18, 0, 0, (.05, .04, .10, .09, .12, .11, .01)),
)


def setup_pose(ctrl, arm, specs, hand_axes, bias, lift, ring_side, turn):
    show_pose("L02_araimandi", specs, ctrl)
    _move_world(ctrl, "torso", Vector((.016 * bias, 0, .009 * lift)))
    bpy.context.view_layer.update()
    for side, sign in (("L", 1), ("R", -1)):
        focal = sign == bias
        high = lift * (1.0 if focal else .24)
        upper = Vector((sign * (.55 + .29 * high), -.43, -.52 + .80 * high))
        lower = Vector((sign * (.22 + .22 * high), -.72, .24 + .74 * high))
        _aim_fk(ctrl, f"upper_arm_fk.{side}", upper)
        bpy.context.view_layer.update()
        _aim_fk(ctrl, f"forearm_fk.{side}", lower, twist_deg=(-14 - 22 * high) * sign)
        bpy.context.view_layer.update()
        _rotate_hand_anatomical(ctrl, hand_axes, side, pitch_deg=-29 + 11 * high)
        for j, finger in enumerate(("f_index", "f_middle", "f_ring", "f_pinky")):
            # The two palms are intentionally not mirrored when accented.
            curl = (62.0, 67.0, 34.0) if j == 2 and sign == ring_side else (1+j, 2+j, 2.0)
            _curl_finger(ctrl, finger, side, curl, splay_deg=(j-1.4)*1.2)
        _curl_finger(ctrl, "thumb", side, (26, 13, 8), splay_deg=-6)
    if "head" not in ctrl.pose.bones:
        raise RuntimeError("Missing head control")
    _rotate_world(ctrl, "head", Matrix.Rotation(turn * 0.0174532925199433, 3, "Z"))
    bpy.context.view_layer.update()


def install_keys(ctrl, body, sampled):
    matrices = {name: [states[name] for _, states, _ in sampled] for name in sampled[0][1]}
    changed = [
        name for name, poses in matrices.items()
        if any(max(abs(a - b) for r1, r2 in zip(mat, poses[0]) for a, b in zip(r1, r2)) > 1e-6 for mat in poses[1:])
    ]
    for name, poses in matrices.items():
        bone = ctrl.pose.bones[name]
        loc, rot, scale = poses[0].decompose()
        bone.rotation_mode = "QUATERNION"
        bone.location, bone.rotation_quaternion, bone.scale = loc, rot, scale
    morphs = [
        obj.data.shape_keys for obj in bpy.context.scene.objects
        if obj.type == "MESH" and not obj.hide_render and obj.data.shape_keys
        and any(name in obj.data.shape_keys.key_blocks for name in FACE_KEYS)
    ]
    last_q = {}
    for frame, states, face in sampled:
        for name in changed:
            bone = ctrl.pose.bones[name]
            loc, rot, scale = states[name].decompose()
            if name in last_q and last_q[name].dot(rot) < 0:
                rot.negate()
            last_q[name] = rot.copy()
            bone.location, bone.rotation_quaternion, bone.scale = loc, rot, scale
            for attr in ("location", "rotation_quaternion", "scale"):
                bone.keyframe_insert(data_path=attr, frame=frame, group=name)
        for name, value in zip(FACE_KEYS, face):
            for data in morphs:
                kb = data.key_blocks.get(name)
                if kb is not None:
                    kb.value = value
                    kb.keyframe_insert(data_path="value", frame=frame, group="Original timed performance")
    if ctrl.animation_data and ctrl.animation_data.action:
        ctrl.animation_data.action.name = "Nritya | independent palms and head timing"
    if body.data.shape_keys.animation_data and body.data.shape_keys.animation_data.action:
        body.data.shape_keys.animation_data.action.name = "Nritya | independent face timing"
    return changed


def sample(scene, arm, body):
    report = {}
    for frame in (1, 12, 19, 29, 36, 46, 62, 74, 90, 106, FRAME_END):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        parts = {}
        for s in ("L", "R"):
            wrist = arm.pose.bones[f"DEF-hand.{s}"].head
            ring = arm.pose.bones[f"DEF-f_ring.03.{s}"].tail
            foot = arm.pose.bones[f"DEF-foot.{s}"].head
            parts[s] = {
                "wrist_xyz": list(wrist), "ankle_xyz": list(foot),
                "ring_tip_to_wrist_m": (ring - wrist).length,
            }
        report[frame] = {
            "hands": parts,
            "face": {n: body.data.shape_keys.key_blocks[n].value for n in FACE_KEYS},
            "head_forward": list((arm.pose.bones["DEF-spine.006"].matrix.to_quaternion() @ (arm.data.bones["DEF-spine.006"].matrix_local.to_quaternion().inverted() @ Vector((0, -1, 0)))).normalized()),
        }
    first = report[19]
    second = report[62]
    assert first["hands"]["L"]["wrist_xyz"][2] > first["hands"]["R"]["wrist_xyz"][2] + .09, first
    assert second["hands"]["R"]["wrist_xyz"][2] > second["hands"]["L"]["wrist_xyz"][2] + .09, second
    assert first["hands"]["L"]["ring_tip_to_wrist_m"] > first["hands"]["R"]["ring_tip_to_wrist_m"] + .014, first
    assert second["hands"]["R"]["ring_tip_to_wrist_m"] > second["hands"]["L"]["ring_tip_to_wrist_m"] + .014, second
    assert first["face"]["NR_Brow_L"] > first["face"]["NR_Brow_R"] + .20, first
    assert second["face"]["NR_Brow_R"] > second["face"]["NR_Brow_L"] + .20, second
    turn = Vector(first["head_forward"]).angle(Vector(second["head_forward"]))
    assert turn > .25, turn
    drift = {
        s: max((Vector(k["hands"][s]["ankle_xyz"]) - Vector(report[1]["hands"][s]["ankle_xyz"])).length for k in report.values())
        for s in ("L", "R")
    }
    assert max(drift.values()) < .025, drift
    return report, turn, drift


def main():
    args = sys.argv[sys.argv.index("--")+1:]
    out = Path(args[0]).resolve()
    if not bpy.data.filepath.endswith(("nritya-bhairavi-style-v03.blend", "nritya-bhairavi-style-v05.blend")):
        raise ValueError("Load a versioned v03 or v05 character before the calibration")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"nritya-bhairavi-articulation-rehearsal-{out.name.rsplit(chr(45),1)[-1]}.blend"
    if dest.exists():
        raise FileExistsError("Use a new output directory; no Blender files will be overwritten.")
    ctrl, arm, body = [bpy.data.objects[name] for name in (CONTROL, ARM, BODY)]
    if ctrl.animation_data:
        ctrl.animation_data_clear()
    if body.data.shape_keys.animation_data and body.data.shape_keys.animation_data.action:
        body.data.shape_keys.animation_data.action = None
    axes = _compute_hand_rest_axes(ctrl)
    specs = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, arm, axes)}
    key_poses = []
    for frame, bias, lift, ring_side, turn, face in BEATS:
        setup_pose(ctrl, arm, specs, axes, bias, lift, ring_side, turn)
        key_poses.append((frame, {pose_bone.name: pose_bone.matrix_basis.copy() for pose_bone in ctrl.pose.bones}, face))
    changed = install_keys(ctrl, body, key_poses)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = FRAME_END
    for name in list(scene.timeline_markers.keys()):
        scene.timeline_markers.remove(scene.timeline_markers[name])
    for i, frame in enumerate(range(1, FRAME_END + 1, int(round(FPS * 60 / BPM)))):
        scene.timeline_markers.new(f"Original 96 BPM count {1+i}", frame=frame)
    report, turn, drift = sample(scene, arm, body)
    eyelids = {name: bpy.data.objects.get(name) for name in ("Eyelid | upper L", "Eyelid | upper R")}
    if all(eyelids.values()):
        scene.frame_set(36)
        for side in ("L", "R"):
            key = f"NR_Blink_{side}"
            lid = eyelids[f"Eyelid | upper {side}"].data.shape_keys.key_blocks[key].value
            assert abs(lid - body.data.shape_keys.key_blocks[key].value) < 1e-5
        assert eyelids["Eyelid | upper L"].data.shape_keys.key_blocks["NR_Blink_L"].value > \
            eyelids["Eyelid | upper R"].data.shape_keys.key_blocks["NR_Blink_R"].value + .14
    scene.frame_set(19)
    scene.camera = camera_at("Articulation | rehearsal three-quarter", (1.55, -4.2, 1.45), (0, -.03, .82), 2.23)
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))
    stage = scene.camera
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 760, 610, 100
    render(scene, stage, out / "rehearsal-accent-left.png")
    scene.frame_set(62)
    render(scene, stage, out / "rehearsal-accent-right.png")
    scene.frame_set(19)
    palm = arm.pose.bones["DEF-f_middle.01.L"].head
    hand_cam = camera_at("Articulation | highlighted palm", palm + Vector((.30, -2, .62)), palm, .31)
    render(scene, hand_cam, out / "rehearsal-left-hand.png")
    scene.frame_set(62)
    head = arm.pose.bones["DEF-spine.006"].tail
    face_cam = camera_at("Articulation | timed expression", head + Vector((-.45, -2.4, .20)), head + Vector((0, -.07, -.055)), .47)
    render(scene, face_cam, out / "rehearsal-expression.png")
    proof = {
        "scope": "An original animation/rig QA fixture only; neither performance training data nor expert-reviewed choreography",
        "frames_per_second": FPS, "duration_s": (FRAME_END - 1) / FPS, "illustrative_bpm": BPM,
        "animation_controls": changed, "head_turn_difference_radians": turn, "max_ankle_drift_m": drift,
        "poses": report,
    }
    (out / "rehearsal-articulation-proof.json").write_text(json.dumps(proof, indent=2), encoding="utf8")
    print("VERDICT: PASS", json.dumps({k: v for k, v in proof.items() if k != "poses"}), flush=True)


if __name__ == "__main__":
    main()

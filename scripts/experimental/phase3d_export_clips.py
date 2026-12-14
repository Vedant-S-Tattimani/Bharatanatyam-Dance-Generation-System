"""Phase 3D Clip & Reference Pose Exporter for Experimental Nritya Frontend.

Reads the untouched Phase 3C.2 retargeted Blender scenes (`phase3c2_retarget_01..04.blend`),
bakes `Nritya_Export_Skeleton` in memory to temporary glTF GLBs, verifies 100% rest-pose
node compatibility against `phase3c2_dancer_test.glb`, extracts exact 30 FPS Three.js
AnimationClip JSON tracks + synchronized AAC clip audio + 2D landmark fallback frames,
and saves Blender ground-truth parity snapshots under `data/blender/experimental/phase3d/`.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3d_export_clips.py"
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_deformation_tests import PARITY_PROBE_SPEC  # noqa: E402
from phase3_pose_library import build_pose_specs  # noqa: E402
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402
from phase3c2_psd_math import apply_axilla_psd_keys  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
P3C2_DIR = EXP_DIR / "phase3c2"
P3D_DIR = EXP_DIR / "phase3d"
FE_PUBLIC = P3D_DIR / "frontend_exp" / "public"
CLIPS_OUT_DIR = FE_PUBLIC / "clips"
TMP_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3d"

REF_GLB = P3C2_DIR / "phase3c2_dancer_test.glb"
DANCER_BLEND = P3C2_DIR / "phase3c2_dancer.blend"

CLIP_SPECS = [
    {
        "clip_id": "01_nattadavu_araimandi",
        "title": "Nattadavu Araimandi",
        "adavu": "nattadavu",
        "tala": "adi",
        "bpm": 100.0,
        "video_path": Path("D:/dance clone/data/adavus/videos/Nattadavu1.mp4"),
        "blend_path": P3C2_DIR / "phase3c2_retarget_01_nattadavu_araimandi.blend",
        "mocap_path": MOCAP_DIR / "01_nattadavu_araimandi.json",
        "sample_frames": [0, 30, 74, 110, 144],
    },
    {
        "clip_id": "02_kudithu_mettu",
        "title": "Kudithu Mettu",
        "adavu": "kudithu_mettu",
        "tala": "adi",
        "bpm": 96.0,
        "video_path": Path("D:/dance clone/data/adavus/videos/KudithuMettuAdavu1.mp4"),
        "blend_path": P3C2_DIR / "phase3c2_retarget_02_kudithu_mettu.blend",
        "mocap_path": MOCAP_DIR / "02_kudithu_mettu.json",
        "sample_frames": [0, 22, 40, 88, 148],
    },
    {
        "clip_id": "03_thaiyathaihi_combined",
        "title": "Thaiyathaihi Combined",
        "adavu": "thaiyathaihi",
        "tala": "adi",
        "bpm": 104.0,
        "video_path": Path("D:/dance clone/data/adavus/videos/ThaiyaThaihi4.mp4"),
        "blend_path": P3C2_DIR / "phase3c2_retarget_03_thaiyathaihi_combined.blend",
        "mocap_path": MOCAP_DIR / "03_thaiyathaihi_combined.json",
        "sample_frames": [0, 36, 75, 112, 146],
    },
    {
        "clip_id": "04_srija_jathi_sequence",
        "title": "Srija Jathi Sequence",
        "adavu": "jathi",
        "tala": "adi",
        "bpm": 124.0,
        "video_path": Path("D:/downloads/Fast paced BHARATANATYAM JATHI_ Angayaar kanni Varnam_ jathis_ Srija Ramakrishna_ Arangetram_720p.mp4"),
        "blend_path": P3C2_DIR / "phase3c2_retarget_04_srija_jathi_sequence.blend",
        "mocap_path": MOCAP_DIR / "04_srija_jathi_sequence.json",
        "sample_frames": [0, 24, 60, 86, 125, 148],
    },
]

_COMP_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_FMT_MAP = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}


def _to_gltf(v: Vector) -> list[float]:
    return [round(float(v.x), 5), round(float(v.z), 5), round(float(-v.y), 5)]


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    jlen, = struct.unpack("<I", raw[12:16])
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    off = 20 + jlen
    blen, _btype = struct.unpack("<II", raw[off : off + 8])
    bin_blob = raw[off + 8 : off + 8 + blen]
    return gltf, bin_blob


def _read_accessor(gltf: dict[str, Any], blob: bytes, acc_idx: int) -> list[float]:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp = _COMP_SIZE[acc["type"]]
    fmt = _FMT_MAP[acc["componentType"]]
    esize = struct.calcsize("<" + fmt)
    stride = int(bv.get("byteStride") or (comp * esize))
    base = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    out: list[float] = []
    for k in range(int(acc["count"])):
        pos = base + k * stride
        vals = struct.unpack("<" + fmt * comp, blob[pos : pos + comp * esize])
        out.extend(round(float(x), 6) for x in vals)
    return out


def _rest_node_map(gltf: dict[str, Any]) -> dict[str, tuple[list[float], list[float]]]:
    out: dict[str, tuple[list[float], list[float]]] = {}
    for nd in gltf.get("nodes", []):
        name = nd.get("name")
        if name:
            out[name] = (
                [float(x) for x in nd.get("translation", [0.0, 0.0, 0.0])],
                [float(x) for x in nd.get("rotation", [0.0, 0.0, 0.0, 1.0])],
            )
    return out


def _find_probe_indices(body_obj: bpy.types.Object) -> dict[str, int]:
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in body_obj.data.vertices], dtype=np.float64)
    return {
        pname: int(np.argmin(np.linalg.norm(coords - np.array(target_xyz, dtype=np.float64), axis=1)))
        for pname, target_xyz in PARITY_PROBE_SPEC.items()
    }


def _export_open_scene_tracks(
    out_tmp_glb: Path,
    exp: bpy.types.Object,
    body_obj: bpy.types.Object,
    submeshes: list[bpy.types.Object],
    ctrl: bpy.types.Object,
    frame_start: int,
    frame_end: int,
    fps: int,
    anim_name: str,
    ref_nodes: dict[str, tuple[list[float], list[float]]],
) -> dict[str, Any]:
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    if exp.animation_data is None:
        exp.animation_data_create()
    exp.animation_data.action = None

    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    bpy.context.view_layer.objects.active = exp
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(
        frame_start=frame_start,
        frame_end=frame_end,
        only_selected=False,
        visual_keying=True,
        clear_constraints=True,
        bake_types={"POSE"},
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    if exp.animation_data and exp.animation_data.action:
        exp.animation_data.action.name = anim_name

    bpy.data.objects.remove(ctrl, do_unlink=True)
    sk = body_obj.data.shape_keys
    keep_acts = {exp.animation_data.action}
    if sk and sk.animation_data and sk.animation_data.action:
        keep_acts.add(sk.animation_data.action)
    for rem_act in list(bpy.data.actions):
        if rem_act not in keep_acts:
            bpy.data.actions.remove(rem_act, do_unlink=True)

    scene.frame_set(frame_start)
    bpy.ops.object.select_all(action="DESELECT")
    exp.select_set(True)
    body_obj.select_set(True)
    for sm in submeshes:
        sm.select_set(True)
    bpy.context.view_layer.objects.active = exp

    if out_tmp_glb.exists():
        out_tmp_glb.unlink()
    bpy.ops.export_scene.gltf(
        filepath=str(out_tmp_glb),
        export_format="GLB",
        use_selection=True,
        export_def_bones=False,
        export_skins=True,
        export_all_influences=False,
        export_normals=True,
        export_materials="EXPORT",
        export_animations=True,
        export_animation_mode="SCENE",
        export_nla_strips_merged_animation_name=anim_name,
        export_bake_animation=True,
        export_frame_range=True,
        export_anim_single_armature=False,
        export_morph=True,
        export_morph_normal=True,
        export_morph_animation=True,
        export_apply=False,
    )

    gltf, blob = _read_glb(out_tmp_glb)
    cur_nodes = _rest_node_map(gltf)
    max_t_diff = 0.0
    max_q_diff = 0.0
    for bname, (rt, rq) in ref_nodes.items():
        if not bname.startswith("DEF-"):
            continue
        ct, cq = cur_nodes[bname]
        max_t_diff = max(max_t_diff, max(abs(a - b) for a, b in zip(ct, rt)))
        dot = sum(a * b for a, b in zip(cq, rq))
        cq_s = [-x for x in cq] if dot < 0 else cq
        max_q_diff = max(max_q_diff, max(abs(a - b) for a, b in zip(cq_s, rq)))
    if max_t_diff > 1e-4 or max_q_diff > 1e-4:
        raise RuntimeError(f"Rest node mismatch against reference GLB: t={max_t_diff}, q={max_q_diff}")

    tracks: list[dict[str, Any]] = []
    skipped_const_tracks = 0
    for anim in gltf.get("animations", []):
        samplers = anim.get("samplers", [])
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            node_idx = tgt.get("node")
            path = tgt.get("path")
            if node_idx is None or path is None:
                continue
            node_name = gltf["nodes"][node_idx].get("name", "")
            smp = samplers[ch["sampler"]]
            times = _read_accessor(gltf, blob, smp["input"])
            vals = _read_accessor(gltf, blob, smp["output"])

            if path == "scale":
                # Verify child scale stays unity [1,1,1] before compacting
                if max(abs(v - 1.0) for v in vals) < 1e-4:
                    skipped_const_tracks += 1
                    continue
                three_path, ttype = "scale", "vector"
            elif path == "translation":
                # Keep root DEF-spine translation; compact constant child bone rest offsets if unmoved
                if node_name != "DEF-spine":
                    rt, _ = ref_nodes[node_name]
                    diffs = [abs(vals[k * 3 + j] - rt[j]) for k in range(len(times)) for j in range(3)]
                    if max(diffs) < 1e-5:
                        skipped_const_tracks += 1
                        continue
                three_path, ttype = "position", "vector"
            elif path == "rotation":
                three_path, ttype = "quaternion", "quaternion"
            elif path == "weights":
                three_path, ttype = "morphTargetInfluences", "number"
            else:
                continue

            tracks.append({
                "name": f"{node_name}.{three_path}",
                "type": ttype,
                "times": times,
                "values": vals,
            })

    return {
        "max_rest_t_diff_m": round(max_t_diff, 7),
        "max_rest_q_diff": round(max_q_diff, 7),
        "skipped_const_tracks": skipped_const_tracks,
        "tracks": tracks,
    }


def _mocap_to_studio_frames(mocap_doc: dict[str, Any]) -> list[dict[str, Any]]:
    frames_out: list[dict[str, Any]] = []
    for k, f in enumerate(mocap_doc.get("frames", [])):
        bp = f.get("body_points_local_m") or []
        # Convert Z-up metric Blender coordinates (+X left, -Y fwd, +Z up) to 2D Canvas Studio units
        pose_world = [
            [round(float(p[0]) / 0.46, 4), round(-float(p[2]) / 0.46, 4), round(-float(p[1]) / 0.46, 4)]
            for p in bp
        ]
        fc = f.get("foot_contact") or {}
        rt = f.get("root_translation_m") or [0.0, 0.0, 0.85]
        frames_out.append({
            "t": round(float(f.get("t", k / 30.0)), 4),
            "f": k,
            "pose_world": pose_world,
            "travel_x": round(float(rt[0]), 4),
            "jump_y": round(float(fc.get("jump_height_m", 0.0)) / 0.46, 4),
            "foot_l_y": round(float(fc.get("left_height_m", 0.0)) / 0.46, 4),
            "foot_r_y": round(float(fc.get("right_height_m", 0.0)) / 0.46, 4),
            "adavu": str(mocap_doc.get("clip_id", "")),
            "source_stem": str(mocap_doc.get("source_stem", "")),
            "confirmed": True,
        })
    return frames_out


def main() -> None:
    P3D_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMP"] = str(TMP_DIR)

    ref_gltf, _ = _read_glb(REF_GLB)
    ref_nodes = _rest_node_map(ref_gltf)

    clip_manifest: list[dict[str, Any]] = []
    parity_refs: dict[str, Any] = {"clips": {}, "poses": []}

    for spec in CLIP_SPECS:
        cid = str(spec["clip_id"])
        mocap_doc = json.loads(Path(spec["mocap_path"]).read_text(encoding="utf-8"))
        n_frames = int(mocap_doc["n_frames"])
        fps = int(round(float(mocap_doc["fps"])))
        start_s = float(mocap_doc["start_s_in_source"])
        duration_s = round((n_frames - 1) / float(fps), 4)

        bpy.ops.wm.open_mainfile(filepath=str(spec["blend_path"]))
        ctrl = bpy.data.objects["Nritya_Control_Rig"]
        exp = bpy.data.objects["Nritya_Export_Skeleton"]
        body = bpy.data.objects["HumanBody_Production"]
        submeshes = [bpy.data.objects[n] for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue") if n in bpy.data.objects]
        probe_idx = _find_probe_indices(body)
        sk = body.data.shape_keys

        sample_snaps: list[dict[str, Any]] = []
        for f_idx in spec["sample_frames"]:
            bpy.context.scene.frame_set(int(f_idx))
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            deps.update()
            eb = body.evaluated_get(deps)
            sample_snaps.append({
                "frame": int(f_idx),
                "time_s": round(float(f_idx) / float(fps), 6),
                "psd_weights": {
                    kn: round(float(sk.key_blocks[kn].value), 5)
                    for kn in ("PSD_Axilla_Abduct_L", "PSD_Axilla_Abduct_R", "PSD_Axilla_Adduct_L", "PSD_Axilla_Adduct_R")
                } if sk else {},
                "min_vertex_z_m": round(min(float((eb.matrix_world @ v.co).z) for v in eb.data.vertices), 5),
                "bones_gltf_m": {pb.name: _to_gltf(exp.matrix_world @ pb.head) for pb in exp.pose.bones},
                "probe_verts_gltf_m": {pn: _to_gltf(eb.matrix_world @ eb.data.vertices[vi].co) for pn, vi in probe_idx.items()},
            })
        parity_refs["clips"][cid] = {
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": duration_s,
            "samples": sample_snaps,
        }

        tmp_glb = TMP_DIR / f"{cid}_tracks.glb"
        baked = _export_open_scene_tracks(tmp_glb, exp, body, submeshes, ctrl, 0, n_frames - 1, fps, cid, ref_nodes)

        # Extract synchronized source audio slice via ffmpeg
        audio_rel = None
        audio_out = CLIPS_OUT_DIR / f"{cid}.m4a"
        vpath = Path(spec["video_path"])
        if vpath.is_file():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{start_s:.3f}",
                    "-t", f"{n_frames / float(fps):.3f}",
                    "-i", str(vpath),
                    "-vn", "-c:a", "aac", "-b:a", "128k",
                    str(audio_out),
                ],
                check=True,
            )
            audio_rel = f"/clips/{cid}.m4a"

        # Build rhythmic beat markers matching mocap duration & BPM (marked strictly as source grid metadata)
        bpm = float(spec["bpm"])
        period = 60.0 / bpm
        beats = []
        t_b = 0.0
        bi = 0
        while t_b <= duration_s + 1e-4:
            beats.append({
                "index": bi,
                "time_s": round(t_b, 4),
                "tala_pos": (bi % 8) + 1,
                "is_sam": bi % 8 == 0,
                "local_bpm": bpm,
                "energy": 0.72 if bi % 8 == 0 else 0.45,
            })
            bi += 1
            t_b += period

        clip_payload = {
            "schema_version": "1.0",
            "clip_id": cid,
            "title": spec["title"],
            "adavu": spec["adavu"],
            "tala": spec["tala"],
            "bpm": bpm,
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": duration_s,
            "audio_url": audio_rel,
            "source_stem": str(mocap_doc.get("source_stem", "")),
            "source_start_s": start_s,
            "source_end_s": float(mocap_doc.get("end_s_in_source", start_s + duration_s)),
            "beats": beats,
            "tracks": baked["tracks"],
            "fallback_frames": _mocap_to_studio_frames(mocap_doc),
        }
        clip_json_path = CLIPS_OUT_DIR / f"{cid}.json"
        clip_json_path.write_text(json.dumps(clip_payload, separators=(",", ":")), encoding="utf-8")

        clip_manifest.append({
            "clip_id": cid,
            "title": spec["title"],
            "adavu": spec["adavu"],
            "tala": spec["tala"],
            "bpm": bpm,
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": duration_s,
            "url": f"/clips/{cid}.json",
            "audio_url": audio_rel,
            "track_count": len(baked["tracks"]),
            "max_rest_t_diff_m": baked["max_rest_t_diff_m"],
            "max_rest_q_diff": baked["max_rest_q_diff"],
            "json_bytes": clip_json_path.stat().st_size,
            "audio_bytes": audio_out.stat().st_size if audio_out.is_file() else 0,
        })

    # Export explicit Part F supplementary static pose tracks (L01 neutral standing, L09 jump takeoff)
    bpy.ops.wm.open_mainfile(filepath=str(DANCER_BLEND))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    submeshes = [bpy.data.objects[n] for n in ("Eye_L", "Eye_R", "UpperTeeth", "LowerTeeth", "Tongue") if n in bpy.data.objects]
    probe_idx = _find_probe_indices(body)
    sk = body.data.shape_keys
    specs_by_id = {pid: fn for pid, _, fn, _, _ in build_pose_specs(ctrl, exp, _compute_hand_rest_axes(ctrl))}
    extra_ids = [("L01_neutral_stance", "Neutral standing (L01)"), ("L09_jump_takeoff", "Jump takeoff (L09)")]

    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 0
    scene.frame_end = len(extra_ids) - 1
    if ctrl.animation_data is None:
        ctrl.animation_data_create()
    ctrl.animation_data.action = bpy.data.actions.new(name="Phase3D_ExtraPosesCtrl")
    if sk.animation_data is None:
        sk.animation_data_create()
    sk.animation_data.action = bpy.data.actions.new(name="Phase3D_ExtraPosesSk")

    for fi, (pid, label) in enumerate(extra_ids):
        scene.frame_set(fi)
        _reset_rig(ctrl)
        specs_by_id[pid]()
        bpy.context.view_layer.update()
        psd_vals = apply_axilla_psd_keys(body, exp)
        bpy.context.view_layer.update()
        for pb in ctrl.pose.bones:
            pb.keyframe_insert(data_path="location", frame=fi)
            if pb.rotation_mode == "QUATERNION":
                pb.keyframe_insert(data_path="rotation_quaternion", frame=fi)
            else:
                pb.keyframe_insert(data_path="rotation_euler", frame=fi)
            pb.keyframe_insert(data_path="scale", frame=fi)
        for kn, wv in psd_vals.items():
            if kn in sk.key_blocks:
                sk.key_blocks[kn].value = float(wv)
                sk.key_blocks[kn].keyframe_insert(data_path="value", frame=fi)
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        eb = body.evaluated_get(deps)
        parity_refs["poses"].append({
            "frame": fi,
            "pose_id": pid,
            "label": label,
            "psd_weights": {k: round(float(v), 5) for k, v in psd_vals.items()},
            "min_vertex_z_m": round(min(float((eb.matrix_world @ v.co).z) for v in eb.data.vertices), 5),
            "bones_gltf_m": {pb.name: _to_gltf(exp.matrix_world @ pb.head) for pb in exp.pose.bones},
            "probe_verts_gltf_m": {pn: _to_gltf(eb.matrix_world @ eb.data.vertices[vi].co) for pn, vi in probe_idx.items()},
        })

    extra_baked = _export_open_scene_tracks(
        TMP_DIR / "extra_poses.glb", exp, body, submeshes, ctrl, 0, len(extra_ids) - 1, 24, "Phase3D_ExtraPoses", ref_nodes
    )
    extra_json = CLIPS_OUT_DIR / "extra_poses.json"
    extra_json.write_text(
        json.dumps({"schema_version": "1.0", "fps": 24, "poses": [{"frame": i, "pose_id": pid, "label": lbl} for i, (pid, lbl) in enumerate(extra_ids)], "tracks": extra_baked["tracks"]}, separators=(",", ":")),
        encoding="utf-8",
    )

    # Copy Blender 12-pose parity reference cleanly for Three.js verification without altering Phase 3C.2
    p3c2_parity = json.loads((P3C2_DIR / "phase3c2_blender_parity_reference.json").read_text(encoding="utf-8"))
    parity_refs["embedded_12_poses"] = p3c2_parity["poses"]

    manifest_path = CLIPS_OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model_url": "/models/phase3c2_dancer_test.glb",
                "extra_poses_url": "/clips/extra_poses.json",
                "clips": clip_manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ref_out = P3D_DIR / "phase3d_blender_parity_ref.json"
    ref_out.write_text(json.dumps(parity_refs, indent=2), encoding="utf-8")
    print("PHASE3D_EXPORT_CLIPS_OK:", json.dumps(clip_manifest, indent=2))


if __name__ == "__main__":
    main()


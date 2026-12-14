"""Phase 3C.2 Part C — Independent Foot Contact & Kudithu Mettu 49.015mm Audit.

Compares `mocap/02_kudithu_mettu.json`, `phase4_2_retarget_02_kudithu_mettu.blend`, and
`phase3c1_retarget_02_kudithu_mettu.blend` frame-by-frame across `f15..f29` (the 49.015mm
event at f22), `f35..f44` (demi-pointe), and `f138..f149` (landing/turn), plus independently
verifies stance/transition skate & floor penetration across all 4 Phase 3C.1 clips and the
U10 Tripataka ring-finger spike vertices.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_audit_feet.py"
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_tests import _aim_fk, _compute_hand_rest_axes, _curl_finger, _reset_rig, _rotate_hand_anatomical  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
MOCAP_DIR = EXP_DIR / "mocap"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_FT_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "foot_audit"

CLIPS = [
    ("01_nattadavu_araimandi", EXP_DIR / "phase4_2_retarget_01_nattadavu_araimandi.blend", P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend", MOCAP_DIR / "01_nattadavu_araimandi.json"),
    ("02_kudithu_mettu", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", MOCAP_DIR / "02_kudithu_mettu.json"),
    ("03_thaiyathaihi_combined", EXP_DIR / "phase4_2_retarget_03_thaiyathaihi_combined.blend", P3C1_DIR / "phase3c1_retarget_03_thaiyathaihi_combined.blend", MOCAP_DIR / "03_thaiyathaihi_combined.json"),
    ("04_srija_jathi_sequence", EXP_DIR / "phase4_2_retarget_04_srija_jathi_sequence.blend", P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend", MOCAP_DIR / "04_srija_jathi_sequence.json"),
]


def _setup_lighting(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        prefs.preferences.compute_device_type = "CUDA"
        prefs.preferences.get_devices()
        for dev in prefs.preferences.devices:
            if dev.type in {"CUDA", "OPTIX"}:
                dev.use = True
                scene.cycles.device = "GPU"
    scene.cycles.samples = 24
    scene.render.resolution_x = 768
    scene.render.resolution_y = 640
    scene.render.image_settings.file_format = "PNG"
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.14, 0.15, 0.18, 1.0)
            bg.inputs[1].default_value = 0.85


def _render_foot_cam(scene: bpy.types.Scene, name: str, tgt: Vector, outp: Path) -> None:
    cd = bpy.data.cameras.new(name)
    cd.lens = 58.0
    co = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(co)
    co.location = tgt + Vector((0.35, -1.05, 0.24))
    co.rotation_euler = (tgt - co.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = co
    scene.render.filepath = str(outp)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(co, do_unlink=True)
    bpy.data.cameras.remove(cd, do_unlink=True)


def _sample_clip_feet(bpath: Path, is_p42: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bpy.ops.wm.open_mainfile(filepath=str(bpath))
    scene = bpy.context.scene
    ctrl = next(o for o in bpy.data.objects if o.type == "ARMATURE" and "foot_ik.L" in o.pose.bones)
    exp = bpy.data.objects.get("Nritya_Export_Skeleton") or ctrl
    body = bpy.data.objects.get("HumanBody_Production") or bpy.data.objects.get("HumanBody_Base")
    sem_key = "phase4_2_contact_states_json" if is_p42 else "phase3c1_contact_states_json"
    sem = json.loads(scene.get(sem_key, "{}"))

    # Also build foot vertex masks on body
    v_rest = np.array([[v.co.x, v.co.y, v.co.z] for v in body.data.vertices], dtype=np.float64)
    fL_idx = np.flatnonzero((v_rest[:, 0] > 0.04) & (v_rest[:, 2] <= 0.085))
    fR_idx = np.flatnonzero((v_rest[:, 0] < -0.04) & (v_rest[:, 2] <= 0.085))

    rows: list[dict[str, Any]] = []
    mw = np.array(body.matrix_world, dtype=np.float64)
    for f in range(150):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        be = body.evaluated_get(deps)
        coords = np.empty((len(be.data.vertices), 3), dtype=np.float64)
        be.data.vertices.foreach_get("co", coords.ravel())
        cw = (mw[:3, :3] @ coords.T).T + mw[:3, 3]

        row: dict[str, Any] = {"f": f, "torso_loc": [round(float(x), 5) for x in ctrl.pose.bones["torso"].matrix.translation]}
        for s, fidx in (("L", fL_idx), ("R", fR_idx)):
            ank = exp.pose.bones[f"DEF-foot.{s}"].head
            ball = exp.pose.bones[f"DEF-toe.{s}"].head
            toe_tip = exp.pose.bones[f"DEF-toe.{s}"].tail
            foot_dir = (ball - ank).normalized()
            pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-foot_dir.z)))))  # + = heel raised relative to ball? Wait check sign!
            foot_z_min = float(cw[fidx, 2].min()) if fidx.size else float(min(ank.z, ball.z, toe_tip.z))
            row[s] = {
                "ank": [round(float(ank.x), 5), round(float(ank.y), 5), round(float(ank.z), 5)],
                "ball": [round(float(ball.x), 5), round(float(ball.y), 5), round(float(ball.z), 5)],
                "toe": [round(float(toe_tip.x), 5), round(float(toe_tip.y), 5), round(float(toe_tip.z), 5)],
                "foot_ik_loc": [round(float(x), 5) for x in ctrl.pose.bones[f"foot_ik.{s}"].location],
                "heel_ik_x_deg": round(math.degrees(ctrl.pose.bones[f"foot_heel_ik.{s}"].rotation_euler.x), 2),
                "min_mesh_z_mm": round(foot_z_min * 1000.0, 3),
                "heel_minus_ball_z_mm": round((float(ank.z) - float(ball.z)) * 1000.0, 2),
            }
        rows.append(row)
    return rows, sem


def _probe_tripataka_spike() -> dict[str, Any]:
    bpy.ops.wm.open_mainfile(filepath=str(P3C1_DIR / "phase3c1_dancer.blend"))
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    body = bpy.data.objects["HumanBody_Production"]
    hand_axes = _compute_hand_rest_axes(ctrl)
    _reset_rig(ctrl)
    for s, sx in (("L", 1.0), ("R", -1.0)):
        _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.78 * sx, -0.42, -0.45)))
        bpy.context.view_layer.update()
        _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.55 * sx, -0.80, 0.22)), twist_deg=-25.0 * sx)
        bpy.context.view_layer.update()
        _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-42.0)
        for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
            _curl_finger(ctrl, fn, s, (0.0, 0.0, 0.0), splay_deg=0.0)
        _curl_finger(ctrl, "thumb", s, (30.0, 16.0, 8.0), splay_deg=-6.0)
        _curl_finger(ctrl, "f_ring", s, (78.0, 82.0, 48.0), splay_deg=0.0)
    bpy.context.view_layer.update()

    n_verts = len(body.data.vertices)
    rest = np.empty((n_verts, 3), dtype=np.float64)
    body.data.vertices.foreach_get("co", rest.ravel())
    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
    rlens = np.linalg.norm(rest[eidx[:, 1]] - rest[eidx[:, 0]], axis=1)
    deps = bpy.context.evaluated_depsgraph_get()
    be = body.evaluated_get(deps)
    def_c = np.empty((n_verts, 3), dtype=np.float64)
    be.data.vertices.foreach_get("co", def_c.ravel())
    clens = np.linalg.norm(def_c[eidx[:, 1]] - def_c[eidx[:, 0]], axis=1)
    ratios = clens / np.maximum(rlens, 1e-8)

    rmid = 0.5 * (rest[eidx[:, 0]] + rest[eidx[:, 1]])
    handL = np.flatnonzero(rmid[:, 0] >= 0.42)
    top_e = handL[np.argsort(-ratios[handL])[:8]]
    vg_names = {g.index: g.name for g in body.vertex_groups}
    out_edges = []
    for ei in top_e:
        v0, v1 = int(eidx[ei, 0]), int(eidx[ei, 1])
        w0 = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[v0].groups if g.weight > 0.01}
        w1 = {vg_names[g.group]: round(g.weight, 3) for g in body.data.vertices[v1].groups if g.weight > 0.01}
        out_edges.append({
            "edge_idx": int(ei),
            "ratio": round(float(ratios[ei]), 4),
            "rest0": np.round(rest[v0], 4).tolist(),
            "rest1": np.round(rest[v1], 4).tolist(),
            "w0": w0,
            "w1": w1,
        })
    return {"top_hand_edges_U10": out_edges}


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_FT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Kudithu Mettu detailed f15..f29 + full 150-frame skate comparison
    mocap_kud = json.loads((MOCAP_DIR / "02_kudithu_mettu.json").read_text(encoding="utf-8"))["frames"]
    p42_kud, p42_sem = _sample_clip_feet(EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", True)
    p3c1_kud, p3c1_sem = _sample_clip_feet(P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", False)

    # Render close-up feet on p3c1_retarget_02 at f18, f21, f22, f23, f26, f40
    _setup_lighting(bpy.context.scene)
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.hide_render = True
    exp_k = bpy.data.objects["Nritya_Export_Skeleton"]
    foot_renders: dict[int, str] = {}
    for fi in (18, 21, 22, 23, 26, 40):
        bpy.context.scene.frame_set(fi)
        bpy.context.view_layer.update()
        mid = 0.5 * (exp_k.pose.bones["DEF-foot.L"].head + exp_k.pose.bones["DEF-foot.R"].head)
        outp = TMP_FT_DIR / f"p3c1_02_kudithu_f{fi:03d}_feet.png"
        _render_foot_cam(bpy.context.scene, f"Cam_ft_{fi}", Vector((mid.x, mid.y - 0.05, 0.14)), outp)
        foot_renders[fi] = str(outp.relative_to(ROOT))

    # Build side-by-side frame timeline f15..f28 for 02_kudithu_mettu
    f15_28: list[dict[str, Any]] = []
    for f in range(15, 29):
        def _delta_xy(rows: list[dict[str, Any]], idx: int, side: str, key: str) -> float:
            if idx == 0:
                return 0.0
            a = rows[idx - 1][side][key]
            b = rows[idx][side][key]
            return round(math.hypot(b[0] - a[0], b[1] - a[1]) * 1000.0, 3)

        m0 = mocap_kud[max(0, f - 1)]
        m1 = mocap_kud[f]
        m_toeL_dxy = round(math.hypot(m1["body_points_local_m"][31][0] - m0["body_points_local_m"][31][0], m1["body_points_local_m"][31][1] - m0["body_points_local_m"][31][1]) * 1000.0, 2) if f > 0 else 0.0
        m_ankL_dxy = round(math.hypot(m1["body_points_local_m"][27][0] - m0["body_points_local_m"][27][0], m1["body_points_local_m"][27][1] - m0["body_points_local_m"][27][1]) * 1000.0, 2) if f > 0 else 0.0
        f15_28.append({
            "f": f,
            "sem_L": p3c1_sem.get("L", [""] * 150)[f],
            "sem_R": p3c1_sem.get("R", [""] * 150)[f],
            "mocap_planted_L": bool((m1.get("foot_contact") or {}).get("left_planted")),
            "mocap_h_L_m": round(float((m1.get("foot_contact") or {}).get("left_height_m", 0.0)), 5),
            "mocap_ankL_dxy_mm": m_ankL_dxy,
            "mocap_toeL_dxy_mm": m_toeL_dxy,
            "p42_ankL_dxy_mm": _delta_xy(p42_kud, f, "L", "ank"),
            "p42_ballL_dxy_mm": _delta_xy(p42_kud, f, "L", "ball"),
            "p3c1_ankL_dxy_mm": _delta_xy(p3c1_kud, f, "L", "ank"),
            "p3c1_ballL_dxy_mm": _delta_xy(p3c1_kud, f, "L", "ball"),
            "p3c1_heel_ik_L_deg": p3c1_kud[f]["L"]["heel_ik_x_deg"],
            "p3c1_L_z_mm": p3c1_kud[f]["L"]["min_mesh_z_mm"],
            "p3c1_L_heel_minus_ball_z_mm": p3c1_kud[f]["L"]["heel_minus_ball_z_mm"],
            "p42_ankL_xyz": p42_kud[f]["L"]["ank"],
            "p3c1_ankL_xyz": p3c1_kud[f]["L"]["ank"],
            "p3c1_ballL_xyz": p3c1_kud[f]["L"]["ball"],
        })

    # 2. All-4-clip independent skate & floor contact audit comparing ankle vs ball vs toe
    anchored = {"FULL_PLANTED", "BALL_CONTACT", "HEEL_CONTACT"}
    clip_foot_audit: dict[str, Any] = {}
    for cid, _, p3c1_b, moc_j in CLIPS:
        rows, sem = (p3c1_kud, p3c1_sem) if cid == "02_kudithu_mettu" else _sample_clip_feet(p3c1_b, False)
        mf = json.loads(moc_j.read_text(encoding="utf-8"))["frames"]
        max_ank_planted = 0.0
        max_ball_planted = 0.0
        max_ank_ball_sem = 0.0
        max_ball_ball_sem = 0.0
        max_trans_ball = 0.0
        worst_ev = {}
        min_z = 999.0
        for f in range(1, 150):
            for s in ("L", "R"):
                min_z = min(min_z, rows[f][s]["min_mesh_z_mm"])
                st = sem.get(s, ["FULL_PLANTED"] * 150)[f]
                st_prev = sem.get(s, ["FULL_PLANTED"] * 150)[f - 1]
                d_ank = math.hypot(rows[f][s]["ank"][0] - rows[f - 1][s]["ank"][0], rows[f][s]["ank"][1] - rows[f - 1][s]["ank"][1]) * 1000.0
                d_ball = math.hypot(rows[f][s]["ball"][0] - rows[f - 1][s]["ball"][0], rows[f][s]["ball"][1] - rows[f - 1][s]["ball"][1]) * 1000.0
                if st in anchored and st_prev in anchored:
                    max_ank_planted = max(max_ank_planted, d_ank)
                    max_ball_planted = max(max_ball_planted, d_ball)
                    if st == "BALL_CONTACT" or st_prev == "BALL_CONTACT":
                        max_ank_ball_sem = max(max_ank_ball_sem, d_ank)
                        max_ball_ball_sem = max(max_ball_ball_sem, d_ball)
                    if d_ball > worst_ev.get("d_ball", -1.0):
                        worst_ev = {"f": f, "side": s, "st_prev": st_prev, "st": st, "d_ank_mm": round(d_ank, 2), "d_ball_mm": round(d_ball, 2)}
                else:
                    if min(rows[f][s]["min_mesh_z_mm"], rows[f - 1][s]["min_mesh_z_mm"]) < 15.0:
                        max_trans_ball = max(max_trans_ball, d_ball)
        clip_foot_audit[cid] = {
            "min_mesh_z_mm": round(min_z, 3),
            "max_ankle_dxy_anchored_mm": round(max_ank_planted, 3),
            "max_ball_dxy_anchored_mm": round(max_ball_planted, 3),
            "max_ankle_dxy_ball_contact_mm": round(max_ank_ball_sem, 3),
            "max_ball_dxy_ball_contact_mm": round(max_ball_ball_sem, 3),
            "max_ball_dxy_low_transition_mm": round(max_trans_ball, 3),
            "worst_anchored_ball_event": worst_ev,
        }

    # 3. Also diagnose exact U10 Tripataka ring-finger spike vertices/weights
    tripataka_spike = _probe_tripataka_spike()

    report = {
        "schema_version": "1.0",
        "phase": "Phase 3C.2 Part C Foot Contact Audit + U10 Tripataka Spike Forensics",
        "kudithu_f15_to_f28": f15_28,
        "clip_foot_summary": clip_foot_audit,
        "foot_renders": foot_renders,
        "tripataka_spike_forensics": tripataka_spike,
    }
    out_json = P3C2_DIR / "phase3c2_foot_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== KUDITHU f18..f27 AUDIT ===")
    for row in f15_28:
        if 18 <= row["f"] <= 27:
            print(
                f"  f{row['f']:02d} semL={row['sem_L']:12s} m_pl={row['mocap_planted_L']} "
                f"m_ank={row['mocap_ankL_dxy_mm']:5.1f} m_toe={row['mocap_toeL_dxy_mm']:5.1f} | "
                f"p42_ank={row['p42_ankL_dxy_mm']:5.2f} p42_ball={row['p42_ballL_dxy_mm']:5.2f} | "
                f"p3c1_ank={row['p3c1_ankL_dxy_mm']:5.2f} p3c1_ball={row['p3c1_ballL_dxy_mm']:5.2f} "
                f"heel_deg={row['p3c1_heel_ik_L_deg']:5.2f} z={row['p3c1_L_z_mm']:.2f}"
            )
    print("=== CLIP FOOT SUMMARY ===")
    print(json.dumps(clip_foot_audit, indent=2))
    print("=== TRIPATAKA SPIKE TOP EDGES ===")
    for e in tripataka_spike["top_hand_edges_U10"][:5]:
        print(" ", e)


if __name__ == "__main__":
    main()


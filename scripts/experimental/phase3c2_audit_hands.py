"""Phase 3C.2 Part B — Independent Hand, Finger, Wrist & Bharatanatyam Mudra Audit.

Evaluates Pataka (U09), Tripataka (U10), and real clip hand poses (`02_kudithu f143, f148`,
`01_nattadavu f122, f144`, `02_kudithu f131`, `04_srija f125`) across BOTH `phase3c1` and
untouched `phase4_2` baselines. Audits L/R symmetry, thumb-index webbing, finger-palm contact,
wrist flexion/twist, bimanual gap vs penetration, classifies every defect into Part B's
5 categories, and renders close-up views of L hand, R hand, and bimanual interactions.

Usage:
    D:\\blender\\blender.exe -b --factory-startup --python-exit-code 1 -P "scripts/experimental/phase3c2_audit_hands.py"
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "data" / "blender" / "experimental"
P3C1_DIR = EXP_DIR / "phase3c1"
P3C2_DIR = EXP_DIR / "phase3c2"
TMP_HD_DIR = ROOT / "data" / "tmp" / "experimental" / "phase3c2" / "hand_audit"


def _get_pose_specs(ctrl: bpy.types.Object, exp: bpy.types.Object, hand_axes: Any) -> dict[str, Any]:
    # Reuse canonical Phase 3 pose builders cleanly without modifying phase3_pose_tests.py
    from phase3_pose_tests import _aim_fk, _curl_finger, _rotate_hand_anatomical

    def u09_pataka():
        for s, sx in (("L", 1.0), ("R", -1.0)):
            _aim_fk(ctrl, f"upper_arm_fk.{s}", Vector((0.78 * sx, -0.42, -0.45)))
            bpy.context.view_layer.update()
            _aim_fk(ctrl, f"forearm_fk.{s}", Vector((0.55 * sx, -0.80, 0.22)), twist_deg=-25.0 * sx)
            bpy.context.view_layer.update()
            _rotate_hand_anatomical(ctrl, hand_axes, s, pitch_deg=-42.0)
            for fn in ("f_index", "f_middle", "f_ring", "f_pinky"):
                _curl_finger(ctrl, fn, s, (0.0, 0.0, 0.0), splay_deg=0.0)
            _curl_finger(ctrl, "thumb", s, (30.0, 16.0, 8.0), splay_deg=-6.0)

    def u10_tripataka():
        u09_pataka()
        for s in ("L", "R"):
            _curl_finger(ctrl, "f_ring", s, (78.0, 82.0, 48.0), splay_deg=0.0)

    return {"U09_pataka": u09_pataka, "U10_tripataka": u10_tripataka}


def _setup_scene_lighting(scene: bpy.types.Scene) -> None:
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
    scene.render.resolution_y = 768
    scene.render.image_settings.file_format = "PNG"
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.14, 0.15, 0.18, 1.0)
            bg.inputs[1].default_value = 0.85
    if "P3C2_HandKey" not in bpy.data.objects:
        ld = bpy.data.lights.new("P3C2_HandKey", type="AREA")
        ld.energy = 180.0
        ld.size = 1.4
        lo = bpy.data.objects.new("P3C2_HandKey", ld)
        scene.collection.objects.link(lo)
        lo.location = (0.0, -1.6, 1.45)
        lo.rotation_euler = (Vector((0.0, 0.0, 1.15)) - lo.location).to_track_quat("-Z", "Y").to_euler()


def _render_cam(scene: bpy.types.Scene, name: str, loc: Vector, tgt: Vector, up_vec: Vector, lens: float, outp: Path) -> None:
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    co = bpy.data.objects.new(name, cd)
    scene.collection.objects.link(co)
    co.location = loc
    rot = (tgt - loc).to_track_quat("-Z", "Y").to_matrix()
    # Respect world Z up gently unless viewing directly along world Z
    forward = (tgt - loc).normalized()
    right = forward.cross(up_vec)
    if right.length > 1e-4:
        right.normalize()
        up = right.cross(forward).normalized()
        m = Matrix((right, up, -forward)).transposed()
        co.rotation_euler = m.to_euler()
    else:
        co.rotation_euler = rot.to_euler()
    scene.camera = co
    scene.render.filepath = str(outp)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(co, do_unlink=True)
    bpy.data.cameras.remove(cd, do_unlink=True)


def _eval_hand_metrics(
    label: str,
    ctrl: bpy.types.Object,
    exp: bpy.types.Object,
    body: bpy.types.Object,
    rest_coords: np.ndarray,
    fv: list[set[int]],
    is_L_hand: list[bool],
    is_R_hand: list[bool],
    v_L_mask: np.ndarray,
    v_R_mask: np.ndarray,
    thumb_web_edge_idx: np.ndarray,
    rest_lens: np.ndarray,
    eidx: np.ndarray,
    render_mode: str = "none",
    render_tag: str = "",
) -> dict[str, Any]:
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eb = body.evaluated_get(deps)
    bm = bmesh.new()
    bm.from_mesh(eb.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw = body.matrix_world
    def_w = np.array([list(mw @ v.co) for v in bm.verts], dtype=np.float64)
    fc = [mw @ f.calc_center_median() for f in bm.faces]
    mw3 = mw.to_3x3()
    fnm = [(mw3 @ f.normal).normalized() for f in bm.faces]
    # Note: BVH in world coords via transformed bmesh
    bm.transform(mw)
    bvh = BVHTree.FromBMesh(bm)
    pairs = bvh.overlap(bvh)

    counts = {
        "L_self": {"acceptable_prox_lt_0_30mm": 0, "minor_pen_0_30_to_1_49mm": 0, "visible_int_ge_1_50mm": 0, "max_pen_mm": 0.0},
        "R_self": {"acceptable_prox_lt_0_30mm": 0, "minor_pen_0_30_to_1_49mm": 0, "visible_int_ge_1_50mm": 0, "max_pen_mm": 0.0},
        "bimanual_LR": {"acceptable_prox_lt_0_30mm": 0, "minor_pen_0_30_to_1_49mm": 0, "visible_int_ge_1_50mm": 0, "max_pen_mm": 0.0},
    }
    seen: set[tuple[int, int]] = set()
    for f0, f1 in pairs:
        if f0 >= f1 or (fv[f0] & fv[f1]):
            continue
        pair = (f0, f1)
        if pair in seen:
            continue
        seen.add(pair)
        l0, l1 = is_L_hand[f0], is_L_hand[f1]
        r0, r1 = is_R_hand[f0], is_R_hand[f1]
        if l0 and l1:
            bucket = "L_self"
        elif r0 and r1:
            bucket = "R_self"
        elif (l0 and r1) or (r0 and l1):
            bucket = "bimanual_LR"
        else:
            continue

        fa = bm.faces[f0]
        fb = bm.faces[f1]
        d0 = min(float((v.co - fa.calc_center_median()).dot(-fa.normal)) for v in fb.verts)
        d1 = min(float((v.co - fb.calc_center_median()).dot(-fb.normal)) for v in fa.verts)
        pen_mm = max(d0, d1, 0.0) * 1000.0
        counts[bucket]["max_pen_mm"] = round(max(counts[bucket]["max_pen_mm"], pen_mm), 3)
        if pen_mm >= 1.50:
            counts[bucket]["visible_int_ge_1_50mm"] += 1
        elif pen_mm >= 0.30:
            counts[bucket]["minor_pen_0_30_to_1_49mm"] += 1
        else:
            counts[bucket]["acceptable_prox_lt_0_30mm"] += 1

    bm.free()

    # Bimanual min vertex separation distance (mm)
    pts_L = def_w[v_L_mask]
    pts_R = def_w[v_R_mask]
    dmat = np.linalg.norm(pts_L[:, None, :] - pts_R[None, :, :], axis=2)
    bimanual_min_dist_mm = round(float(dmat.min()) * 1000.0, 2)

    # Kinematics: wrist euler, finger eulers, thumb-index web stretch & tip separation
    wrist_info: dict[str, Any] = {}
    finger_angles: dict[str, dict[str, list[float]]] = {"L": {}, "R": {}}
    web_stretch: dict[str, float] = {}
    thumb_index_tip_mm: dict[str, float] = {}

    for s in ("L", "R"):
        pb_h = ctrl.pose.bones[f"hand_fk.{s}"]
        wrist_info[s] = [round(math.degrees(x), 2) for x in pb_h.matrix_basis.to_euler("XYZ")]
        # Also world palm forward & palm normal
        wr_p = exp.pose.bones[f"DEF-hand.{s}"].head.copy()
        mid_p = exp.pose.bones[f"DEF-hand.{s}"].tail.copy()
        # Local wrist bend relative to DEF-forearm.{s}.001
        fa_axis = (exp.pose.bones[f"DEF-hand.{s}"].head - exp.pose.bones[f"DEF-forearm.{s}.001"].head).normalized()
        hd_axis = (mid_p - wr_p).normalized()
        bend_deg = math.degrees(fa_axis.angle(hd_axis, 0.0))
        wrist_info[f"{s}_forearm_to_palm_bend_deg"] = round(bend_deg, 2)

        for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            if fn == "thumb":
                finger_angles[s][fn] = [
                    round(math.degrees(ctrl.pose.bones[f"thumb.{seg}.{s}"].rotation_euler.x), 1)
                    for seg in ("01", "02", "03")
                ] + [round(math.degrees(ctrl.pose.bones[f"thumb.01.{s}"].rotation_euler.z), 1)]
            else:
                finger_angles[s][fn] = [
                    round(math.degrees(ctrl.pose.bones[f"{fn}.{seg}.{s}"].rotation_euler.x), 1)
                    for seg in ("01", "02", "03")
                ] + [round(math.degrees(ctrl.pose.bones[f"{fn}.01.{s}"].rotation_euler.z), 1)]

        t_tip = exp.pose.bones[f"DEF-thumb.03.{s}"].tail
        i_tip = exp.pose.bones[f"DEF-f_index.03.{s}"].tail
        thumb_index_tip_mm[s] = round(float((t_tip - i_tip).length) * 1000.0, 2)

    cur_web_len = np.linalg.norm(def_w[eidx[thumb_web_edge_idx, 1]] - def_w[eidx[thumb_web_edge_idx, 0]], axis=1)
    web_ratios = cur_web_len / np.maximum(rest_lens[thumb_web_edge_idx], 1e-8)
    web_stretch = {"max": round(float(web_ratios.max()), 3), "min_comp": round(float(web_ratios.min()), 3)}

    # L/R symmetry on finger curls & wrist bend
    max_finger_asym_deg = 0.0
    for fn in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
        for j in range(3):
            max_finger_asym_deg = max(max_finger_asym_deg, abs(finger_angles["L"][fn][j] - finger_angles["R"][fn][j]))

    renders: dict[str, str] = {}
    scene = bpy.context.scene
    if render_mode in {"per_hand", "both"}:
        for s, sx in (("L", 1.0), ("R", -1.0)):
            wr = exp.pose.bones[f"DEF-hand.{s}"].head
            mid = exp.pose.bones[f"DEF-f_middle.01.{s}"].head
            idx = exp.pose.bones[f"DEF-f_index.01.{s}"].head
            pnk = exp.pose.bones[f"DEF-f_pinky.01.{s}"].head
            fwd = (mid - wr).normalized()
            lat = ((idx - pnk) - fwd * (idx - pnk).dot(fwd)).normalized()
            palm_n = fwd.cross(lat).normalized()
            if s == "R":
                palm_n = -palm_n
            # Look squarely onto the palmar aspect and slightly oblique
            tgt = mid + fwd * 0.035
            cam_loc = tgt + palm_n * 0.34 - Vector((0.0, 0.14, 0.0))
            out_p = TMP_HD_DIR / f"{render_tag}_hand_{s}.png"
            _render_cam(scene, f"Cam_{render_tag}_{s}", cam_loc, tgt, Vector((0.0, 0.0, 1.0)), 65.0, out_p)
            renders[f"hand_{s}"] = str(out_p.relative_to(ROOT))

    if render_mode in {"bimanual", "both"}:
        hL = exp.pose.bones["DEF-f_middle.01.L"].head
        hR = exp.pose.bones["DEF-f_middle.01.R"].head
        tgt = 0.5 * (hL + hR)
        out_b1 = TMP_HD_DIR / f"{render_tag}_bimanual_front.png"
        out_b2 = TMP_HD_DIR / f"{render_tag}_bimanual_top_oblique.png"
        _render_cam(scene, f"Cam_{render_tag}_bf", tgt + Vector((0.0, -0.42, 0.02)), tgt, Vector((0.0, 0.0, 1.0)), 65.0, out_b1)
        _render_cam(scene, f"Cam_{render_tag}_bt", tgt + Vector((0.26, -0.26, 0.24)), tgt, Vector((0.0, 0.0, 1.0)), 65.0, out_b2)
        renders["bimanual_front"] = str(out_b1.relative_to(ROOT))
        renders["bimanual_top_oblique"] = str(out_b2.relative_to(ROOT))

    # Strict 5-bucket classification label
    vis_tot = counts["L_self"]["visible_int_ge_1_50mm"] + counts["R_self"]["visible_int_ge_1_50mm"] + counts["bimanual_LR"]["visible_int_ge_1_50mm"]
    min_tot = counts["L_self"]["minor_pen_0_30_to_1_49mm"] + counts["R_self"]["minor_pen_0_30_to_1_49mm"] + counts["bimanual_LR"]["minor_pen_0_30_to_1_49mm"]
    if vis_tot > 0:
        classification = "Visible intersection"
    elif min_tot > 0:
        classification = "Minor penetration"
    elif bimanual_min_dist_mm < 2.0 and render_mode == "bimanual":
        classification = "Correct contact"
    else:
        classification = "Acceptable proximity"

    return {
        "label": label,
        "classification": classification,
        "bimanual_min_dist_mm": bimanual_min_dist_mm,
        "thumb_index_tip_mm": thumb_index_tip_mm,
        "thumb_web_stretch": web_stretch,
        "max_finger_asym_deg": round(max_finger_asym_deg, 2),
        "wrist": wrist_info,
        "finger_angles_deg": finger_angles,
        "overlap_counts": counts,
        "renders": renders,
    }


def _prep_masks(body: bpy.types.Object) -> tuple[np.ndarray, list[set[int]], list[bool], list[bool], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_verts = len(body.data.vertices)
    rest = np.empty((n_verts, 3), dtype=np.float64)
    body.data.vertices.foreach_get("co", rest.ravel())
    fv = [set(p.vertices) for p in body.data.polygons]
    is_L = [p.center.x >= 0.35 for p in body.data.polygons]
    is_R = [p.center.x <= -0.35 for p in body.data.polygons]
    vL = np.flatnonzero(rest[:, 0] >= 0.35)
    vR = np.flatnonzero(rest[:, 0] <= -0.35)
    eidx = np.array([[e.vertices[0], e.vertices[1]] for e in body.data.edges], dtype=np.int64)
    rlens = np.linalg.norm(rest[eidx[:, 1]] - rest[eidx[:, 0]], axis=1)
    rmid = 0.5 * (rest[eidx[:, 0]] + rest[eidx[:, 1]])
    # Thumb-index web box (left + right symmetric) around wrist+0.03..0.09
    web_e = np.flatnonzero((np.abs(rmid[:, 0]) >= 0.42) & (np.abs(rmid[:, 0]) <= 0.52) & (rmid[:, 1] <= -0.02))
    return rest, fv, is_L, is_R, vL, vR, web_e, rlens, eidx


def main() -> None:
    P3C2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_HD_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"schema_version": "1.0", "phase": "Phase 3C.2 Part B — Independent Hand & Mudra Audit", "poses": []}

    # 1. Static U09 Pataka & U10 Tripataka
    bpy.ops.wm.open_mainfile(filepath=str(P3C1_DIR / "phase3c1_dancer.blend"))
    scene = bpy.context.scene
    _setup_scene_lighting(scene)
    ctrl = bpy.data.objects["Nritya_Control_Rig"]
    exp = bpy.data.objects["Nritya_Export_Skeleton"]
    body = bpy.data.objects["HumanBody_Production"]
    for o in (ctrl, exp):
        o.hide_render = True
    hand_axes = _compute_hand_rest_axes(ctrl)
    masks = _prep_masks(body)
    pose_fns = _get_pose_specs(ctrl, exp, hand_axes)

    for pid, fn in pose_fns.items():
        _reset_rig(ctrl)
        fn()
        out["poses"].append(_eval_hand_metrics(f"p3c1_{pid}", ctrl, exp, body, *masks, render_mode="per_hand", render_tag=f"p3c1_{pid}"))

    # 2. Clip keyframes: Phase 3C.1 vs Phase 4.2 Anjali/Clap & Nattadavu hands
    clip_checks = [
        ("p3c1_02_kudithu_f143", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", 143, "bimanual"),
        ("p3c1_02_kudithu_f146", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", 146, "none"),
        ("p3c1_02_kudithu_f148", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", 148, "both"),
        ("p42_02_kudithu_f148", EXP_DIR / "phase4_2_retarget_02_kudithu_mettu.blend", 148, "none"),
        ("p3c1_01_nattadavu_f122", P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend", 122, "per_hand"),
        ("p3c1_01_nattadavu_f144", P3C1_DIR / "phase3c1_retarget_01_nattadavu_araimandi.blend", 144, "per_hand"),
        ("p3c1_02_kudithu_f131", P3C1_DIR / "phase3c1_retarget_02_kudithu_mettu.blend", 131, "none"),
        ("p3c1_04_srija_f125", P3C1_DIR / "phase3c1_retarget_04_srija_jathi_sequence.blend", 125, "bimanual"),
    ]
    cur_blend = None
    for tag, bpath, fidx, rmode in clip_checks:
        if cur_blend != bpath:
            bpy.ops.wm.open_mainfile(filepath=str(bpath))
            cur_blend = bpath
            scene = bpy.context.scene
            _setup_scene_lighting(scene)
            ctrl = next((o for o in bpy.data.objects if o.type == "ARMATURE" and "hand_fk.L" in o.pose.bones), None)
            exp = bpy.data.objects.get("Nritya_Export_Skeleton") or ctrl
            body = bpy.data.objects.get("HumanBody_Production") or bpy.data.objects.get("HumanBody_Base")
            if body is None or ctrl is None or exp is None:
                continue
            for o in bpy.data.objects:
                if o.type == "ARMATURE":
                    o.hide_render = True
            masks = _prep_masks(body)
        scene.frame_set(fidx)
        res = _eval_hand_metrics(tag, ctrl, exp, body, *masks, render_mode=rmode, render_tag=tag)
        out["poses"].append(res)

    out_path = P3C2_DIR / "phase3c2_hand_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for p in out["poses"]:
        ov = p["overlap_counts"]
        print(
            f"[HAND AUDIT] {p['label']}: class={p['classification']} "
            f"L_vis={ov['L_self']['visible_int_ge_1_50mm']} R_vis={ov['R_self']['visible_int_ge_1_50mm']} "
            f"LR_vis={ov['bimanual_LR']['visible_int_ge_1_50mm']} minLR={p['bimanual_min_dist_mm']}mm "
            f"tipTI={p['thumb_index_tip_mm']} asym={p['max_finger_asym_deg']}deg "
            f"wrist_bend=(L:{p['wrist']['L_forearm_to_palm_bend_deg']},R:{p['wrist']['R_forearm_to_palm_bend_deg']})"
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

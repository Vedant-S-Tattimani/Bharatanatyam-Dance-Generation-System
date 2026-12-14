"""Canonical Pose-Space Deformation (PSD) Evaluator for Nritya Phase 3C.2.

Reuses the verified deterministic `DEF-spine.003` -> `DEF-upper_arm.{L,R}` angular
calibration (`0.0` in neutral A-pose up to `1.00` at `U04 140 deg` and `1.10` at
`160 deg / Srija f086` overhead), identical across Blender depsgraph, baked glTF
morphTarget tracks, and Three.js `0.160.1`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy


def _smooth01(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def compute_axilla_psd_weights(exp_rig: bpy.types.Object) -> dict[str, float]:
    pb_sp3 = exp_rig.pose.bones["DEF-spine.003"]
    sp3_inv = pb_sp3.matrix.inverted()
    weights: dict[str, float] = {}

    for s, sx in (("L", 1.0), ("R", -1.0)):
        pb_ua = exp_rig.pose.bones[f"DEF-upper_arm.{s}"]
        pb_ua1 = exp_rig.pose.bones[f"DEF-upper_arm.{s}.001"]
        el_local = (sp3_inv @ pb_ua1.tail) - (sp3_inv @ pb_ua.head)
        if el_local.length < 1e-6:
            weights[f"PSD_Axilla_Abduct_{s}"] = 0.0
            weights[f"PSD_Axilla_Adduct_{s}"] = 0.0
            continue
        d = el_local.normalized()

        dy = float(d.y)
        if dy <= -0.573:
            w_abd = 0.0
        elif dy <= 0.759:
            w_abd = _smooth01((dy + 0.573) / (0.759 + 0.573))
        else:
            w_abd = min(1.10, 1.0 + 0.10 * ((dy - 0.759) / max(1e-4, 0.94 - 0.759)))

        dz = float(d.z)
        med = max(0.0, 0.25 - float(d.x) * sx)
        ant_gate = _smooth01((dz - 0.28) / 0.36) * _smooth01(med / 0.32) * (1.0 - _smooth01((dy - 0.10) / 0.35))
        weights[f"PSD_Axilla_Abduct_{s}"] = round(float(w_abd), 5)
        weights[f"PSD_Axilla_Adduct_{s}"] = round(float(ant_gate), 5)

    return weights


def apply_axilla_psd_keys(body_obj: bpy.types.Object, exp_rig: bpy.types.Object) -> dict[str, float]:
    vals = compute_axilla_psd_weights(exp_rig)
    sk = body_obj.data.shape_keys
    if sk is not None:
        for kname, wval in vals.items():
            if kname in sk.key_blocks:
                sk.key_blocks[kname].value = float(wval)
    return vals


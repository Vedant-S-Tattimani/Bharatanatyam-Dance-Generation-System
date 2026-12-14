"""Canonical Pose-Space Deformation (PSD) Evaluator for Nritya Phase 3C.1.

Computes deterministic [0.0, 1.25] Shape Key activation weights strictly from
`Nritya_Export_Skeleton` (`DEF-spine.003`, `DEF-upper_arm.{L,R}`, `DEF-upper_arm.{L,R}.001`)
bone transforms so Blender evaluation, baked glTF morphTarget animations, and
Three.js runtime pose evaluation produce identical deformation cleanly.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from mathutils import Vector

if TYPE_CHECKING:
    import bpy


def _smooth01(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def compute_axilla_psd_weights(exp_rig: bpy.types.Object) -> dict[str, float]:
    """Return exact normalized PSD weights `PSD_Axilla_Abduct_{L,R}` & `PSD_Axilla_Adduct_{L,R}`.

    Calibration frames match `DEF-spine.003` bone-local humeral vector `(dx, dy, dz)`:
      - `dy` in `DEF-spine.003` local space runs inferior (-1) -> superior (+1) along spine.
        * Neutral A-pose (`42.5 deg`): dy = -0.735 -> Abduct = 0.0
        * `U02` (`90 deg`):  dy = -0.003 -> smooth ramp start (~65 deg / dy = -0.42 -> ~0.35 at 90 deg)
        * `U04` (`140 deg`): dy = +0.759 -> Abduct = 1.00
        * Overhead (`153-165 deg`, `srija f086`): dy = +0.895 -> Abduct = 1.12 (clamped <= 1.15)
      - Cross-chest adduction (`02_kudithu f148` anterior axillary crease):
        measured by anterior reach `+dz` & medial sweep `-dx*sx` below shoulder height (`dy < 0.15`).
    """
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

        # Abduction key: starts gently above 55 deg (dy >= -0.573), reaches 1.0 cleanly at U04 (dy = +0.759),
        # with mild linear extension up to 1.12 for overhead Srija f086 (dy >= +0.895).
        dy = float(d.y)
        if dy <= -0.573:
            w_abd = 0.0
        elif dy <= 0.759:
            w_abd = _smooth01((dy + 0.573) / (0.759 + 0.573))
        else:
            w_abd = min(1.12, 1.0 + 0.12 * ((dy - 0.759) / max(1e-4, 0.94 - 0.759)))

        # Anterior adduction / cross-chest crease key: active when arm sweeps anteriorly & medially
        # (`dz > 0.30` and `dx * sx < 0.25` while `dy < 0.25`) -> reaches 1.0 at Kudithu f148 (`dz~0.68, dx*sx~-0.15`)
        dz = float(d.z)
        med = max(0.0, 0.25 - float(d.x) * sx)
        ant_gate = _smooth01((dz - 0.28) / 0.36) * _smooth01(med / 0.32) * (1.0 - _smooth01((dy - 0.10) / 0.35))
        weights[f"PSD_Axilla_Abduct_{s}"] = round(float(w_abd), 5)
        weights[f"PSD_Axilla_Adduct_{s}"] = round(float(ant_gate), 5)

    return weights


def apply_axilla_psd_keys(body_obj: bpy.types.Object, exp_rig: bpy.types.Object) -> dict[str, float]:
    """Compute & write current PSD Shape Key values cleanly onto `body_obj.data.shape_keys`."""
    vals = compute_axilla_psd_weights(exp_rig)
    sk = body_obj.data.shape_keys
    if sk is not None:
        for kname, wval in vals.items():
            if kname in sk.key_blocks:
                sk.key_blocks[kname].value = float(wval)
    return vals


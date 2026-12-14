"""Unit tests for conditional motion refiner and 52-channel ARKit blendshape schema."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.motion.extractor import ARKIT_BLENDSHAPE_NAMES  # noqa: E402
from app.motion.refiner import (  # noqa: E402
    LIMB_BONE_PAIRS,
    ConditionalMotionRefinerNet,
    JointChoreoTransformerNet,
    MotionRefiner,
    compute_beat_phase_curve,
    project_limb_lengths,
)


def test_arkit_blendshape_schema_has_52_unique_channels():
    assert len(ARKIT_BLENDSHAPE_NAMES) == 52
    assert len(set(ARKIT_BLENDSHAPE_NAMES)) == 52
    assert ARKIT_BLENDSHAPE_NAMES[0] == "browDownLeft"
    assert ARKIT_BLENDSHAPE_NAMES[-1] == "tongueOut"


def test_project_limb_lengths_preserves_recorded_bones():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.0, 0.3, size=(10, 33, 3)).astype(np.float32)
    noisy = ref + rng.normal(0.0, 0.04, size=ref.shape).astype(np.float32)
    projected = project_limb_lengths(noisy, ref)
    for a, b in LIMB_BONE_PAIRS:
        len_ref = np.linalg.norm(ref[:, b] - ref[:, a], axis=-1)
        len_proj = np.linalg.norm(projected[:, b] - projected[:, a], axis=-1)
        assert np.allclose(len_ref, len_proj, atol=1e-4)


def test_beat_phase_and_refiner_forward_shape():
    import torch

    times = np.linspace(0.0, 2.0, 60, dtype=np.float32)
    beats = [0.0, 0.5, 1.0, 1.5, 2.0]
    ph = compute_beat_phase_curve(times, beats)
    assert ph.shape == (60,)
    assert float(ph.min()) >= 0.0 and float(ph.max()) <= 1.0

    net = ConditionalMotionRefinerNet(num_adavus=20)
    p = torch.zeros((2, 48, 99), dtype=torch.float32)
    c = torch.zeros((2, 48, 5), dtype=torch.float32)
    a = torch.zeros((2, 48), dtype=torch.long)
    out = net(p, c, a)
    assert tuple(out.shape) == (2, 48, 99)

    jnet = JointChoreoTransformerNet(num_adavus=20)
    h = torch.zeros((2, 48, 126), dtype=torch.float32)
    f = torch.zeros((2, 48, 52), dtype=torch.float32)
    c8 = torch.zeros((2, 48, 8), dtype=torch.float32)
    dp, dh, df = jnet(p, h, f, c8, a)
    assert tuple(dp.shape) == (2, 48, 99)
    assert tuple(dh.shape) == (2, 48, 126)
    assert tuple(df.shape) == (2, 48, 52)


def test_motion_refiner_refine_sequence_end_to_end():
    pt = ROOT / "models" / "motion_refiner.pt"
    meta = ROOT / "models" / "motion_refiner.json"
    if not (pt.is_file() and meta.is_file()):
        return
    refiner = MotionRefiner(pt, meta)
    assert refiner.available
    frames = [
        {
            "t": round(i / 30.0, 4),
            "pose_world": np.zeros((33, 3), dtype=float).tolist(),
            "adavu": "Nattadavu",
            "left_hand_rel": None,
            "right_hand_rel": None,
        }
        for i in range(40)
    ]
    info = refiner.refine_sequence(
        frames=frames,
        boundary_indices=[15, 30],
        beat_times_s=[0.0, 0.5, 1.0, 1.5],
        song_bpm=120.0,
        beat_energies=[0.5, 0.6, 0.8, 0.7],
        sam_times_s=[0.0, 1.5],
        cadence_times_s=[1.5],
    )
    assert info["applied"] is True
    assert info["refined_frames"] == 40
    assert frames[0]["left_hand_rel"] is None
    assert np.allclose(np.asarray(frames[0]["pose_world"])[27:33], 0.0)



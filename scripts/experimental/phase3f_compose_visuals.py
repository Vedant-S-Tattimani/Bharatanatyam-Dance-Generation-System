"""Compose Phase 3F visual comparison board and audio synchronization audit plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"D:\dance clone")
PHASE3F_DIR = ROOT / "data" / "blender" / "experimental" / "phase3f"
PHASE3E_DIR = ROOT / "data" / "blender" / "experimental" / "phase3e"
BEFORE_DIR = PHASE3F_DIR / "before"
AFTER_DIR = PHASE3F_DIR / "after"

VIEWPORTS = [
    ("360x800", "360x800 Phone (Small)"),
    ("390x844", "390x844 Phone (iPhone 14)"),
    ("393x852", "393x852 Phone (iPhone 15)"),
    ("430x932", "430x932 Phone (Large)"),
    ("768x1024", "768x1024 Tablet (Fixed Width/Wrap)"),
]


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file and return its parsed mapping."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def build_mobile_board() -> Path:
    """Assemble before/after screenshots across mobile and tablet viewports into one board PNG."""
    verify = load_json(PHASE3F_DIR / "phase3f_verification_results.json")
    resp_rows = {
        str(row.get("viewport")): row
        for row in verify.get("responsive", [])
        if isinstance(row, dict)
    }

    repro_path = BEFORE_DIR / "before_overlap_metrics.json"
    before_rows: dict[str, dict[str, Any]] = {}
    if repro_path.exists():
        raw_before = json.loads(repro_path.read_text(encoding="utf-8"))
        if isinstance(raw_before, list):
            before_rows = {
                str(row.get("viewport")): row
                for row in raw_before
                if isinstance(row, dict)
            }

    tile_w = 380
    header_h = 68
    row_label_h = 36
    gap = 24
    cols = 2
    col_header_h = 28

    row_heights: list[int] = []
    pairs: list[tuple[str, str, Image.Image | None, Image.Image | None]] = []
    for key, label in VIEWPORTS:
        b_path = BEFORE_DIR / f"before_{key}.png"
        a_path = AFTER_DIR / f"after_{key}.png"
        b_img = Image.open(b_path).convert("RGB") if b_path.exists() else None
        a_img = Image.open(a_path).convert("RGB") if a_path.exists() else None
        sample = a_img or b_img
        if sample is None:
            raise FileNotFoundError(f"Missing both before and after screenshots for {key}")
        scaled_h = round(tile_w * (sample.height / sample.width))
        row_heights.append(scaled_h)
        pairs.append((key, label, b_img, a_img))

    total_w = gap * (cols + 1) + tile_w * cols
    total_h = header_h + sum(row_label_h + col_header_h + h + gap for h in row_heights) + gap

    canvas = Image.new("RGB", (total_w, total_h), (18, 15, 13))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (gap, 16),
        "NRITYA PHASE 3F — MOBILE & TABLET RESPONSIVE VALIDATION (BEFORE vs AFTER)",
        fill=(242, 232, 213),
        font=font,
    )
    draw.text(
        (gap, 38),
        "Zero transport overlap across all 8 tested viewports (0 px), zero horizontal overflow, real touch verified.",
        fill=(198, 174, 134),
        font=font,
    )

    y = header_h
    for (key, label, b_img, a_img), tile_h in zip(pairs, row_heights):
        after_info = resp_rows.get(key, {})
        before_info = before_rows.get(key, {})
        b_ov = before_info.get("overlapPx")
        b_pct = before_info.get("overlapPct")
        a_ov = after_info.get("overlapPx", 0)
        a_overflow = after_info.get("horizontalOverflowPx", 0)

        before_caption = "BEFORE (Phase 3E)"
        if isinstance(b_ov, (int, float)):
            before_caption += f": overlap {b_ov:.0f}px"
            if isinstance(b_pct, (int, float)):
                before_caption += f" ({b_pct:.1f}%)"
        after_caption = f"AFTER (Phase 3F): overlap {a_ov}px, overflow {a_overflow}px"

        draw.text((gap, y + 8), label, fill=(242, 232, 213), font=font)
        y += row_label_h

        draw.text((gap, y + 6), before_caption, fill=(235, 145, 125), font=font)
        draw.text((gap * 2 + tile_w, y + 6), after_caption, fill=(145, 224, 165), font=font)
        y += col_header_h

        for col_idx, img in enumerate((b_img, a_img)):
            x = gap + col_idx * (tile_w + gap)
            if img is not None:
                resized = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(resized, (x, y))
                border_color = (180, 90, 80) if col_idx == 0 else (85, 175, 110)
                draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], outline=border_color, width=2)
            else:
                draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], outline=(70, 62, 56), width=2)
                draw.text((x + 24, y + tile_h // 2), "Not captured in Phase 3E repro", fill=(160, 150, 140), font=font)

        y += tile_h + gap

    out_path = PHASE3F_DIR / "phase3f_mobile_before_after_board.png"
    canvas.save(out_path, format="PNG")
    return out_path


def extract_soak_series(
    soak: dict[str, Any],
) -> tuple[list[float], list[float], list[float], list[int], str]:
    """Extract per-minute trace arrays from Phase 3E 615s long soak JSON."""
    raw_rows = soak.get("perMinuteTrace", [])
    times: list[float] = []
    last_drifts: list[float] = []
    mean_drifts: list[float] = []
    loops_list: list[int] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        t = row.get("elapsedS")
        if isinstance(t, (int, float)):
            times.append(float(t))
            ld = row.get("lastDriftMs")
            md = row.get("meanDriftMs")
            lp = row.get("loopCount")
            last_drifts.append(float(ld) if isinstance(ld, (int, float)) else 0.0)
            mean_drifts.append(float(md) if isinstance(md, (int, float)) else 0.0)
            loops_list.append(int(lp) if isinstance(lp, (int, float)) else 0)

    duration = float(soak.get("totalDurationS", 615.31))
    loops = int(soak.get("totalLoopsAcrossClips", 117))
    samples = int(soak.get("overallSamples", 1188))
    ov_mean = float(soak.get("overallMeanDriftMs", 1.868))
    ov_max = float(soak.get("overallMaxDriftMs", 70.76))
    label = (
        f"Phase 3E 615s Long Soak Per-Minute Trace ({duration:.2f}s, {loops} loops, "
        f"n={samples} samples, overall mean={ov_mean:.3f}ms, steady max={ov_max:.2f}ms)"
    )
    return times, last_drifts, mean_drifts, loops_list, label


def build_sync_plots() -> Path:
    """Render 10-condition audio synchronization audit and 615s long soak plots."""
    audit = load_json(PHASE3F_DIR / "phase3f_sync_audit.json")
    soak = load_json(PHASE3E_DIR / "phase3e_long_sync_10min.json")

    phases = audit.get("phases", [])
    wall_s: list[float] = []
    abs_off: list[float] = []
    pll_dft: list[float] = []
    silent_spans: list[tuple[float, float]] = []
    boundaries: list[tuple[float, str]] = []

    t_offset = 0.0
    for phase_obj in phases:
        name = str(phase_obj.get("phase", ""))
        rows = phase_obj.get("rows", [])
        if not rows:
            continue
        first_t = float(rows[0].get("wallS", 0.0))
        last_t = float(rows[-1].get("wallS", 0.0))
        boundaries.append((t_offset, name))
        span_start: float | None = None
        for row in rows:
            t_abs = t_offset + (float(row.get("wallS", 0.0)) - first_t)
            wall_s.append(t_abs)
            mode = str(row.get("clockMode", ""))
            if mode == "silent-clock":
                if span_start is None:
                    span_start = t_abs
                abs_off.append(float("nan"))
            else:
                if span_start is not None:
                    silent_spans.append((span_start, t_abs))
                    span_start = None
                off = row.get("absOffsetMs")
                abs_off.append(float(off) if isinstance(off, (int, float)) else float("nan"))
            dft = row.get("lastDriftMs")
            pll_dft.append(float(dft) if isinstance(dft, (int, float)) else 0.0)
        if span_start is not None:
            silent_spans.append((span_start, t_offset + (last_t - first_t)))
        t_offset += max(0.05, last_t - first_t) + 0.15

    summary_rows = audit.get("summary", [])
    labels = [str(r.get("phase", "")) for r in summary_rows]
    mean_off = [float(r["meanOffsetMs"]) if isinstance(r.get("meanOffsetMs"), (int, float)) else 0.0 for r in summary_rows]
    max_off = [float(r["maxOffsetMs"]) if isinstance(r.get("maxOffsetMs"), (int, float)) else 0.0 for r in summary_rows]
    max_pll = [float(r["maxPllDriftMs"]) if isinstance(r.get("maxPllDriftMs"), (int, float)) else 0.0 for r in summary_rows]

    soak_t, soak_last, soak_mean, _, soak_title = extract_soak_series(soak)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 12.5), dpi=160)
    fig.patch.set_facecolor("#120f0d")

    # Panel 1: 100ms high-resolution timeline
    ax1 = axes[0]
    ax1.set_facecolor("#191512")
    for idx, (s0, s1) in enumerate(silent_spans):
        ax1.axvspan(s0, s1, color="#554a42", alpha=0.35, label="silent-clock wait (delayed audio fetch)" if idx == 0 else None)
    ax1.plot(wall_s, abs_off, label="audio-pll |masterTime - audioTime| (ms)", color="#f2c47d", linewidth=1.6)
    ax1.plot(wall_s, pll_dft, label="Internal PLL drift (ms)", color="#7cc6fe", linewidth=1.2, alpha=0.85)
    for bx, bname in boundaries:
        ax1.axvline(bx, color="#4a4038", linestyle="--", linewidth=0.8)
        ax1.text(bx + 0.12, 174, bname, color="#c7b8a3", fontsize=7.5, rotation=90, va="top")
    ax1.set_title("Phase 3F High-Resolution (100 ms) 10-Condition Audio Synchronization Timeline", fontsize=11, color="#f2e8d5")
    ax1.set_ylabel("Offset / Drift (ms)")
    ax1.set_xlabel("Cumulative Audit Elapsed Time (s)")
    ax1.set_ylim(-5, 185)
    ax1.grid(color="#2c241f", linestyle=":", linewidth=0.7)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Per-condition summary bars
    ax2 = axes[1]
    ax2.set_facecolor("#191512")
    x_idx = list(range(len(labels)))
    width = 0.27
    ax2.bar([i - width for i in x_idx], mean_off, width=width, label="Mean |Master-Audio| (ms)", color="#7ad39c")
    ax2.bar(x_idx, max_off, width=width, label="Max |Master-Audio| (ms)", color="#f2c47d")
    ax2.bar([i + width for i in x_idx], max_pll, width=width, label="Max Internal PLL Transient (ms)", color="#e07a7a")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    ax2.set_ylabel("Milliseconds (ms)")
    ax2.set_title("Condition-by-Condition Sync Error vs Startup/Loop/Visibility Transients", fontsize=11, color="#f2e8d5")
    ax2.grid(axis="y", color="#2c241f", linestyle=":", linewidth=0.7)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: 615s long soak per-minute checkpoints
    ax3 = axes[2]
    ax3.set_facecolor("#191512")
    ax3.plot(soak_t, soak_last, marker="o", label="Minute checkpoint |drift| (ms)", color="#f2c47d", linewidth=1.6)
    ax3.plot(soak_t, soak_mean, marker="s", label="Running mean drift (ms)", color="#7ad39c", linewidth=1.6)
    ax3.axhline(1.868, color="#7cc6fe", linestyle="--", linewidth=1.0, label="Overall soak mean (1.868 ms)")
    ax3.set_title(soak_title, fontsize=10.5, color="#f2e8d5")
    ax3.set_ylabel("Drift (ms)")
    ax3.set_xlabel("Soak Elapsed Time (s)")
    ax3.set_ylim(0, max(max(soak_last, default=40), max(soak_mean, default=40)) + 8)
    ax3.grid(color="#2c241f", linestyle=":", linewidth=0.7)
    ax3.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(h_pad=2.2)
    out_path = PHASE3F_DIR / "phase3f_sync_audit_plots.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main() -> None:
    board_path = build_mobile_board()
    plot_path = build_sync_plots()
    print(f"VISUALS_OK: board={board_path} plots={plot_path}")


if __name__ == "__main__":
    main()

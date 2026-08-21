#!/usr/bin/env python3
"""
Multi-Model MADDE 3D Waterfall Visualization  (MTL-VDR Fig.8 style)
===================================================================

Left panel :  baseline_MADDE  (per-sample error, baseline depth algorithm)
Right panel:  our_MADDE       (per-sample error, our depth algorithm)

Style:
  • Step-function histogram OUTLINES ("直方线") — no filled ribbons
  • "Average" coloured dots on the left-side wall connected by a green polyline
  • Double-headed arrows on the floor delineating  self / VDR  ranges
  • Z-axis label: "MADDE(m)"
  • Y-axis: model names coloured to match their histogram outline

Usage:
    python tools/multi_model_waterfall.py
    python tools/multi_model_waterfall.py --data-dir MADDE_data --dpi 600

Dependencies: numpy, matplotlib  (zero internal imports)
"""

import argparse
import csv
import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ── IEEE 期刊级全局字体设置 (与 draw_table4.py 图3 克利夫兰哑铃图一致) ──
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.linewidth'] = 1.5

# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           CONFIGURABLE DRAWING PARAMETERS  (adjust here)            ║
# ╚═══════════════════════════════════════════════════════════════════════╝

# ── Figure ──────────────────────────────────────────────────────────────
FIG_WIDTH          = 30          # inches
FIG_HEIGHT         = 10          # inches
FIG_DPI            = 600
FIG_LEFT           = 0.00        # subplots_adjust left
FIG_RIGHT          = 0.90        # subplots_adjust right (leave room for Y labels)
FIG_TOP            = 0.97        # subplots_adjust top
FIG_BOTTOM         = 0.02        # subplots_adjust bottom
FIG_WSPACE         = 0.01        # horizontal gap between subplots

# ── 3D View ─────────────────────────────────────────────────────────────
# Back wall (X-Z plane) stays as a fixed rectangle; only the Y-axis depth
# tilt changes.  Adjust FLOOR_ANGLE only:
#
#   ┌───────────┐  ← back wall (does NOT move)
#  ╱           ╱│
# └───────────┘ │   FLOOR_ANGLE = apparent Y-axis tilt
#  ╲           ╲│     0° → pure front (Y invisible)
#   ╲───────────╲┘   15° → slight depth
#                     28° → default look
#                     45° → strong oblique
FLOOR_ANGLE        = 20          # single knob: Y-axis floor tilt (degrees)
# Derived view angles (do not edit directly)
VIEW_ELEV          = FLOOR_ANGLE
VIEW_AZIM          = -90 + FLOOR_ANGLE

# ── Axes ────────────────────────────────────────────────────────────────
Z_TICK_STEP        = 1.0         # major Z-tick interval (metres)
Z_MINOR_DIV        = 5           # minor divisions per major tick (1/5 interval)
Z_MINOR_GRID_LS    = "-"         # minor grid linestyle (dashed)
Z_MINOR_GRID_LW    = 0.05         # minor grid linewidth
Z_MINOR_GRID_ALPHA = 0.05        # minor grid transparency
Z_MINOR_DASH_ON    = 3.0         # dash-on length (points) for manual segmentation
Z_MINOR_DASH_OFF   = 3.0         # dash-off length (points) for manual segmentation
Z_LABEL            = "MADDE(m)"
X_LABEL            = "Test Images"
X_TICK_STEP        = 20            # 0 = auto (≈n_img/8), >0 = fixed interval
X_TICK_FONTSIZE    = 12           # x-axis tick label size
# Y axis (model stack) — 1 = one tick per model (default); 2 = every other model …
Y_TICK_STEP        = 1            # tick interval along the model (Y) axis
GRID_ALPHA         = 0.3         # grid transparency
GRID_STYLE         = "--"        # grid line style
TICK_FONTSIZE      = 13
YLABEL_FONTSIZE    = 13
ZLABEL_FONTSIZE    = 15
XLABEL_FONTSIZE    = 15
TITLE_FONTSIZE     = 18

# ── Histogram outline & fill ──────────────────────────────────────────
HIST_LINE_WIDTH    = 1.5        # outline linewidth
HIST_LINE_ALPHA    = 0.92        # outline opacity
# Per-model line colour: use the gradient colour_map by default.
# Set HIST_LINE_COLOR_OVERRIDE to a hex string (e.g. "#333333") to force
# ALL outlines to the same colour; None = use gradient per model.
HIST_LINE_COLOR_OVERRIDE = None  # e.g. "#222222"  or  None
# Fill: each bar face is filled with a translucent polygon.
# Set HIST_FILL_ENABLE = False to draw outlines only (original behaviour).
HIST_FILL_ENABLE   = True        # True = fill bar faces; False = outline only
# Fill colour: None = inherit the outline colour (gradient); or fixed hex.
HIST_FILL_COLOR_OVERRIDE = "#FFFFFF"  # e.g. "#AADDFF"  or  None
HIST_FILL_ALPHA    = 0.2        # fill opacity (0.0 – 1.0)

# ── Side-wall "Average" ────────────────────────────────────────────────
AVG_X_POS          = 0.0         # X coordinate for the average dots column
AVG_LINE_COLOR     = "#333333"   # connecting polyline colour
AVG_LINE_WIDTH     = 1.4
AVG_DOT_SIZE       = 50
AVG_TEXT_FONTSIZE   = 13
# "Average" label position: offsets relative to the topmost dot (3-D coords)
# AVG_LABEL_X_OFFSET : shift along X axis (negative = towards the left wall)
# AVG_LABEL_Y_OFFSET : shift along Y axis (positive = towards higher model index)
# AVG_LABEL_Z_OFFSET : shift along Z axis (positive = higher up)
AVG_LABEL_X_OFFSET = -2.0
AVG_LABEL_Y_OFFSET =  -6
AVG_LABEL_Z_OFFSET =  1

# ── Range arrows (self / VDR) ──────────────────────────────────────────
ARROW_Y_OFFSET     = -0.8        # Y offset below the model stack
ARROW_LW           = 1
ARROW_HEAD_LEN     = 1         # arrowhead V length along X
ARROW_HEAD_HW      = 0.2         # arrowhead half-width along Y
ARROW_LABEL_YOFF   = -0.6        # label Y offset below arrow shaft
ARROW_LABEL_FONTSIZE = 12        # "self" / "VDR" text size
ARROW_SELF_COLOR   = "#E8A317"
ARROW_VDR_COLOR    = "#C0392B"

# ── Y-axis padding ────────────────────────────────────────────────────
Y_PAD_BOTTOM       = -0.5        # extra space below model 0
Y_PAD_TOP          = 0.25        # extra space above last model

# ── Model label styling ────────────────────────────────────────────────
MODEL_LABEL_USE_GRADIENT = False   # True = gradient colour per model; False = all black

# ── Gradient legend (header colour bar) ────────────────────────────────
GRADIENT_LEGEND_SHOW     = True   # draw a colour-bar legend at the top of the figure
GRADIENT_LEGEND_X        = 0.38   # figure-fraction x
GRADIENT_LEGEND_Y        = 0.97   # figure-fraction y
GRADIENT_LEGEND_WIDTH    = 0.24   # figure-fraction width
GRADIENT_LEGEND_HEIGHT   = 0.012  # figure-fraction height
GRADIENT_LEGEND_FONTSIZE = 13

# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           MODEL NAMES  &  COLOURS                                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

# Display name mapping  (CSV model_name → short label)
SHORT_NAME: Dict[str, str] = {
    "DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder": "DraftFormer",
    "faster_rcnn+deeplab":         "Faster R-CNN+DeepLabV3",
    "faster_rcnn+mask2former":     "Faster R-CNN+Mask2Former",
    "faster_rcnn+unet":            "Faster R-CNN+UNet",
    "deformable_detr+deeplab":     "Deformable DETR+DeepLabV3",
    "deformable_detr+mask2former": "Deformable DETR+Mask2Former",
    "deformable_detr+unet":        "Deformable DETR+UNet",
    "yolo_best+yolo_best":         "YOLOv11l-Det+YOLOv11l-Seg",
    "best":                        "YOLOv11l-MultiTask",
    "rtdetr_best+yolo_best":       "RTDETR+YOLOv11l-Seg",
    "YOLOP":                       "YOLOP",
    "hybridnets-d3_63_13694_best": "HybridNet",
}

# ── Gradient palette ─────────────────────────────────────────────────
# List of CSS hex colour stops for the model gradient.
# Add as many stops as you like — the gradient is piecewise-linearly
# interpolated in RGB space across all listed colours.
# Examples:
#   Two-colour  : ["#00FFFF", "#FF69B4"]
#   Three-colour: ["#003F5C", "#BC5090", "#FF6361"]
#   Rainbow     : ["#FF0000","#FF7F00","#FFFF00","#00FF00","#0000FF","#8B00FF"]
GRADIENT_COLOR_STOPS: List[str] = [
    "#005A9C",
    "#48B5C4",
    # "#FFC300",
    "#F47C36",
    # "#E71D36",
    "#D90429",
]

MAX_MODELS = 14   # max expected models (gradient resolution)


def _make_gradient(n: int,
                   stops: List[str] = None) -> List[str]:
    """Generate *n* hex colours by piecewise-linearly interpolating colour stops."""
    if stops is None:
        stops = GRADIENT_COLOR_STOPS
    if len(stops) == 0:
        return ["#888888"] * n
    if len(stops) == 1:
        return [stops[0]] * n

    def _hex_to_arr(h: str) -> np.ndarray:
        h = h.lstrip("#")
        return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], dtype=float)

    arrs = [_hex_to_arr(s) for s in stops]
    out: List[str] = []
    for i in range(n):
        # global t in [0, 1]
        t = i / max(n - 1, 1)
        # map t to segment index
        seg_count = len(arrs) - 1
        seg_f = t * seg_count
        seg_i = min(int(seg_f), seg_count - 1)
        seg_t = seg_f - seg_i          # local t within segment [0, 1]
        c = (1 - seg_t) * arrs[seg_i] + seg_t * arrs[seg_i + 1]
        out.append(f"#{int(c[0]):02X}{int(c[1]):02X}{int(c[2]):02X}")
    return out


# Keep backward-compat alias
def _cyan_to_pink(n: int) -> List[str]:
    return _make_gradient(n)


PALETTE = _make_gradient(MAX_MODELS)

# Preferred stacking order (index 0 = nearest to viewer)
PREFERRED_ORDER = [
    "DraftFormer_hybridbackbone_v2_m35+HybridEncoderPixelDecoder",
    "deformable_detr+mask2former",
    "deformable_detr+deeplab",
    "deformable_detr+unet",
    "faster_rcnn+mask2former",
    "faster_rcnn+deeplab",
    "faster_rcnn+unet",
    "YOLOP",
    "hybridnets-d3_63_13694_best",
    "best",
    "rtdetr_best+yolo_best",
    "yolo_best+yolo_best",
]


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           DATA LOADING                                               ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def _sort_key(fn: str) -> Tuple[int, int]:
    base = os.path.splitext(fn)[0]
    is_vdr = 0 if base.startswith("pl_") else 1
    try:
        num = int(base.split("_", 1)[1])
    except (ValueError, IndexError):
        num = 0
    return (is_vdr, num)


def load_all(data_dir: str) -> Dict[str, List[dict]]:
    files = sorted(glob.glob(os.path.join(data_dir, "*_per_sample.csv")))
    out: Dict[str, List[dict]] = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            name = rows[0].get("model_name", "") or \
                   os.path.splitext(os.path.basename(fp))[0].replace("_per_sample", "")
            out[name] = rows
    return out


def ordered_models(raw, preferred=None):
    preferred = preferred or PREFERRED_ORDER
    order = [m for m in preferred if m in raw]
    for m in sorted(raw):
        if m not in order:
            order.append(m)
    return order


def common_images(models_raw, require_gt=True):
    sets = [set(r["filename"] for r in rows) for rows in models_raw.values()]
    common = sets[0]
    for s in sets[1:]:
        common &= s
    if require_gt:
        has_gt = set()
        for rows in models_raw.values():
            for r in rows:
                if r.get("depth_valid", "False") == "True":
                    has_gt.add(r["filename"])
                elif r.get("gt_depth", "0") not in ("0", "0.0", ""):
                    has_gt.add(r["filename"])
        common &= has_gt
    return sorted(common, key=_sort_key)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           DRAWING HELPERS                                            ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def _draw_histogram_lines(ax, xs, zs, y: float, color: str,
                          lw: float = HIST_LINE_WIDTH,
                          line_color_override=HIST_LINE_COLOR_OVERRIDE,
                          fill_enable: bool = HIST_FILL_ENABLE,
                          fill_color_override=HIST_FILL_COLOR_OVERRIDE,
                          fill_alpha: float = HIST_FILL_ALPHA):
    """Step-function histogram OUTLINE (and optional fill) at the given Y."""
    n = len(xs)
    if n == 0:
        return

    step_x = [xs[0] - 0.5]
    step_z = [0.0]
    for i in range(n):
        left  = xs[i] - 0.5
        right = xs[i] + 0.5
        z = max(float(zs[i]), 0.0)
        step_x.extend([left, right])
        step_z.extend([z, z])
    step_x.append(xs[-1] + 0.5)
    step_z.append(0.0)

    step_y = [y] * len(step_x)
    outline_color = line_color_override if line_color_override else color
    ax.plot(step_x, step_y, step_z,
            color=outline_color, linewidth=lw, alpha=HIST_LINE_ALPHA, zorder=5)

    # ── optional fill ──────────────────────────────────────────────────
    if fill_enable:
        fc = fill_color_override if fill_color_override else color
        # Build one polygon per bar (rect from z=0 to z_top)
        verts = []
        for i in range(n):
            x_l = xs[i] - 0.5
            x_r = xs[i] + 0.5
            z_top = max(float(zs[i]), 0.0)
            if z_top <= 0.0:
                continue
            # Four corners of the bar face (CW/CCW order doesn't matter for fill)
            verts.append([
                (x_l, y, 0.0),
                (x_r, y, 0.0),
                (x_r, y, z_top),
                (x_l, y, z_top),
            ])
        if verts:
            poly = Poly3DCollection(verts,
                                    facecolor=fc, edgecolor="none",
                                    alpha=fill_alpha, zorder=4)
            ax.add_collection3d(poly)


def _draw_side_average(ax, model_order, model_data, images,
                       color_map, x_pos: float = AVG_X_POS):
    """
    Left-side wall: each model's average MADDE as a coloured dot;
    all dots connected by a green polyline, labelled 'Average'.
    """
    ys: List[float] = []
    zs: List[float] = []
    colors: List[str] = []

    for i, mname in enumerate(model_order):
        d = model_data.get(mname, {})
        vals = [d[fn]["value"]
                for fn in images if d.get(fn, {}).get("valid", False)]
        avg = float(np.mean(vals)) if vals else 0.0
        ys.append(float(i))
        zs.append(avg)
        colors.append(color_map.get(mname, "#888"))

    # Connecting polyline
    ax.plot([x_pos] * len(ys), ys, zs,
            color=AVG_LINE_COLOR, lw=AVG_LINE_WIDTH, alpha=0.78,
            zorder=15, linestyle="-")

    # Coloured scatter dots
    for j in range(len(ys)):
        ax.scatter([x_pos], [ys[j]], [zs[j]],
                   c=[colors[j]], s=AVG_DOT_SIZE, edgecolors="#333",
                   linewidths=0.5, zorder=20, depthshade=False)

    # 'Average' label — position is top dot + configurable offsets
    top = len(ys) - 1
    ax.text(x_pos + AVG_LABEL_X_OFFSET,
            ys[top] + AVG_LABEL_Y_OFFSET,
            zs[top] + AVG_LABEL_Z_OFFSET,
            "Average", color=AVG_LINE_COLOR, fontsize=AVG_TEXT_FONTSIZE,
            fontstyle="italic", zorder=25)


def _draw_range_arrows(ax, n_pl: int, n_img: int, n_mod: int,
                       z_pos: float = 0):
    """
    Double-headed arrows on the floor delineating self / VDR ranges.
    Arrow Y position matches the bottom of the model stack area.
    """
    y_pos = ARROW_Y_OFFSET

    def _double_arrow(ax, x_start, x_end, color, label):
        # shaft
        ax.plot([x_start, x_end], [y_pos, y_pos], [z_pos, z_pos],
                color=color, lw=ARROW_LW, alpha=0.9, zorder=10)
        # left arrowhead
        hl = min(ARROW_HEAD_LEN, (x_end - x_start) * 0.15)
        ax.plot([x_start + hl, x_start, x_start + hl],
                [y_pos - ARROW_HEAD_HW, y_pos, y_pos + ARROW_HEAD_HW],
                [z_pos, z_pos, z_pos],
                color=color, lw=ARROW_LW * 0.9, alpha=0.9, zorder=10)
        # right arrowhead
        ax.plot([x_end - hl, x_end, x_end - hl],
                [y_pos - ARROW_HEAD_HW, y_pos, y_pos + ARROW_HEAD_HW],
                [z_pos, z_pos, z_pos],
                color=color, lw=ARROW_LW * 0.9, alpha=0.9, zorder=10)
        # label
        mid = (x_start + x_end) / 2.0
        ax.text(mid, y_pos + ARROW_LABEL_YOFF, z_pos, label,
                fontsize=ARROW_LABEL_FONTSIZE, ha="center", color=color,
                fontstyle="italic")

    if n_pl > 0:
        _double_arrow(ax, 0.5, n_pl + 0.5, ARROW_SELF_COLOR, "SC-VDR")

    n_vdr = n_img - n_pl
    if n_vdr > 0:
        _double_arrow(ax, n_pl + 0.5, n_img + 0.5, ARROW_VDR_COLOR, "RP-VDR")


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           SUBPLOT RENDERING                                          ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def _render_subplot(
    ax,
    images: List[str],
    model_data: Dict[str, Dict[str, dict]],
    model_order: List[str],
    color_map: Dict[str, str],
    title: str,
    floor_angle: float = FLOOR_ANGLE,
):
    n_img = len(images)
    n_mod = len(model_order)
    if n_img == 0 or n_mod == 0:
        return

    xs = np.arange(1, n_img + 1, dtype=float)
    n_pl = sum(1 for fn in images
               if os.path.splitext(fn)[0].startswith("pl_"))

    # ── global Z ceiling ──
    all_z = []
    for m in model_order:
        d = model_data.get(m, {})
        for fn in images:
            e = d.get(fn, {})
            if e.get("valid", False):
                all_z.append(e["value"])
    z_max_data = max(all_z) * 1.10 if all_z else 1.0
    # round up to next Z_TICK_STEP
    z_max = max(np.ceil(z_max_data / Z_TICK_STEP) * Z_TICK_STEP, Z_TICK_STEP)

    # ── draw histogram outlines (back → front) ──
    for draw_i, mname in enumerate(reversed(model_order)):
        mi = n_mod - 1 - draw_i
        y = float(mi)
        color = color_map.get(mname, "#888")
        d = model_data.get(mname, {})

        zs = np.zeros(n_img)
        for j, fn in enumerate(images):
            e = d.get(fn, {})
            if e.get("valid", False):
                zs[j] = e["value"]

        _draw_histogram_lines(
            ax, xs, zs, y, color,
            lw=HIST_LINE_WIDTH,
            line_color_override=HIST_LINE_COLOR_OVERRIDE,
            fill_enable=HIST_FILL_ENABLE,
            fill_color_override=HIST_FILL_COLOR_OVERRIDE,
            fill_alpha=HIST_FILL_ALPHA,
        )

    # ── side average ──
    _draw_side_average(ax, model_order, model_data, images, color_map)

    # ── range arrows ──
    _draw_range_arrows(ax, n_pl, n_img, n_mod)

    # ── scene boundary dashed line ──
    if 0 < n_pl < n_img:
        bx = n_pl + 0.5
        ax.plot([bx, bx], [Y_PAD_BOTTOM, n_mod], [0, 0],
                color="#7F8C8D", ls="--", lw=0.8, alpha=0.4)

    # ── Title ──
    ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold", pad=8)

    # ── X axis ──
    ax.set_xlabel(X_LABEL, fontsize=XLABEL_FONTSIZE, labelpad=8)
    if X_TICK_STEP > 0:
        # Start from the first multiple of X_TICK_STEP  →  10, 20, 30 …
        xt = list(range(X_TICK_STEP, n_img + 1, X_TICK_STEP))
        if not xt or xt[-1] != n_img:
            xt.append(n_img)
    else:
        # Auto: ~8 evenly-spaced ticks starting from 1
        step = max(1, n_img // 8)
        xt = list(range(1, n_img + 1, step))
        if n_img not in xt:
            xt.append(n_img)
    ax.set_xticks(xt)
    ax.set_xticklabels([str(t) for t in xt], fontsize=X_TICK_FONTSIZE)

    # ── Y axis (model names, coloured, manually placed for alignment) ──
    y_step = max(1, int(Y_TICK_STEP))
    ax.set_yticks(list(range(0, n_mod, y_step)))
    ax.set_yticklabels([])          # hide default labels
    # Place labels manually at the right-hand edge so they align
    # precisely with each model's histogram Y position.
    for mi, mname in enumerate(model_order):
        label = SHORT_NAME.get(mname, mname)
        color = color_map.get(mname, "#333") if MODEL_LABEL_USE_GRADIENT else "#000000"
        ax.text(n_img + 1.5, float(mi), 0, label,
                fontsize=YLABEL_FONTSIZE, fontweight="normal",
                color=color, ha="left", va="center", zorder=30)

    # ── Z axis (major = 0.4m, minor = 1/5 of major, no minor labels) ──
    ax.set_zlabel(Z_LABEL, fontsize=ZLABEL_FONTSIZE, labelpad=6)
    ax.set_zlim(0, z_max)
    zticks = np.arange(0, z_max + Z_TICK_STEP * 0.5, Z_TICK_STEP)
    ax.set_zticks(zticks)
    ax.zaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.zaxis.set_minor_locator(mticker.AutoMinorLocator(Z_MINOR_DIV))
    ax.tick_params(axis="z", which="major", labelsize=TICK_FONTSIZE)
    ax.tick_params(axis="z", which="minor", labelsize=0)  # no minor labels

    # ── Limits & view angle ──
    ax.set_xlim(0.0, n_img + 1)
    ax.set_ylim(Y_PAD_BOTTOM, n_mod + Y_PAD_TOP)
    _elev = floor_angle
    _azim = -90 + floor_angle
    ax.view_init(elev=_elev, azim=_azim)

    # ── Grid / pane ──
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    # Major grid only (dotted); explicitly suppress minor auto-grid
    ax.grid(True, which='major', alpha=GRID_ALPHA, linestyle=GRID_STYLE, linewidth=0.5)
    ax.grid(False, which='minor')
    for _axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        _axis._gridOnMinor = False
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))

    # ── Draw minor Z-grid lines as manually segmented dashes ──
    # matplotlib 3D ignores linestyle='--'; we draw alternating short
    # segments to guarantee visible dashes.
    z_minor_step = Z_TICK_STEP / Z_MINOR_DIV
    z_minors = np.arange(z_minor_step, z_max, z_minor_step)
    z_majors_set = set(np.round(zticks, 6))
    z_minors = [z for z in z_minors if round(z, 6) not in z_majors_set]
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()

    def _draw_dashed_3d(ax, x0, x1, y0, y1, z, n_segs=60):
        """Draw a dashed line from (x0,y0,z) to (x1,y1,z) as alternating segments."""
        xs = np.linspace(x0, x1, n_segs + 1)
        ys = np.linspace(y0, y1, n_segs + 1)
        for k in range(0, n_segs, 2):  # draw every other segment
            ax.plot([xs[k], xs[k + 1]], [ys[k], ys[k + 1]], [z, z],
                    color="#688", linewidth=Z_MINOR_GRID_LW,
                    alpha=Z_MINOR_GRID_ALPHA, solid_capstyle="butt",
                    zorder=1)

    for zm in z_minors:
        _draw_dashed_3d(ax, x_lo, x_hi, y_hi, y_hi, zm)   # back wall
        _draw_dashed_3d(ax, x_hi, x_hi, y_lo, y_hi, zm)   # side wall


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           GRADIENT LEGEND HELPER                                     ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def _draw_gradient_legend(fig, gradient_colors, model_order):
    """Horizontal gradient colour bar in the figure header."""
    if not GRADIENT_LEGEND_SHOW or not gradient_colors:
        return
    from matplotlib.colors import LinearSegmentedColormap
    ax_cb = fig.add_axes([GRADIENT_LEGEND_X, GRADIENT_LEGEND_Y,
                          GRADIENT_LEGEND_WIDTH, GRADIENT_LEGEND_HEIGHT])
    colors_rgb = [matplotlib.colors.to_rgb(c) for c in gradient_colors]
    cmap = LinearSegmentedColormap.from_list("model_grad", colors_rgb, N=256)
    grad_img = np.linspace(0, 1, 256).reshape(1, -1)
    ax_cb.imshow(grad_img, aspect="auto", cmap=cmap)
    ax_cb.set_yticks([])
    ax_cb.set_xticks([0, 255])
    first = SHORT_NAME.get(model_order[0], model_order[0])
    last  = SHORT_NAME.get(model_order[-1], model_order[-1])
    ax_cb.set_xticklabels([first, last], fontsize=GRADIENT_LEGEND_FONTSIZE)
    ax_cb.tick_params(length=0, pad=2)
    for spine in ax_cb.spines.values():
        spine.set_visible(False)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           MAIN GENERATION                                            ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def generate(
    data_dir: str,
    output_dir: str,
    output_name: str = "madde_waterfall_comparison.png",
    figsize: Tuple[float, float] = (FIG_WIDTH, FIG_HEIGHT),
    dpi: int = FIG_DPI,
    floor_angle: float = FLOOR_ANGLE,
) -> Optional[str]:

    os.makedirs(output_dir, exist_ok=True)

    # ── load ──
    models_raw = load_all(data_dir)
    if not models_raw:
        print(f"[ERROR] No *_per_sample.csv in: {data_dir}")
        return None
    print(f"Loaded {len(models_raw)} models from {data_dir}")

    model_order = ordered_models(models_raw.keys())
    # Generate exact-length gradient for the actual model count
    gradient = _make_gradient(len(model_order))
    color_map = {m: gradient[i] for i, m in enumerate(model_order)}

    images = common_images(models_raw, require_gt=True)
    n_pl = sum(1 for fn in images
               if os.path.splitext(fn)[0].startswith("pl_"))
    print(f"Common images (with GT): {len(images)}"
          f"  (self={n_pl}, VDR={len(images) - n_pl})")
    for i, m in enumerate(model_order):
        print(f"  Y={i}: {SHORT_NAME.get(m, m):25s}  {color_map[m]}")

    # ── baseline_MADDE ──
    baseline_data: Dict[str, Dict[str, dict]] = {}
    for mname, rows in models_raw.items():
        lookup = {}
        for r in rows:
            fn = r["filename"]
            err_s = r.get("depth_error_baseline", "0")
            err = float("inf") if err_s == "inf" else float(err_s)
            v = (r.get("depth_baseline_valid", "False") == "True"
                 and np.isfinite(err))
            lookup[fn] = {"value": err if v else 0.0, "valid": v}
        baseline_data[mname] = lookup

    # ── our_MADDE ──
    ours_data: Dict[str, Dict[str, dict]] = {}
    for mname, rows in models_raw.items():
        lookup = {}
        for r in rows:
            fn = r["filename"]
            err_s = r.get("depth_error", "0")
            err = float("inf") if err_s == "inf" else float(err_s)
            v = (r.get("depth_valid", "False") == "True"
                 and np.isfinite(err))
            lookup[fn] = {"value": err if v else 0.0, "valid": v}
        ours_data[mname] = lookup

    def _save_single(panel_data, title_str, suffix):
        """Render one panel to its own figure and save it."""
        fig = plt.figure(figsize=figsize, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        _render_subplot(ax, images, panel_data, model_order, color_map,
                        title=title_str, floor_angle=floor_angle)
        plt.subplots_adjust(left=FIG_LEFT, right=FIG_RIGHT, top=FIG_TOP,
                            bottom=FIG_BOTTOM)
        _draw_gradient_legend(fig, gradient, model_order)
        stem, ext = os.path.splitext(output_name)
        fname = f"{stem}_{suffix}{ext}"
        fpath = os.path.join(output_dir, fname)
        fig.savefig(fpath, dpi=dpi, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close(fig)
        print(f"Figure saved: {fpath}")
        return fpath

    path_bl  = _save_single(baseline_data, "baseline_MADDE", "baseline")
    path_our = _save_single(ours_data,     "our_MADDE",      "ours")

    # ── summary table ──
    print(f"\n{'Model':28s} {'BL_MADDE':>10s} {'Ours_MADDE':>10s}")
    print("─" * 52)
    for m in model_order:
        short = SHORT_NAME.get(m, m)
        bl = [baseline_data[m][fn]["value"]
              for fn in images
              if baseline_data[m].get(fn, {}).get("valid", False)]
        us = [ours_data[m][fn]["value"]
              for fn in images
              if ours_data[m].get(fn, {}).get("valid", False)]
        print(f"  {short:26s}"
              f" {np.mean(bl) if bl else 0:.4f}"
              f"     {np.mean(us) if us else 0:.4f}")

    return path_our


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║           CLI                                                        ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def main():
    default_data = "results/tables/MADDE_data"
    if not os.path.isdir(default_data):
        candidate = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "MADDE_data")
        if os.path.isdir(candidate):
            default_data = os.path.abspath(candidate)

    parser = argparse.ArgumentParser(
        description="Multi-Model baseline / ours MADDE 3D Waterfall")
    parser.add_argument("--data-dir", default=default_data)
    parser.add_argument("--output-dir", default="evaluation_results/figures")
    parser.add_argument("--output-name",
                        default="madde_waterfall_comparison.png")
    parser.add_argument("--figsize", type=float, nargs=2,
                        default=[FIG_WIDTH, FIG_HEIGHT])
    parser.add_argument("--dpi", type=int, default=FIG_DPI)
    parser.add_argument("--floor-angle", type=float, default=FLOOR_ANGLE,
                        help="Y-axis floor tilt angle in degrees (0=front, 45=oblique)")
    args = parser.parse_args()

    generate(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        output_name=args.output_name,
        figsize=tuple(args.figsize),
        dpi=args.dpi,
        floor_angle=args.floor_angle,
    )


if __name__ == "__main__":
    main()

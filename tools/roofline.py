#!/usr/bin/env python3
"""Write docs/roofline.svg: how fast two matmuls and attention run, against what
the machine allows. Every input is a measurement on an M1 Pro.

The ceilings come from `cargo bench --bench stream`, the milliseconds per token
from `inferrs bench --ops`. Before is the `baseline-v0` build on 6 threads, its
best width, and after is 8 threads.
"""
import math
import pathlib

READ_GBS = 112  # 8 threads, read only
KERNEL_GOPS = {"kernel at baseline, 8 cores": 8 * 25.8, "NEON kernel, 8 cores": 8 * 56.7}


def matmul(layers, k, n, ms):
    """Q8_0: a multiply and an add per weight, 34 bytes per 32 weights."""
    return 2 * 32 / 34, layers * 2 * k * n * 2 / ms / 1e6


def attention(layers, positions, kv_dim, width, ms):
    """K once for the scores and V once for the sum, `width` bytes a value."""
    return 2 / width, layers * positions * kv_dim * 2 * 2 / ms / 1e6


# name, color, before, after, where its two labels sit relative to the point
KERNELS = [
    ("gate and up, TinyLlama", "#257de0", matmul(22, 2048, 5632, 7.91), matmul(22, 2048, 5632, 5.16), 1),
    ("gate and up, 160M", "#f47230", matmul(12, 768, 3072, 1.72), matmul(12, 768, 3072, 0.571), -1),
    ("attention at context 800, 160M", "#00b894", attention(12, 800, 768, 4, 3.48), attention(12, 800, 768, 2, 0.52), -1),
]

W, H, LEFT, TOP, RIGHT, BOTTOM = 760, 470, 64, 62, 24, 52
X, Y = (0.25, 8), (4, 800)
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"


def at(x, y):
    fx = math.log(x / X[0]) / math.log(X[1] / X[0])
    fy = math.log(y / Y[0]) / math.log(Y[1] / Y[0])
    return LEFT + fx * (W - LEFT - RIGHT), H - BOTTOM - fy * (H - TOP - BOTTOM)


out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="12">',
       "<title>Roofline of the M1 Pro with three kernels before and after</title>",
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>']


def text(x, y, s, color=SOFT, anchor="start", extra=""):
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" text-anchor="{anchor}" {extra}>{s}</text>')


def line(a, b, color, width, extra=""):
    (x1, y1), (x2, y2) = at(*a), at(*b)
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" {extra}/>')


for x in (0.25, 0.5, 1, 2, 4, 8):
    line((x, Y[0]), (x, Y[1]), GRID, 1)
    text(at(x, Y[0])[0], H - BOTTOM + 18, f"{x:g}", anchor="middle")
for y in (5, 10, 20, 50, 100, 200, 500):
    line((X[0], y), (X[1], y), GRID, 1)
    text(LEFT - 8, at(X[0], y)[1] + 4, y, anchor="end")
text((LEFT + W - RIGHT) / 2, H - 12, "operations per byte read", anchor="middle")
text(LEFT, TOP - 34, "billion operations per second", INK, extra='font-weight="600"')

top = max(KERNEL_GOPS.values())
line((X[0], X[0] * READ_GBS), (top / READ_GBS, top), INK, 2)
x, y = at(0.62, 0.62 * READ_GBS)
slope = math.degrees(math.atan2(at(1, READ_GBS)[1] - at(0.5, READ_GBS / 2)[1], at(1, READ_GBS)[0] - at(0.5, READ_GBS / 2)[0]))
text(x, y - 9, f"memory, {READ_GBS} GB/s", INK, "middle", f'transform="rotate({slope:.1f} {x:.1f} {y:.1f})"')
for name, gops in KERNEL_GOPS.items():
    line((gops / READ_GBS, gops), (X[1], gops), INK, 2, "" if gops == top else 'stroke-dasharray="5 4"')
    text(W - RIGHT - 4, at(X[1], gops)[1] - 8, f"{name}: {gops:.0f}", INK, "end")

for i, (name, color, before, after, side) in enumerate(KERNELS):
    (x1, y1), (x2, y2) = at(*before), at(*after)
    # Two matmuls share an x, so they are drawn a little apart.
    dx = {1: 9, -1: -9}[side] if before[0] > 1 else 0
    out.append(f'<line x1="{x1 + dx:.1f}" y1="{y1:.1f}" x2="{x2 + dx:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="2"/>')
    out.append(f'<circle cx="{x1 + dx:.1f}" cy="{y1:.1f}" r="5" fill="#ffffff" stroke="{color}" stroke-width="2"/>')
    out.append(f'<circle cx="{x2 + dx:.1f}" cy="{y2:.1f}" r="6" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
    anchor = "start" if side > 0 or before[0] < 1 else "end"
    pad = 12 if anchor == "start" else -12
    text(x1 + dx + pad, y1 + 4, f"{before[1]:.0f}", INK, anchor)
    text(x2 + dx + pad, y2 + (4 if before[0] < 1 else 22), f"{after[1]:.0f}", INK, anchor)
    lx = LEFT + 200 * i
    out.append(f'<circle cx="{lx + 6}" cy="{TOP - 18}" r="5" fill="{color}"/>')
    text(lx + 16, TOP - 14, name)
text(W - RIGHT, TOP - 34, "hollow: baseline-v0, filled: now", anchor="end")
out.append("</svg>\n")

path = pathlib.Path(__file__).resolve().parents[1] / "docs" / "roofline.svg"
path.write_text("\n".join(out))
for name, _, before, after, _ in KERNELS:
    print(f"{name}: {before[1]:.0f} to {after[1]:.0f} GOP/s, {after[1] / after[0]:.0f} GB/s now")

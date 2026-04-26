"""Compute wake centerline deficit and half-width/half-height curves from CSV data.

The CSV file is expected to contain columns: Ux, X, Y, Z.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline


AXIS_MAP = {"x": "X", "y": "Y", "z": "Z"}


def read_csv(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, autostrip=True)
    required = {"Ux", "X", "Y", "Z"}
    missing = required.difference(data.dtype.names or ())
    if missing:
        raise ValueError(f"CSV缺少列: {sorted(missing)}")
    return data


def estimate_step(values: np.ndarray, tol: float = 1e-12) -> float:
    unique_vals = np.unique(np.round(values, 12))
    diffs = np.diff(np.sort(unique_vals))
    diffs = diffs[diffs > tol]
    if diffs.size == 0:
        return 1.0
    return float(np.min(diffs))


def group_by_axis(values: np.ndarray, step: float) -> np.ndarray:
    vmin = float(np.min(values))
    return np.rint((values - vmin) / step).astype(int)


def linearly_find_half_location(coord: np.ndarray, ud: np.ndarray, target: float, positive: bool) -> float | None:
    mask = coord > 0 if positive else coord < 0
    c = coord[mask]
    u = ud[mask]
    if c.size == 0:
        return None

    order = np.argsort(np.abs(c))
    c = c[order]
    u = u[order]

    delta = u - target
    idx = np.where(delta[:-1] * delta[1:] <= 0)[0]
    if idx.size:
        i = int(idx[0])
        c0, c1 = c[i], c[i + 1]
        u0, u1 = u[i], u[i + 1]
        if np.isclose(u1, u0):
            return float(c0 if abs(c0) <= abs(c1) else c1)
        ratio = (target - u0) / (u1 - u0)
        return float(c0 + ratio * (c1 - c0))

    nearest = int(np.argmin(np.abs(delta)))
    return float(c[nearest])


def compute_profiles(data: np.ndarray, streamwise: str, transverse: str, u_inf: float):
    x = np.asarray(data[streamwise], dtype=float)
    t = np.asarray(data[transverse], dtype=float)
    ux = np.asarray(data["Ux"], dtype=float)

    order = np.lexsort((t, x))
    x, t, ux = x[order], t[order], ux[order]

    dx = estimate_step(x)
    group_id = group_by_axis(x, dx)

    xs = []
    center_ud = []
    half_pos = []
    half_neg = []

    for gid in np.unique(group_id):
        mask = group_id == gid
        xg = x[mask]
        tg = t[mask]
        ug = ux[mask]

        ud = (u_inf - ug) / u_inf
        center_idx = int(np.argmin(np.abs(tg)))
        ud_center = float(ud[center_idx])
        target = 0.5 * ud_center

        xs.append(float(np.mean(xg)))
        center_ud.append(ud_center)
        half_pos.append(linearly_find_half_location(tg, ud, target, positive=True))
        half_neg.append(linearly_find_half_location(tg, ud, target, positive=False))

    xs = np.asarray(xs)
    center_ud = np.asarray(center_ud)
    half_pos = np.asarray(half_pos, dtype=float)
    half_neg = np.asarray(half_neg, dtype=float)

    x_order = np.argsort(xs)
    return xs[x_order], center_ud[x_order], half_pos[x_order], half_neg[x_order]


def smooth_plot(ax, x, y, label, color):
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size == 0:
        return

    ax.scatter(x, y, s=20, color=color, alpha=0.75)
    if x.size >= 4 and np.unique(x).size >= 4:
        xs = np.linspace(np.min(x), np.max(x), 200)
        ys = make_interp_spline(x, y, k=3)(xs)
        ax.plot(xs, ys, color=color, linewidth=2, label=label)
    else:
        ax.plot(x, y, color=color, linewidth=2, label=label)


def main():
    parser = argparse.ArgumentParser(description="根据CSV数据绘制尾迹中心线速度亏损和半宽/半高曲线")
    parser.add_argument("csv_file", type=Path, help="输入CSV文件，需包含 Ux,X,Y,Z 四列")
    parser.add_argument("--u-inf", type=float, required=True, help="来流速度 U∞")
    parser.add_argument("--streamwise", choices=["x", "y", "z"], default="x", help="流向坐标轴")
    parser.add_argument("--half-width-axis", choices=["x", "y", "z"], default="y", help="半宽使用的横向轴")
    parser.add_argument("--half-height-axis", choices=["x", "y", "z"], default="z", help="半高使用的横向轴")
    parser.add_argument("--save-prefix", default="wake", help="输出图文件名前缀")
    args = parser.parse_args()

    data = read_csv(args.csv_file)
    streamwise = AXIS_MAP[args.streamwise]
    width_axis = AXIS_MAP[args.half_width_axis]
    height_axis = AXIS_MAP[args.half_height_axis]

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    xw, ud, _, _ = compute_profiles(data, streamwise, width_axis, args.u_inf)
    ax1.plot(xw, ud, "o-", linewidth=2)
    ax1.set_xlabel(streamwise)
    ax1.set_ylabel("Ud = (U∞ - Ux)/U∞")
    ax1.set_title(f"中心线速度亏损（{width_axis}=0附近）")
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(f"{args.save_prefix}_centerline.png", dpi=200)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    xw, _, hw_pos, hw_neg = compute_profiles(data, streamwise, width_axis, args.u_inf)
    smooth_plot(ax2, xw, hw_pos, f"{width_axis}>0", "tab:red")
    smooth_plot(ax2, xw, hw_neg, f"{width_axis}<0", "tab:blue")
    ax2.set_xlabel(streamwise)
    ax2.set_ylabel(width_axis)
    ax2.set_title("尾迹半宽曲线")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(f"{args.save_prefix}_half_width.png", dpi=200)

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    xh, _, hh_pos, hh_neg = compute_profiles(data, streamwise, height_axis, args.u_inf)
    smooth_plot(ax3, xh, hh_pos, f"{height_axis}>0", "tab:green")
    smooth_plot(ax3, xh, hh_neg, f"{height_axis}<0", "tab:purple")
    ax3.set_xlabel(streamwise)
    ax3.set_ylabel(height_axis)
    ax3.set_title("尾迹半高曲线")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(f"{args.save_prefix}_half_height.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()

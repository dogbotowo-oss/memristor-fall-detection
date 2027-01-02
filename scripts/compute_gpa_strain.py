"""Compute geometric phase analysis (GPA) strain fields from the HRTEM lattice image."""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import fft2, fftfreq, fftshift, ifft2, ifftshift
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter, label, rotate

PIXEL_SIZE_NM = 0.01825
INITIAL_REFLECTIONS = [(129.45, -43.4), (154.64, -108.1)]


def tukey_window(n: int, alpha: float = 0.10, dtype=np.float64) -> np.ndarray:
    w = np.ones(n, dtype=dtype)
    k = int(alpha * (n - 1) / 2)
    t = np.linspace(0.0, np.pi, k, dtype=dtype)
    w[:k] = 0.5 * (1.0 - np.cos(t))
    w[-k:] = w[:k][::-1]
    return w


def compute_gpa(image_path: Path, out_npz: Path) -> None:
    Image.MAX_IMAGE_PIXELS = None
    arr = np.array(Image.open(image_path))
    img0 = (arr[:, :, 0] if arr.ndim == 3 else arr).astype(np.float32)
    n0 = img0.shape[0]
    c0 = n0 // 2

    w1 = tukey_window(n0, dtype=np.float32)
    buf = (img0 - img0.mean()) * w1[:, None]
    buf *= w1[None, :]
    f0 = fftshift(fft2(buf, workers=1))
    del buf
    gc.collect()

    y0 = np.arange(n0, dtype=np.float32)[:, None]
    x0 = np.arange(n0, dtype=np.float32)[None, :]
    fx0 = fftfreq(n0).astype(np.float32)[None, :]
    fy0 = fftfreq(n0).astype(np.float32)[:, None]

    g_mat = np.zeros((2, 2), dtype=np.float64)
    d_x_list, d_y_list, amps = [], [], []
    for i, (r, ang) in enumerate(INITIAL_REFLECTIONS):
        dy = float(r * math.sin(math.radians(ang)))
        dx = float(r * math.cos(math.radians(ang)))
        g_mat[i] = (dx / n0, dy / n0)
        ap = np.exp(-(((y0 - (c0 + dy)) ** 2 + (x0 - (c0 + dx)) ** 2) / np.float32(2.0 * 20.0 ** 2))).astype(np.float32)
        s_mat = ifftshift(f0 * ap)
        del ap
        z_mat = ifft2(s_mat, workers=1)
        amps.append(np.abs(z_mat))
        a2 = np.abs(z_mat) ** 2 + np.float32(1e-18)
        zx = ifft2(s_mat * (np.complex64(1j * 2.0 * math.pi) * fx0), workers=1)
        d_x_list.append((np.imag(np.conj(z_mat) * zx) / a2 / np.float32(2.0 * math.pi) - np.float32(g_mat[i, 0])).astype(np.float32))
        del zx
        zy = ifft2(s_mat * (np.complex64(1j * 2.0 * math.pi) * fy0), workers=1)
        d_y_list.append((np.imag(np.conj(z_mat) * zy) / a2 / np.float32(2.0 * math.pi) - np.float32(g_mat[i, 1])).astype(np.float32))
        del zy, s_mat, z_mat, a2
        gc.collect()
    del f0
    gc.collect()

    g_inv = np.linalg.inv(g_mat).astype(np.float32)
    b00 = -(g_inv[0, 0] * d_x_list[0] + g_inv[0, 1] * d_x_list[1])
    b01 = -(g_inv[0, 0] * d_y_list[0] + g_inv[0, 1] * d_y_list[1])
    b10 = -(g_inv[1, 0] * d_x_list[0] + g_inv[1, 1] * d_x_list[1])
    b11 = -(g_inv[1, 0] * d_y_list[0] + g_inv[1, 1] * d_y_list[1])
    del d_x_list, d_y_list
    gc.collect()

    th0 = math.radians(INITIAL_REFLECTIONS[1][1])
    c_, s_ = np.float32(math.cos(th0)), np.float32(math.sin(th0))
    e00 = c_ * (c_ * b00 + s_ * b10) + s_ * (c_ * b01 + s_ * b11)
    e01 = -s_ * (c_ * b00 + s_ * b10) + c_ * (c_ * b01 + s_ * b11)
    e11 = -s_ * (-s_ * b00 + c_ * b10) + c_ * (-s_ * b01 + c_ * b11)
    del b00, b01, b10, b11
    gc.collect()

    ref0 = (slice(c0 - 200, c0 + 200), slice(c0 - 200, c0 + 200))
    amp = gaussian_filter(np.minimum(amps[0], amps[1]), 15.0)
    del amps
    good = amp > 0.35 * np.median(amp)
    del amp
    for comp in (e00, e11, e01):
        off = float(comp[ref0[0], ref0[1]].mean())
        good &= np.abs((gaussian_filter(comp, 30.0) - off) * 100.0) < 5.0
    del e00, e11, e01
    gc.collect()

    good = binary_erosion(good, iterations=10)
    lab, nl = label(good)
    if nl > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        good = lab == sizes.argmax()

    ys, xs = np.nonzero(good)
    px, py = xs - xs.mean(), ys - ys.mean()
    cov = np.array([[np.mean(px * px), np.mean(px * py)], [np.mean(px * py), np.mean(py * py)]])
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    theta = math.degrees(math.atan2(axis[1], axis[0]))

    rot_img = rotate(img0.astype(np.float64), theta, reshape=True, order=1, cval=np.nan, prefilter=False)
    rot_msk = rotate(good.astype(np.float32), theta, reshape=True, order=0) > 0.5
    del img0, good
    gc.collect()

    h_rot, w_rot = rot_msk.shape
    lo = np.full(h_rot, w_rot, dtype=int)
    hi = np.full(h_rot, -1, dtype=int)
    for r in range(h_rot):
        cols = np.nonzero(rot_msk[r])[0]
        if cols.size:
            lo[r], hi[r] = cols[0], cols[-1]
    wid = hi - lo
    sel = np.nonzero((hi >= 0) & (wid >= 0.75 * wid.max()))[0]
    ca, cb = int(np.ceil(lo[sel].max())) + 40, int(np.floor(hi[sel].min())) - 40
    r0, r1 = int(sel.min()) + 70, int(sel.max()) + 1 - 70
    strip = rot_img[r0:r1, ca:cb]
    strip_msk = rot_msk[r0:r1, ca:cb]
    del rot_img, rot_msk

    hs_raw, ws_raw = strip.shape
    wt = min(ws_raw, int(round(1.6 * hs_raw)))
    cs = (ws_raw - wt) // 2
    strip = strip[:, cs : cs + wt]
    strip_msk = strip_msk[:, cs : cs + wt]
    hs, ws = strip.shape
    cys, cxs = hs // 2, ws // 2

    win = tukey_window(hs)[:, None] * tukey_window(ws)[None, :]
    mean_s = float(np.nanmean(strip))
    f_strip = np.fft.fftshift(np.fft.fft2((np.nan_to_num(strip, nan=mean_s) - mean_s) * win))
    yy, xx = np.mgrid[0:hs, 0:ws]
    rr = np.hypot(yy - cys, xx - cxs)
    fm = np.abs(f_strip).copy()
    fm[rr < 12] = 0
    sym = fm * fm[::-1, ::-1]
    sym[rr < 12] = 0

    peaks, tmp = [], sym.copy()
    for _ in range(8):
        idx = np.unravel_index(np.argmax(tmp), tmp.shape)
        val = tmp[idx]
        if val <= 0:
            break
        py_i, px_i = idx
        peaks.append((val, float(np.hypot(py_i - cys, px_i - cxs)), math.degrees(math.atan2(py_i - cys, px_i - cxs))))
        tmp[max(0, py_i - 12) : py_i + 13, max(0, px_i - 12) : px_i + 13] = 0
        tmp[max(0, hs - 1 - py_i - 12) : min(hs, hs - py_i + 12), max(0, ws - 1 - px_i - 12) : min(ws, ws - px_i + 12)] = 0

    _, r1p, a1p = peaks[0]
    best = None
    for val, rad, ang in peaks[1:]:
        dy_ = rad * math.sin(math.radians(ang))
        dx_ = rad * math.cos(math.radians(ang))
        d_nm = PIXEL_SIZE_NM / math.hypot(dx_ / ws, dy_ / hs)
        if not (0.12 <= d_nm <= 0.35):
            continue
        sep = abs(((ang - a1p) + 90.0) % 180.0 - 90.0)
        if sep > 40.0 and (best is None or val > best[0]):
            best = (val, rad, ang)
    _, r2p, a2p = best

    fx = np.fft.fftfreq(ws)[None, :]
    fy = np.fft.fftfreq(hs)[:, None]
    g2 = np.zeros((2, 2))
    d2 = np.zeros((2, 2, hs, ws))
    for i, (rad, ang) in enumerate([(r1p, a1p), (r2p, a2p)]):
        dy = rad * math.sin(math.radians(ang))
        dx = rad * math.cos(math.radians(ang))
        g2[i] = (dx / ws, dy / hs)
        ap = np.exp(-(((yy - (cys + dy)) ** 2 + (xx - (cxs + dx)) ** 2) / (2.0 * 16.0 ** 2)))
        s_mat = np.fft.ifftshift(f_strip * ap)
        z_mat = np.fft.ifft2(s_mat)
        a2 = np.abs(z_mat) ** 2 + 1e-18
        d2[i, 0] = np.imag(np.conj(z_mat) * np.fft.ifft2(s_mat * (1j * 2.0 * np.pi * fx))) / a2 / (2.0 * np.pi) - g2[i, 0]
        d2[i, 1] = np.imag(np.conj(z_mat) * np.fft.ifft2(s_mat * (1j * 2.0 * np.pi * fy))) / a2 / (2.0 * np.pi) - g2[i, 1]

    bfull = -np.einsum("mi,inx...->mnx...", np.linalg.inv(g2), d2)
    bfull = 0.5 * (bfull + bfull.transpose(1, 0, 2, 3))
    thr = math.radians(a1p)
    rot_r = np.array([[math.cos(thr), math.sin(thr)], [-math.sin(thr), math.cos(thr)]])
    er = np.einsum("ik,kl...,jl->ij...", rot_r, bfull, rot_r)

    valid_mask = binary_fill_holes(binary_erosion(strip_msk, iterations=10))
    lab2, n2 = label(valid_mask)
    if n2 > 1:
        sz = np.bincount(lab2.ravel())
        sz[0] = 0
        valid_mask = lab2 == sz.argmax()

    out = {
        "valid_mask": valid_mask,
        "pixel_size_nm": np.float64(PIXEL_SIZE_NM),
        "rotation_deg": np.float64(theta),
    }
    for name, (i, j) in (("xx", (0, 0)), ("yy", (1, 1)), ("xy", (0, 1))):
        field = gaussian_filter(er[i, j], 60.0) * 100.0
        field = field - field[valid_mask].mean()
        out[f"e{name}_pct"] = field.astype(np.float32)
        vals = field[valid_mask]
        print(f"eps_{name}: rms={np.sqrt(np.mean(vals ** 2)):.5f}% (valid={int(valid_mask.sum())})")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out)
    print(f"Wrote {out_npz}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GPA strain fields from HRTEM lattice image.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/structure/tem_eds_gpa/hrtem_lattice.tif"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/structure/tem_eds_gpa/gpa_strain_fields.npz"),
    )
    args = parser.parse_args()
    compute_gpa(args.input, args.output)


if __name__ == "__main__":
    main()

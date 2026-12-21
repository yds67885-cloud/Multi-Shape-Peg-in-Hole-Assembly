"""Rotation scoring reused from the original Perception2 implementation."""

import math

import cv2
import numpy as np


def get_largest_contour(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea) if cnts else None


def reconstruct_hole_contour(cnt, top_limit):
    """重构孔轮廓：取下半部分路径，并在 y=top_limit 处封顶"""
    pts = cnt.reshape(-1, 2)
    if cv2.contourArea(cnt, oriented=True) < 0:
        pts = pts[::-1]

    x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
    min_indices = np.where(pts[:, 0] == x_min)[0]
    max_indices = np.where(pts[:, 0] == x_max)[0]
    idx_min = min_indices[np.argmin(pts[min_indices, 1])]
    idx_max = max_indices[np.argmin(pts[max_indices, 1])]

    if idx_min <= idx_max:
        path1 = pts[idx_min:idx_max + 1]
        path2 = np.vstack([pts[idx_max:], pts[:idx_min + 1]])
    else:
        path1 = np.vstack([pts[idx_min:], pts[:idx_max + 1]])
        path2 = pts[idx_max:idx_min + 1]

    bottom_path = path1 if np.mean(path1[:, 1]) > np.mean(path2[:, 1]) else path2
    if bottom_path[0, 0] > bottom_path[-1, 0]:
        bottom_path = bottom_path[::-1]

    y_top = int(top_limit)
    new_pts = np.vstack([bottom_path, [x_max, y_top], [x_min, y_top]])
    return new_pts.reshape(-1, 1, 2).astype(np.int32)


def Mask(msk, contour, y_range, x_padding=1, y_padding=1):
    """根据Y区间和轮廓生成裁剪图和掩码"""
    y_start, y_end = int(y_range[0]), int(y_range[1])
    pts = contour.reshape(-1, 2)
    pts_in_band = pts[(pts[:, 1] >= y_start - 1) & (pts[:, 1] <= y_end + 1)]

    if pts_in_band.size > 0:
        x_min, x_max = int(pts_in_band[:, 0].min()), int(pts_in_band[:, 0].max())
    else:
        x, y, w, h = cv2.boundingRect(contour)
        x_min, x_max = x, x + w - 1

    h_img, w_img = msk.shape[:2]
    x0 = max(0, x_min - x_padding)
    x1 = min(w_img, x_max + x_padding)
    y0 = max(0, y_start - y_padding)
    y1 = min(h_img, y_end + y_padding)

    if y1 <= y0 or x1 <= x0:
        return None

    crop = msk[y0:y1, x0:x1].copy()
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    # --- 关键：把轮廓平移到 crop 坐标并填充 ---
    if contour is not None:
        shifted_cnt = contour.copy()
        shifted_cnt[:, :, 0] -= x0
        shifted_cnt[:, :, 1] -= y0
        cv2.drawContours(mask, [shifted_cnt], -1, 255, thickness=-1)

    return mask


def compute_ratio(mask_hole, foreground_mask, h_interval):
    """
    输入掩码和原图，执行轮廓分析、裁剪、重构和对齐计算。
    返回计算结果字典，不包含任何绘图代码。
    """
    # --- 2. 轴处理 ---
    shaft_cnt = get_largest_contour(foreground_mask)
    if shaft_cnt is None:
        return 0

    pts_shaft = shaft_cnt.reshape(-1, 2)
    y_max_shaft = np.max(pts_shaft[:, 1])
    # 轴的上界计算依赖于孔的高度 h_interval
    top_limit_shaft = max(0, int(y_max_shaft - h_interval))

    # 裁剪轴
    mask_shaft = Mask(
        foreground_mask, shaft_cnt, (top_limit_shaft, y_max_shaft)
    )

    # --- 3. 对齐计算 (Alignment) ---
    h_target, w_target = mask_hole.shape
    # 将轴掩码 resize 到与孔掩码相同高度
    mask_shaft_resized = cv2.resize(mask_shaft, (mask_shaft.shape[1], h_target), interpolation=cv2.INTER_AREA)

    bin_hole = (mask_hole > 0).astype(np.uint8)
    bin_shaft = (mask_shaft_resized > 0).astype(np.uint8)

    w_hole = bin_hole.shape[1]
    w_shaft = bin_shaft.shape[1]

    # 确定宽/窄图逻辑
    if w_shaft > w_hole:
        wide, narrow, w_w, w_n = bin_shaft, bin_hole, w_shaft, w_hole
    else:
        wide, narrow, w_w, w_n = bin_hole, bin_shaft, w_hole, w_shaft

    # 滑动窗口查找最佳匹配
    best_overlap = 0
    best_shift = 0
    for dx in range(w_w - w_n + 1):
        section = wide[:, dx:dx + w_n]
        overlap = np.sum(section & narrow)
        if overlap > best_overlap:
            best_overlap = overlap
            best_shift = dx

    overlap_ratio = best_overlap / max(np.sum(bin_hole), np.sum(bin_shaft))

    # 返回结果字典
    return overlap_ratio


def get_bottom_profile(mask, trim_ratio=0.2, median_ksize=5):
    profile = {}
    for x in range(mask.shape[1]):
        rows = np.where(mask[:, x] > 0)[0]
        if len(rows) > 0:
            profile[x] = int(rows.max())

    if not profile:
        return {}

    # ── 去掉左右 20% 列 ──
    cols = sorted(profile.keys())
    n = len(cols)
    cut = int(n * trim_ratio)
    keep_cols = set(cols[cut: n - cut])
    profile = {col: y for col, y in profile.items() if col in keep_cols}

    if not profile:
        return {}

    # ── 只保留接近 y_max 的列 ──
    y_max = max(profile.values())
    y_thresh = y_max - mask.shape[0] * 0.15
    profile = {col: y for col, y in profile.items() if y >= y_thresh}

    if not profile:
        return {}

    # ── 中值滤波：对连续列的 y 值做滑窗中值，去除跳变噪声 ──
    cols_sorted = sorted(profile.keys())
    y_vals = np.array([profile[c] for c in cols_sorted], dtype=np.float32)

    # 用 opencv 1D 中值滤波（需要偶数长度补丁）
    half_k = median_ksize // 2
    y_smoothed = []
    for i in range(len(y_vals)):
        lo = max(0, i - half_k)
        hi = min(len(y_vals), i + half_k + 1)
        y_smoothed.append(int(np.median(y_vals[lo:hi])))

    profile = {c: y for c, y in zip(cols_sorted, y_smoothed)}

    return profile


def compute_bottom_contour_diff(hole_mask, shaft_mask_100, *, preview=None):
    prof_hole = get_bottom_profile(hole_mask, trim_ratio=0.10)
    prof_shaft = get_bottom_profile(shaft_mask_100, trim_ratio=0.10)

    if not prof_hole or not prof_shaft:
        return None

    # ── x 对齐：最右侧列对齐 ──
    x_right_hole  = max(prof_hole.keys())
    x_right_shaft = max(prof_shaft.keys())
    dx = x_right_shaft - x_right_hole
    prof_shaft_aligned = {col - dx: y for col, y in prof_shaft.items()}

    # ── y 对齐：最右侧点 y 也对齐（消除绝对高度差）──
    y_right_hole  = prof_hole[x_right_hole]
    y_right_shaft = prof_shaft[x_right_shaft]
    dy = y_right_shaft - y_right_hole
    prof_shaft_aligned = {col: y - dy for col, y in prof_shaft_aligned.items()}

    # ── 公共列，从右端起取 min(n_hole, n_shaft) 个 ──
    common_cols = sorted(
        set(prof_hole.keys()) & set(prof_shaft_aligned.keys()),
        reverse=True
    )
    n = min(len(prof_hole), len(prof_shaft_aligned))
    common_cols = common_cols[:n]

    if not common_cols:
        return None

    # ── 平均差值，此时量级应与可视化一致（个位数像素）──
    mean_diff = np.mean([prof_shaft_aligned[c] - prof_hole[c] for c in common_cols])

    if preview is not None:
        preview([(c, prof_hole[c]) for c in common_cols],
                [(c, prof_shaft_aligned[c]) for c in common_cols])
    return mean_diff, len(common_cols)


def rotation_observation(hole, shaft, *, preview=None):
    """Score a full shaft mask without modifying it for centroid guidance."""
    contour = get_largest_contour(hole)
    if contour is None or not np.any(shaft):
        return None
    rows = contour[:, 0, 1]
    low, high = int(rows.min()), int(rows.max())
    height = high - low
    half_top = max(0, int(high - 0.5 * height))
    half_contour = reconstruct_hole_contour(contour, half_top)
    half = Mask(hole, half_contour, (half_top, high))
    if half is None or not np.any(half):
        return None

    whole = np.zeros_like(hole, dtype=np.uint8)
    cv2.drawContours(whole, [reconstruct_hole_contour(contour, low)], -1, 1, -1)
    clipped = shaft > 0
    clipped[:low] = False
    region = whole > 0
    overlap = np.count_nonzero(region & clipped) / max(region.sum(), clipped.sum())
    diff = compute_bottom_contour_diff(whole, clipped, preview=preview)
    m = cv2.moments(clipped.astype(np.uint8))
    return {
        "overlap": float(overlap),
        "coarse_score": float(compute_ratio(half, shaft, height)),
        "contour_diff": float(diff[0]) if diff is not None else None,
        "contour_columns": int(diff[1]) if diff is not None else 0,
        "coarse_ready": bool(m["m00"] and abs(m["m10"]/m["m00"] - 200) <= 40
                             and overlap >= 0.1),
    }


def coarse_scan():
    """Yield legacy commands and receive fresh scores after each settled move."""
    scores = []
    command = "rotate_reset_min"
    for _ in range(31):
        score = yield command
        if score is None or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Missing or invalid settled rotation score")
        scores.append(score)
        command = "rotate_add"
    best = max(range(len(scores)), key=scores.__getitem__)
    for _ in range(30 - best):
        yield "rotate_dec"
    yield "rotate_finish"
    return best - 15

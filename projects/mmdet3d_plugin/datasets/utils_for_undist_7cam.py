import copy

import cv2
import math
import numpy as np
import torch

from projects.mmdet3d_plugin.core.box3d import *


def box3d_to_corners(box3d):
    if isinstance(box3d, torch.Tensor):
        box3d = box3d.detach().cpu().numpy()
    corners_norm = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)
    corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
    # use relative origin [0.5, 0.5, 0]
    corners_norm = corners_norm - np.array([0.5, 0.5, 0.5])
    corners = box3d[:, None, [W, L, H]] * corners_norm.reshape([1, 8, 3])

    # rotate around z axis
    rot_cos = np.cos(box3d[:, YAW])
    rot_sin = np.sin(box3d[:, YAW])
    rot_mat = np.tile(np.eye(3)[None], (box3d.shape[0], 1, 1))
    rot_mat[:, 0, 0] = rot_cos
    rot_mat[:, 0, 1] = -rot_sin
    rot_mat[:, 1, 0] = rot_sin
    rot_mat[:, 1, 1] = rot_cos
    corners = (rot_mat[:, None] @ corners[..., None]).squeeze(axis=-1)
    corners += box3d[:, None, :3]
    return corners


def plot_rect3d_on_img(
    img, num_rects, rect_corners, color=(0, 255, 0), thickness=1
):
    """Plot the boundary lines of 3D rectangular on 2D images.

    Args:
        img (numpy.array): The numpy array of image.
        num_rects (int): Number of 3D rectangulars.
        rect_corners (numpy.array): Coordinates of the corners of 3D
            rectangulars. Should be in the shape of [num_rect, 8, 2].
        color (tuple[int], optional): The color to draw bboxes.
            Default: (0, 255, 0).
        thickness (int, optional): The thickness of bboxes. Default: 1.
    """
    line_indices = (
        (0, 1),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 5),
        (3, 2),
        (3, 7),
        (4, 5),
        (4, 7),
        (2, 6),
        (5, 6),
        (6, 7),
    )
    h, w = img.shape[:2]

    def _as_color(c):
        if c is None:
            return (0, 255, 0)
        if isinstance(c, torch.Tensor):
            c = c.detach().cpu().numpy()
        if isinstance(c, np.ndarray):
            c = c.reshape(-1).tolist()
        if isinstance(c, (list, tuple)) and len(c) >= 3:
            return (int(c[0]), int(c[1]), int(c[2]))
        return (0, 255, 0)

    def _pick_color(idx):
        c = color
        if isinstance(c, torch.Tensor):
            c = c.detach().cpu().numpy()
        if isinstance(c, np.ndarray):
            if c.ndim == 2 and c.shape[0] > 0 and c.shape[1] >= 3:
                return _as_color(c[min(idx, c.shape[0] - 1)])
            return _as_color(c)
        if isinstance(c, (list, tuple)):
            if len(c) >= 3 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in c[:3]):
                return _as_color(c)
            if len(c) > 0:
                return _as_color(c[min(idx, len(c) - 1)])
        return _as_color(c)

    for i in range(num_rects):
        corners = np.clip(rect_corners[i], -1e4, 1e5).astype(np.int32)
        c = _pick_color(i)
        for start, end in line_indices:
            if (
                (corners[start, 1] >= h or corners[start, 1] < 0)
                or (corners[start, 0] >= w or corners[start, 0] < 0)
            ) and (
                (corners[end, 1] >= h or corners[end, 1] < 0)
                or (corners[end, 0] >= w or corners[end, 0] < 0)
            ):
                continue
            cv2.line(
                img,
                (corners[start, 0], corners[start, 1]),
                (corners[end, 0], corners[end, 1]),
                c,
                thickness,
                cv2.LINE_AA,
            )

    return img.astype(np.uint8)


def draw_lidar_bbox3d_on_img(
    bboxes3d, raw_img, lidar2img_rt, img_metas=None, color=(0, 255, 0), thickness=1
):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (:obj:`LiDARInstance3DBoxes`):
            3d bbox in lidar coordinate system to visualize.
        raw_img (numpy.array): The numpy array of image.
        lidar2img_rt (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        img_metas (dict): Useless here.
        color (tuple[int], optional): The color to draw bboxes.
            Default: (0, 255, 0).
        thickness (int, optional): The thickness of bboxes. Default: 1.
    """
    img = raw_img.copy()
    # corners_3d = bboxes3d.corners
    corners_3d = box3d_to_corners(bboxes3d)
    num_bbox = corners_3d.shape[0]
    pts_4d = np.concatenate(
        [corners_3d.reshape(-1, 3), np.ones((num_bbox * 8, 1))], axis=-1
    )
    lidar2img_rt = copy.deepcopy(lidar2img_rt).reshape(4, 4)
    if isinstance(lidar2img_rt, torch.Tensor):
        lidar2img_rt = lidar2img_rt.cpu().numpy()
    pts_2d = pts_4d @ lidar2img_rt.T

    pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=1e5)
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    imgfov_pts_2d = pts_2d[..., :2].reshape(num_bbox, 8, 2)

    return plot_rect3d_on_img(img, num_bbox, imgfov_pts_2d, color, thickness)

### for distortion vis

def project_lidar_to_image(points_3d, lidar2cam, K):
    """
    将 LiDAR 点投影到带畸变的图像平面 (与 OpenCV projectPoints 对齐)

    Args:
        points_3d:   (N, 3) LiDAR 坐标系下的点
        lidar2cam:   (4, 4) LiDAR -> Camera 变换矩阵
        K:           (3, 3) 相机内参
        dist_coeffs: (8,)   [k1,k2,p1,p2,k3,k4,k5,k6]

    Returns:
        pts_2d: (N, 2) 像素坐标
    """

    if isinstance(lidar2cam, torch.Tensor):
        lidar2cam = lidar2cam.cpu().numpy()
    if isinstance(K, torch.Tensor):
        K = K.cpu().numpy()
    # --- LiDAR -> Camera ---
    N = points_3d.shape[0]
    pts_homo = np.concatenate([points_3d, np.ones((N, 1))], axis=-1)  # (N,4)
    pts_cam = pts_homo @ lidar2cam.T
    x_c, y_c, z_c = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    z_c = np.clip(z_c, 1e-10, None)

    # --- 归一化平面 ---
    x = x_c / z_c
    y = y_c / z_c

    # --- 相机内参投影 ---
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * x + cx
    v = fy * y + cy

    pts_2d = np.stack([u, v], axis=-1)
    return pts_2d


def draw_lidar_bbox3d_on_img(
    bboxes3d, raw_img, lidar2cam, K,
    img_metas=None,
    color=(0, 255, 0),
    thickness=1,
    instance_ids=None,
    draw_ids=False,
    id_prefix="ID:",
    font_scale=0.9,
    font_thickness=2,
):
    """
    在带畸变的图像上绘制 LiDAR 3D BBox
    Args:
        bboxes3d:   LiDARInstance3DBoxes 或 (M, 7)
        raw_img:    numpy.array 图像
        lidar2cam:  (4,4) LiDAR->Camera
        K:          (3,3) 内参
        dist_coeffs:(8,) 畸变参数
    """
    img = raw_img.copy()
    corners_3d = box3d_to_corners(bboxes3d)  # (M, 8, 3)
    num_bbox = corners_3d.shape[0]

    # flatten (M*8, 3)
    pts_3d = corners_3d.reshape(-1, 3)
    pts_2d = project_lidar_to_image(pts_3d, lidar2cam, K)

    imgfov_pts_2d = pts_2d.reshape(num_bbox, 8, 2)

    img = plot_rect3d_on_img(img, num_bbox, imgfov_pts_2d, color, thickness)

    if draw_ids and instance_ids is not None and len(instance_ids) >= num_bbox:
        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def _pick_color(idx):
            c = color
            if isinstance(c, torch.Tensor):
                c = c.detach().cpu().numpy()
            if isinstance(c, np.ndarray):
                if c.ndim == 2 and c.shape[0] > 0 and c.shape[1] >= 3:
                    c = c[min(idx, c.shape[0] - 1)]
                c = c.reshape(-1).tolist()
            if isinstance(c, (list, tuple)):
                if len(c) >= 3 and all(
                    isinstance(x, (int, float, np.integer, np.floating)) for x in c[:3]
                ):
                    return (int(c[0]), int(c[1]), int(c[2]))
                if len(c) > 0:
                    picked = c[min(idx, len(c) - 1)]
                    if isinstance(picked, np.ndarray):
                        picked = picked.reshape(-1).tolist()
                    if isinstance(picked, (list, tuple)) and len(picked) >= 3:
                        return (int(picked[0]), int(picked[1]), int(picked[2]))
            return (0, 255, 0)

        for i in range(num_bbox):
            pts = imgfov_pts_2d[i]
            xmin = float(np.min(pts[:, 0]))
            xmax = float(np.max(pts[:, 0]))
            ymin = float(np.min(pts[:, 1]))
            ymax = float(np.max(pts[:, 1]))
            # Skip if completely off-screen.
            if xmax < 0 or xmin >= w or ymax < 0 or ymin >= h:
                continue

            tid = int(instance_ids[i])
            label = f"{id_prefix}{tid}"
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            x = int(max(2, min(w - tw - 2, xmin)))
            y = int(max(th + 2, min(h - 2, ymin)))

            # Background rectangle for readability.
            bg0 = (x - 2, y - th - 2)
            bg1 = (x + tw + 2, y + 2)
            cv2.rectangle(img, bg0, bg1, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)

            # White text with a thin colored outline.
            c = _pick_color(i)
            cv2.putText(
                img,
                label,
                (x, y),
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                label,
                (x, y),
                font,
                font_scale,
                c,
                max(1, font_thickness - 1),
                cv2.LINE_AA,
            )

    return img

###



def draw_points_on_img(points, img, lidar2img_rt, color=(0, 255, 0), circle=4):
    img = img.copy()
    N = points.shape[0]
    points = points.cpu().numpy()
    lidar2img_rt = copy.deepcopy(lidar2img_rt).reshape(4, 4)
    if isinstance(lidar2img_rt, torch.Tensor):
        lidar2img_rt = lidar2img_rt.cpu().numpy()
    pts_2d = (
        np.sum(points[:, :, None] * lidar2img_rt[:3, :3], axis=-1)
        + lidar2img_rt[:3, 3]
    )
    pts_2d[..., 2] = np.clip(pts_2d[..., 2], a_min=1e-5, a_max=1e5)
    pts_2d = pts_2d[..., :2] / pts_2d[..., 2:3]
    pts_2d = np.clip(pts_2d, -1e4, 1e4).astype(np.int32)

    for i in range(N):
        for point in pts_2d[i]:
            if isinstance(color[0], int):
                color_tmp = color
            else:
                color_tmp = color[i]
            cv2.circle(img, point.tolist(), circle, color_tmp, thickness=-1)
    return img.astype(np.uint8)


def draw_lidar_bbox3d_on_bev(
    bboxes_3d,
    bev_size,
    bev_range=200,
    color=(255, 0, 0),
    thickness=3,
    draw_grid=True,
    instance_ids=None,
    text=True,
    instance_texts=None,
):
    if isinstance(bev_size, (list, tuple)):
        bev_h, bev_w = bev_size
    else:
        bev_h, bev_w = bev_size, bev_size
    # white background for readability
    bev = np.ones([bev_h, bev_w, 3], dtype=np.uint8) * 255

    marking_color = (200, 200, 200)
    # `bev_range` is radius in meters: visible area is x,y in [-R, +R]
    bev_resolution = (2.0 * bev_range) / bev_h
    center = (int(bev_w / 2), int(bev_h / 2))

    if draw_grid:
        for cir in range(int(bev_range / 10)):
            cv2.circle(
                bev,
                center,
                int((cir + 1) * 10 / bev_resolution),
                marking_color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        # cross lines
        cv2.line(
            bev,
            (0, center[1]),
            (bev_w, center[1]),
            marking_color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        cv2.line(
            bev,
            (center[0], 0),
            (center[0], bev_h),
            marking_color,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    # coordinate axes arrows (X right, Y front)
    axis_color = (110, 110, 110)
    axis_len = int(min(bev_w, bev_h) * 0.12)
    cv2.arrowedLine(
        bev,
        center,
        (center[0], center[1] - axis_len),
        axis_color,
        2,
        cv2.LINE_AA,
        0,
        0.25,
    )
    cv2.putText(
        bev,
        "Front (Y+)",
        (center[0] - 45, max(20, center[1] - axis_len - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        axis_color,
        2,
        cv2.LINE_AA,
    )
    cv2.arrowedLine(
        bev,
        center,
        (center[0] + axis_len, center[1]),
        axis_color,
        2,
        cv2.LINE_AA,
        0,
        0.25,
    )
    cv2.putText(
        bev,
        "Right (X+)",
        (min(bev_w - 160, center[0] + axis_len + 10), center[1] + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        axis_color,
        2,
        cv2.LINE_AA,
    )

    label_boxes = []
    if len(bboxes_3d) != 0:
        corners_3d = box3d_to_corners(bboxes_3d)
        # footprint corners in CCW order to avoid bow-tie polygons
        bev_corners = corners_3d[:, [0, 4, 7, 3]][..., [0, 1]]
        xs = bev_corners[..., 0] / bev_resolution + center[0]
        ys = -bev_corners[..., 1] / bev_resolution + center[1]

        if isinstance(bboxes_3d, torch.Tensor):
            box_data = bboxes_3d.detach().cpu().numpy()
        else:
            box_data = np.asarray(bboxes_3d)

        for obj_idx, (x, y) in enumerate(zip(xs, ys)):
            tmp = color
            c = color
            if isinstance(c, torch.Tensor):
                c = c.detach().cpu().numpy()
            if isinstance(c, np.ndarray):
                if c.ndim == 2 and c.shape[0] > 0 and c.shape[1] >= 3:
                    tmp = tuple(int(v) for v in c[min(obj_idx, c.shape[0] - 1), :3])
                elif c.ndim == 1 and c.shape[0] >= 3:
                    tmp = tuple(int(v) for v in c[:3])
            elif isinstance(c, (list, tuple)):
                if len(c) >= 3 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in c[:3]):
                    tmp = tuple(int(v) for v in c[:3])
                elif len(c) > 0:
                    picked = c[min(obj_idx, len(c) - 1)]
                    if isinstance(picked, np.ndarray):
                        picked = picked.reshape(-1).tolist()
                    if isinstance(picked, (list, tuple)) and len(picked) >= 3:
                        tmp = tuple(int(v) for v in picked[:3])

            poly = np.stack([x, y], axis=-1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                bev, [poly], True, tmp, thickness=thickness, lineType=cv2.LINE_AA
            )

            # center + heading arrow inside box
            if box_data.shape[1] >= 7:
                cx, cy = float(box_data[obj_idx, X]), float(box_data[obj_idx, Y])
                w, l = float(box_data[obj_idx, W]), float(box_data[obj_idx, L])
                yaw = float(box_data[obj_idx, YAW])

                center_px = (
                    int(cx / bev_resolution + center[0]),
                    int(-cy / bev_resolution + center[1]),
                )

                # Heading direction: align to vehicle front.
                heading_vec = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
                arrow_len_m = max(1.5, min(8.0, max(w, l) * 0.5))
                front_px = (
                    int((cx + heading_vec[0] * arrow_len_m) / bev_resolution + center[0]),
                    int(-(cy + heading_vec[1] * arrow_len_m) / bev_resolution + center[1]),
                )

                # heading color should align with bbox color
                outline = (0, 0, 0)
                cv2.circle(bev, center_px, 4, outline, -1, lineType=cv2.LINE_AA)
                cv2.circle(bev, center_px, 3, tmp, -1, lineType=cv2.LINE_AA)
                cv2.arrowedLine(
                    bev,
                    center_px,
                    front_px,
                    outline,
                    4,
                    cv2.LINE_AA,
                    0,
                    0.35,
                )
                cv2.arrowedLine(
                    bev,
                    center_px,
                    front_px,
                    tmp,
                    2,
                    cv2.LINE_AA,
                    0,
                    0.35,
                )

            if text:
                label_text = None
                if instance_texts is not None and obj_idx < len(instance_texts):
                    label_text = str(instance_texts[obj_idx])
                elif instance_ids is not None:
                    tid = int(instance_ids[obj_idx])
                    label_text = f"ID:{tid}"

                if not label_text:
                    continue
                xmin, xmax = x.min(), x.max()
                ymin, ymax = y.min(), y.max()
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7  # larger for readability
                font_thick = 2
                (tw, th), _ = cv2.getTextSize(
                    label_text, font, font_scale, font_thick
                )

                # candidate placements: above, below, left, right (with margin)
                margin = 6
                candidates = [
                    (int((xmin + xmax) / 2 - tw / 2), int(ymin - margin)),               # above
                    (int((xmin + xmax) / 2 - tw / 2), int(ymax + th + margin)),          # below
                    (int(xmin - tw - margin), int((ymin + ymax) / 2 + th / 2)),          # left
                    (int(xmax + margin), int((ymin + ymax) / 2 + th / 2)),               # right
                ]

                # AABB overlap check
                def overlaps(r1, r2):
                    return not (
                        r1[2] < r2[0]
                        or r1[0] > r2[2]
                        or r1[3] < r2[1]
                        or r1[1] > r2[3]
                    )

                bbox_rect = (xmin, ymin, xmax, ymax)
                chosen = None
                for ax, ay in candidates:
                    # clamp within canvas
                    ax = max(2, min(ax, bev_w - tw - 2))
                    ay = max(th + 2, min(ay, bev_h - 2))
                    rect = (ax - 2, ay - th - 2, ax + tw + 2, ay + 2)
                    # avoid covering box and other labels
                    if overlaps(rect, bbox_rect):
                        continue
                    if any(overlaps(rect, lb) for lb in label_boxes):
                        continue
                    chosen = (ax, ay, rect)
                    break
                if chosen is None:
                    # fallback: below with clamp
                    ax = max(2, min(int((xmin + xmax) / 2 - tw / 2), bev_w - tw - 2))
                    ay = max(th + 2, min(int(ymax + th + margin), bev_h - 2))
                    rect = (ax - 2, ay - th - 2, ax + tw + 2, ay + 2)
                    chosen = (ax, ay, rect)

                label_boxes.append(chosen[2])
                ax, ay, rect = chosen
                cv2.rectangle(
                    bev,
                    (int(rect[0]), int(rect[1])),
                    (int(rect[2]), int(rect[3])),
                    (255, 255, 255),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                cv2.putText(
                    bev,
                    label_text,
                    (ax, ay),
                    font,
                    font_scale,
                    tmp,
                    font_thick,
                    cv2.LINE_AA,
                )
    return bev.astype(np.uint8)


def _render_bev_side_panel(
    panel_h,
    panel_w,
    items=None,
    title=None,
    bg_color=(255, 255, 255),
):
    panel = np.ones((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:] = bg_color

    if panel_w <= 0 or panel_h <= 0:
        return panel, 0

    if not items:
        return panel, 0

    font = cv2.FONT_HERSHEY_SIMPLEX
    x_pad = 10
    y = 30
    line_step = 32

    if title:
        cv2.putText(
            panel,
            str(title),
            (x_pad, y),
            font,
            0.95,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        y += int(line_step * 1.2)

    def _wrap_text(text, max_width_px, font_scale, thickness):
        text = str(text)
        if max_width_px <= 10:
            return [text]
        words = text.split(" ")
        lines = []
        cur = ""
        for w in words:
            cand = w if not cur else (cur + " " + w)
            (tw, _), _ = cv2.getTextSize(cand, font, font_scale, thickness)
            if tw <= max_width_px:
                cur = cand
                continue
            if cur:
                lines.append(cur)
                cur = w
            else:
                # single long token: hard-split by characters
                piece = ""
                for ch in w:
                    cand2 = piece + ch
                    (tw2, _), _ = cv2.getTextSize(cand2, font, font_scale, thickness)
                    if tw2 <= max_width_px or not piece:
                        piece = cand2
                    else:
                        lines.append(piece)
                        piece = ch
                cur = piece
        if cur:
            lines.append(cur)
        return lines

    font_scale = 0.85  # >= 1.5x of previous 0.55
    outline_thick = 4
    text_thick = 2
    swatch_w = 14
    swatch_gap = 10
    text_x = x_pad + swatch_w + swatch_gap
    max_text_w = max(10, panel_w - text_x - 8)

    rendered = 0
    for color, text in items:
        if y + line_step > panel_h - 6:
            break
        if color is None:
            color = (0, 0, 0)
        if isinstance(color, np.ndarray):
            color = tuple(int(x) for x in color.tolist())
        color = tuple(int(x) for x in color)

        text_lines = _wrap_text(text, max_text_w, font_scale, text_thick)
        if not text_lines:
            continue

        # swatch aligned with first line
        sw0 = (x_pad, y - int(line_step * 0.7))
        sw1 = (x_pad + swatch_w, y - int(line_step * 0.2))
        cv2.rectangle(panel, sw0, sw1, color, thickness=-1, lineType=cv2.LINE_AA)

        for li, line in enumerate(text_lines):
            if y + line_step > panel_h - 6:
                break
            draw_x = text_x if li == 0 else text_x
            cv2.putText(
                panel,
                line,
                (draw_x, y),
                font,
                font_scale,
                (0, 0, 0),
                outline_thick,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                line,
                (draw_x, y),
                font,
                font_scale,
                color,
                text_thick,
                cv2.LINE_AA,
            )
            y += line_step
        rendered += 1

    if rendered < len(items) and y + line_step <= panel_h - 6:
        cv2.putText(
            panel,
            f"... ({len(items) - rendered} more)",
            (x_pad, min(panel_h - 8, y)),
            font,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return panel, rendered


def arrange_images(
    bev,
    vis_imgs,
    rotate_bev=True,
    left_panel_items=None,
    left_panel_title=None,
):
    """
    九宫格版本：BEV 在最上面，下方 3x3（7 张图 + 占位）
    布局（row-major）：
    [0] BACK_LEFT   [1] BACK        [2] BACK_RIGHT
    [3] FRONT_LEFT  [4] FRONT       [5] FRONT_RIGHT
    [6] (empty)     [7] FRONT_LONG  [8] (empty)
    """
    if rotate_bev:
        bev = cv2.rotate(bev, cv2.ROTATE_180)

    H, W_total, _ = vis_imgs.shape
    num_imgs = 7
    H_bev, W_bev, _ = bev.shape

    if W_total % num_imgs == 0:
        W_single = W_total // num_imgs
    else:
        W_single = 704

    # 拆分图片
    imgs = [vis_imgs[:, i*W_single:(i+1)*W_single, :] for i in range(num_imgs)]

    # 占位图
    placeholder = np.zeros((H, W_single, 3), dtype=np.uint8)

    # 映射到 3x3 九宫格（调整列对调：第1行和第2行的第1、3列交换）
    slots = [placeholder for _ in range(9)]
    def set_slot(pos, idx):
        if idx < len(imgs):
            slots[pos] = imgs[idx]

    # 索引对应：0 FRONT,1 FRONT_LONG,2 FRONT_LEFT,3 BACK,4 BACK_LEFT,5 FRONT_RIGHT,6 BACK_RIGHT
    # 原布局:
    # row0: [BACK_LEFT, FRONT_LONG, BACK_RIGHT]
    # row1: [FRONT_LEFT, FRONT, FRONT_RIGHT]
    # 交换 row0 col1<->row1 col1 以及 row0 col3<->row1 col3
    set_slot(0, 2)  # row0 col0: FRONT_LEFT (swap with BACK_LEFT)
    set_slot(1, 1)  # row0 col1: FRONT_LONG (unchanged)
    set_slot(2, 5)  # row0 col2: FRONT_RIGHT (swap with BACK_RIGHT)

    set_slot(3, 4)  # row1 col0: BACK_LEFT
    set_slot(4, 0)  # row1 col1: FRONT
    set_slot(5, 6)  # row1 col2: BACK_RIGHT

    set_slot(7, 3)  # row2 col1: BACK (move to bottom middle)

    # 创建画布：BEV行 + 3行九宫格
    canvas_H = H_bev + H * 3
    canvas_W = W_single * 3
    canvas = np.zeros((canvas_H, canvas_W, 3), dtype=np.uint8)

    # 放 BEV，居中
    y0 = 0
    x0 = (canvas_W - W_bev) // 2
    if x0 < 0:
        new_w = canvas_W
        new_h = max(1, int(H_bev * (new_w / max(1, W_bev))))
        bev = cv2.resize(bev, (new_w, new_h))
        H_bev, W_bev, _ = bev.shape
        x0 = 0
    canvas[y0:y0 + H_bev, x0:x0 + W_bev] = bev

    # Optional: side panels in the empty area beside BEV (when BEV is centered).
    rendered_left = 0
    if left_panel_items:
        if x0 > 0:
            left_panel, rendered_left = _render_bev_side_panel(
                panel_h=H_bev,
                panel_w=x0,
                items=left_panel_items,
                title=left_panel_title,
            )
            canvas[y0:y0 + H_bev, 0:x0] = left_panel

        remaining = left_panel_items[rendered_left:]
        right_x0 = x0 + W_bev
        right_w = max(0, canvas_W - right_x0)
        if remaining and right_w > 0:
            right_title = (
                f"{left_panel_title} (cont.)" if left_panel_title else None
            )
            right_panel, _rendered_right = _render_bev_side_panel(
                panel_h=H_bev,
                panel_w=right_w,
                items=remaining,
                title=right_title,
            )
            canvas[y0:y0 + H_bev, right_x0:canvas_W] = right_panel

    # 放九宫格
    base_y = H_bev
    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            y = base_y + r * H
            x = c * W_single
            canvas[y:y + H, x:x + W_single] = slots[idx]

    return canvas




def draw_lidar_bbox3d(
    bboxes_3d,
    imgs,
    lidar2cams,
    Ks,
    color=(255, 0, 0),
    img_thickness=1,
    img_draw_ids=False,
    img_font_scale=0.9,
    img_font_thickness=2,
    bev_size=(800, 800),
    bev_range=200,
    instance_ids=None,
    text=True,
    instance_texts=None,
    left_panel_items=None,
    left_panel_title=None,
):
    vis_imgs = []
    for i, (img, lidar2cam, K) in enumerate(zip(imgs, lidar2cams, Ks)):
        vis_imgs.append(
            draw_lidar_bbox3d_on_img(
                bboxes_3d,
                img,
                lidar2cam,
                K,
                color=color,
                thickness=img_thickness,
                instance_ids=instance_ids,
                draw_ids=img_draw_ids,
                font_scale=img_font_scale,
                font_thickness=img_font_thickness,
            )
        )

    num_imgs = len(vis_imgs)
    if num_imgs < 4 or num_imgs % 2 != 0:
        vis_imgs = np.concatenate(vis_imgs, axis=1)
    else:
        vis_imgs = np.concatenate([
            np.concatenate(vis_imgs[:num_imgs//2], axis=1),
            np.concatenate(vis_imgs[num_imgs//2:], axis=1)
        ], axis=0)

    bev = draw_lidar_bbox3d_on_bev(
        bboxes_3d,
        bev_size,
        bev_range=bev_range,
        color=color,
        draw_grid=True,
        instance_ids=instance_ids,
        instance_texts=instance_texts,
        text=text,
    )
    vis_imgs = arrange_images(
        bev,
        vis_imgs,
        False,
        left_panel_items=left_panel_items,
        left_panel_title=left_panel_title,
    )
    # vis_imgs = np.concatenate([bev, vis_imgs], axis=1)
    return vis_imgs

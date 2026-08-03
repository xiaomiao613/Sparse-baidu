#!/usr/bin/env python3
"""
Patch an existing BaiduGT-style PKL (dict with key `data_infos`) to re-generate 3D annotations
from `3D_OD/lidar/*.json` for specific fragments.

Why:
  - Training reads 3D GT from PKL `info["annos"]`.
  - If the PKL was generated using labeled.txt/pre_extra and labeled.txt is inaccurate,
    we can patch only affected fragments without regenerating the full PKL.

This script:
  - Loads PKL
  - For each sample whose `fragment_name` is in target fragments:
      - Read `<fragment_path>/3D_OD/lidar/<processed_timestamp>.json`
      - Parse `3d_od.annotations` into `annos.{boxes,names,track_ids,scores}`
      - If `ref_frame == "ego"`: transform boxes/vel/yaw from lidar to ego using
        PKL top-level `fragment_lidar_to_ego[fragment_name]` (7D pose [tx,ty,tz,qx,qy,qz,qw])
      - Optionally write `lidar_pose` from JSON
      - Optionally write `lidar_velocity` from JSON (stored as global [vx,vy,vz])
  - Writes patched PKL (in-place by default) with backup

Usage:
  python tools/patch_baidugt_pkl_force_json.py \
    --pkl /path/to/baiduGT_infos_train.pkl \
    --fragments 20250809_184816 20250810_140407
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import pickle
import shutil
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _quat_xyzw_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    s = 2.0 / n
    x, y, z, w = qx, qy, qz, qw
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float32,
    )


def _pose_vec_to_matrix(vec: Sequence[float]) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).flatten()
    if vec.size != 7:
        raise ValueError(f"expect 7D pose [tx,ty,tz,qx,qy,qz,qw], got len={vec.size}")
    tx, ty, tz, qx, qy, qz, qw = vec.tolist()
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = _quat_xyzw_to_rot(qx, qy, qz, qw)
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
    return T


def _parse_3d_from_json(
    json_data: Dict[str, Any],
    *,
    ref_frame: str,
    lidar_to_ego: Optional[np.ndarray],
) -> Tuple[
    List[List[float]],
    List[str],
    List[int],
    List[float],
    Optional[Sequence[float]],
    Optional[List[float]],
]:
    od = json_data.get("3d_od", {}) or {}
    annos = od.get("annotations", []) or []
    lidar_pose = od.get("lidar_pose", None)
    lv = od.get("lidar_velocity", None)
    lidar_velocity: Optional[List[float]] = None
    if isinstance(lv, dict):
        lidar_velocity = [
            float(lv.get("vx", 0.0)),
            float(lv.get("vy", 0.0)),
            float(lv.get("vz", 0.0)),
        ]
    elif isinstance(lv, (list, tuple)) and len(lv) >= 3:
        lidar_velocity = [float(lv[0]), float(lv[1]), float(lv[2])]

    boxes: List[List[float]] = []
    names: List[str] = []
    track_ids: List[int] = []
    scores: List[float] = []

    for obj in annos:
        loc = obj.get("location", {}) or {}
        size = obj.get("size", {}) or {}
        rot = obj.get("rotation", {}) or {}
        vel = obj.get("velocity", {}) or {}

        x, y, z = float(loc.get("x", 0.0)), float(loc.get("y", 0.0)), float(
            loc.get("z", 0.0)
        )
        l, w, h = float(size.get("l", 0.0)), float(size.get("w", 0.0)), float(
            size.get("h", 0.0)
        )
        yaw = float(rot.get("yaw", 0.0))
        vx, vy, vz = float(vel.get("vx", 0.0)), float(vel.get("vy", 0.0)), float(
            vel.get("vz", 0.0)
        )

        cls_name = str(obj.get("type", "unknown"))
        track_id = int(obj.get("track_id", -1))
        score = float(obj.get("score_3d", 1.0))

        if ref_frame == "ego" and lidar_to_ego is not None:
            p = np.array([x, y, z, 1.0], dtype=np.float32)
            p_e = lidar_to_ego @ p
            x, y, z = float(p_e[0]), float(p_e[1]), float(p_e[2])

            R = lidar_to_ego[:3, :3]
            dir_vec = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32)
            dir_e = R @ dir_vec
            yaw = float(np.arctan2(dir_e[1], dir_e[0]))

            v = np.array([vx, vy, vz], dtype=np.float32)
            v_e = R @ v
            vx, vy, vz = float(v_e[0]), float(v_e[1]), float(v_e[2])

        boxes.append([x, y, z, l, w, h, yaw, vx, vy, vz])
        names.append(cls_name)
        track_ids.append(track_id)
        scores.append(score)

    return boxes, names, track_ids, scores, lidar_pose, lidar_velocity


def _candidate_json_paths(fragment_path: str, processed_ts: Any, timestamp: Any) -> List[str]:
    json_dir = osp.join(fragment_path, "3D_OD", "lidar")
    cands: List[str] = []

    def _add(v: Any):
        try:
            vv = int(v)
        except Exception:
            return
        cands.append(osp.join(json_dir, f"{vv}.json"))
        # common alternate: microseconds->milliseconds frame dir
        cands.append(osp.join(json_dir, f"{vv // 1000}.json"))

    _add(processed_ts)
    _add(timestamp)
    return cands


def _atomic_dump_pickle(obj: Any, out_path: str) -> None:
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Patch BaiduGT PKL annos from 3D_OD JSON.")
    p.add_argument("--pkl", required=True, help="input PKL path (BaiduGT style, with data_infos)")
    p.add_argument(
        "--fragments",
        nargs="+",
        required=True,
        help="fragment_name list (e.g. 20250809_184816 20250810_140407)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="output path (default: overwrite input in-place with backup)",
    )
    p.add_argument(
        "--no-backup",
        action="store_true",
        help="do not create .bak backup (NOT recommended)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="only scan and report counts; do not write file",
    )
    p.add_argument(
        "--patch-lidar-velocity",
        action="store_true",
        help="also write `lidar_velocity` (global [vx,vy,vz]) into each matched sample",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    in_path = osp.abspath(args.pkl)
    out_path = osp.abspath(args.out) if args.out else in_path
    target_fragments = set(args.fragments)

    if not osp.exists(in_path):
        print(f"[patch] ERROR: PKL not found: {in_path}", file=sys.stderr)
        return 2

    t0 = time.time()
    print(f"[patch] load: {in_path}", flush=True)
    with open(in_path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict) or "data_infos" not in data:
        print(
            f"[patch] ERROR: unsupported PKL structure; expect dict with key `data_infos`, got keys={list(data) if isinstance(data, dict) else type(data)}",
            file=sys.stderr,
        )
        return 3

    ref_frame = (data.get("metadata", {}) or {}).get("ref_frame", "ego")
    if ref_frame not in ("ego", "lidar"):
        print(f"[patch] WARN: unknown ref_frame={ref_frame}, treat as lidar", flush=True)
        ref_frame = "lidar"

    fragment_lidar_to_ego = data.get("fragment_lidar_to_ego", {}) or {}
    infos = data.get("data_infos", []) or []

    total = 0
    matched = 0
    patched = 0
    missing_json = 0
    missing_lidar2ego = 0
    parse_fail = 0

    for info in infos:
        total += 1
        frag = info.get("fragment_name")
        if frag not in target_fragments:
            continue
        matched += 1

        fragment_path = info.get("fragment_path")
        if not isinstance(fragment_path, str) or not fragment_path:
            parse_fail += 1
            continue

        lidar_to_ego = None
        if ref_frame == "ego":
            vec = fragment_lidar_to_ego.get(frag)
            if vec is None:
                missing_lidar2ego += 1
            else:
                try:
                    lidar_to_ego = _pose_vec_to_matrix(vec)
                except Exception:
                    missing_lidar2ego += 1

        processed_ts = info.get("processed_timestamp")
        timestamp = info.get("timestamp")
        json_paths = _candidate_json_paths(fragment_path, processed_ts, timestamp)
        json_path = next((p for p in json_paths if osp.exists(p)), None)
        if json_path is None:
            missing_json += 1
            continue

        try:
            with open(json_path, "r", encoding="utf-8") as jf:
                json_data = json.load(jf)
            boxes, names, track_ids, scores, lidar_pose, lidar_velocity = _parse_3d_from_json(
                json_data, ref_frame=ref_frame, lidar_to_ego=lidar_to_ego
            )
            info["annos"] = {
                "boxes": boxes,
                "names": names,
                "track_ids": track_ids,
                "scores": scores,
            }
            if (
                isinstance(lidar_pose, (list, tuple))
                and len(lidar_pose) == 7
            ):
                info["lidar_pose"] = list(lidar_pose)
            if args.patch_lidar_velocity and lidar_velocity is not None:
                info["lidar_velocity"] = list(lidar_velocity)
            patched += 1
        except Exception as e:
            parse_fail += 1
            # keep going; summarize at end
            if parse_fail <= 5:
                print(f"[patch] WARN: parse failed frag={frag} ts={processed_ts}: {e}", flush=True)
            continue

    dt = time.time() - t0
    print(
        f"[patch] scan done in {dt:.1f}s: total={total}, matched={matched}, patched={patched}, "
        f"missing_json={missing_json}, missing_lidar2ego={missing_lidar2ego}, parse_fail={parse_fail}",
        flush=True,
    )

    if args.dry_run:
        return 0

    if patched == 0:
        print("[patch] ERROR: no samples patched; refuse to write output", file=sys.stderr)
        return 4

    if args.patch_lidar_velocity:
        data.setdefault("metadata", {})
        if isinstance(data["metadata"], dict):
            data["metadata"]["has_lidar_velocity"] = True

    if out_path == in_path and not args.no_backup:
        bak_path = f"{in_path}.bak"
        if not osp.exists(bak_path):
            print(f"[patch] backup -> {bak_path}", flush=True)
            shutil.copy2(in_path, bak_path)
        else:
            print(f"[patch] backup exists, skip: {bak_path}", flush=True)

    print(f"[patch] write -> {out_path}", flush=True)
    _atomic_dump_pickle(data, out_path)
    print("[patch] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

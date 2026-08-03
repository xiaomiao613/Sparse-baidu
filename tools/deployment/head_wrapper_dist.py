from __future__ import annotations

import torch
from torch import nn

from projects.mmdet3d_plugin.models.detection3d.detection3d_blocks import (
    SparseBox3DKeyPointsGenerator,
)
from projects.mmdet3d_plugin.core.box3d import SIN_YAW, COS_YAW, VX
from projects.mmdet3d_plugin.models.instance_bank import topk


def _project_points_dist_onnx(
    key_points: torch.Tensor,
    lidar2cam: torch.Tensor,
    cam_intrinsic: torch.Tensor,
    cam_distortion: torch.Tensor,
    image_wh: torch.Tensor,
):
    """ONNX-friendly re-implementation of DeformableFeatureAggregationDist.project_points().

    The upstream implementation uses boolean indexing with in-place assignment:
      `points_2d[invalid_mask] = 2`
    which often breaks ONNX export. Here we use torch.where/masked_fill style ops.

    Shapes:
      key_points:    (B, A, P, 3)
      lidar2cam:     (B, C, 4, 4)
      cam_intrinsic: (B, C, 3, 3)
      cam_distortion:(B, C, 8)
      image_wh:      (B, C, 2)  (W,H)

    Returns:
      points_2d: (B, C, A, P, 2) normalized by (image_wh - 1) then later mapped to [-1,1].
    """
    pts_homo = torch.cat(
        [key_points, torch.ones_like(key_points[..., :1])], dim=-1
    )  # (B,A,P,4)
    pts_cam = torch.einsum("bcij,bapj->bapci", lidar2cam, pts_homo)  # (B,A,P,C,4)

    x_c, y_c, z_c = pts_cam[..., 0], pts_cam[..., 1], pts_cam[..., 2]
    z_c = torch.clamp(z_c, min=1e-10)
    x = torch.clamp(x_c / z_c, -100, 100)
    y = torch.clamp(y_c / z_c, -100, 100)
    r2 = x**2 + y**2
    r4, r6 = r2**2, r2**3

    k1, k2, p1, p2, k3, k4, k5, k6 = [
        cam_distortion[..., i] for i in range(8)
    ]
    k1 = k1[:, None, None, :]
    k2 = k2[:, None, None, :]
    k3 = k3[:, None, None, :]
    k4 = k4[:, None, None, :]
    k5 = k5[:, None, None, :]
    k6 = k6[:, None, None, :]
    p1 = p1[:, None, None, :]
    p2 = p2[:, None, None, :]

    radial = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (
        1 + k4 * r2 + k5 * r4 + k6 * r6
    )
    x_t = 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_t = p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
    x_d = x * radial + x_t
    y_d = y * radial + y_t

    fx = cam_intrinsic[..., 0, 0][:, None, None, :]
    fy = cam_intrinsic[..., 1, 1][:, None, None, :]
    cx = cam_intrinsic[..., 0, 2][:, None, None, :]
    cy = cam_intrinsic[..., 1, 2][:, None, None, :]

    x_min, x_max = -cx / fx, cx / fx
    y_min, y_max = -cy / fy, cy / fy
    invalid_mask = (x < x_min) | (x > x_max) | (y < y_min) | (y > y_max)

    u = fx * x_d + cx
    v = fy * y_d + cy
    points_2d = torch.stack([u, v], dim=-1)  # (B,A,P,C,2)

    # Normalize by image size (W,H). Upstream uses (wh - 1).
    wh = image_wh[:, None, None, :, :]  # (B,1,1,C,2)
    points_2d = points_2d / (wh - 1)

    # Instead of in-place assignment: points_2d[invalid_mask] = 2
    invalid_mask_xy = invalid_mask[..., None]  # (B,A,P,C,1)
    points_2d = torch.where(invalid_mask_xy, torch.full_like(points_2d, 2), points_2d)

    # (B,A,P,C,2) -> (B,C,A,P,2)
    return points_2d.permute(0, 3, 1, 2, 4)


def _refine_forward_no_index_put(
    layer,
    instance_feature: torch.Tensor,
    anchor: torch.Tensor,
    anchor_embed: torch.Tensor,
    time_interval: torch.Tensor,
    return_cls: bool,
):
    """ONNX-friendly refinement module forward (avoids index_put_/in-place slice assigns)."""
    feature = instance_feature + anchor_embed
    delta = layer.layers(feature)

    # Equivalent to:
    #   output[..., refine_state] = output[..., refine_state] + anchor[..., refine_state]
    refine_mask = delta.new_zeros((layer.output_dim,))
    refine_mask[layer.refine_state] = 1
    output = delta + anchor[..., : layer.output_dim] * refine_mask

    if getattr(layer, "normalize_yaw", False):
        yaw = torch.nn.functional.normalize(
            output[..., [SIN_YAW, COS_YAW]], dim=-1
        )
        yaw_mask = output.new_zeros((output.shape[-1],))
        yaw_mask[[SIN_YAW, COS_YAW]] = 1
        output = output * (1 - yaw_mask) + yaw * yaw_mask

    if layer.output_dim > 8:
        if not isinstance(time_interval, torch.Tensor):
            time_interval = instance_feature.new_tensor(time_interval)
        time_interval_v = time_interval.to(dtype=instance_feature.dtype)

        translation = output[..., VX : layer.output_dim]
        velocity = translation / time_interval_v[..., None]
        vel_update = velocity + anchor[..., VX : layer.output_dim]

        output = torch.cat(
            [output[..., :VX], vel_update, output[..., layer.output_dim :]],
            dim=-1,
        )
        if getattr(layer, "with_constant_vz", False):
            output = torch.cat(
                [output, output.new_zeros(*output.shape[:-1], 1)], dim=-1
            )

    if return_cls:
        cls = layer.cls_layers(instance_feature)
    else:
        cls = None
    if return_cls and getattr(layer, "with_quality_estimation", False):
        quality = layer.quality_layers(feature)
    else:
        quality = None
    return output, cls, quality


class Sparse4DHeadFirstDist(nn.Module):
    """Head wrapper for first frame (no temporal cache input)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        feature1,
        feature2,
        feature3,
        feature4,
        instance_feature,
        anchor,
        time_interval,
        projection_mat,
        lidar2cam,
        cam_intrinsic,
        cam_distortion,
        image_wh,
    ):
        head = self.model.head

        # Instance bank "get": first frame has no cache
        temp_instance_feature = None
        temp_anchor_embed = None

        metas = {
            "projection_mat": projection_mat,
            "lidar2cam": lidar2cam,
            "cam_intrinsic": cam_intrinsic,
            "cam_distortion": cam_distortion,
            "image_wh": image_wh,
        }

        anchor_embed = head.anchor_encoder(anchor)
        feature_maps = [feature1, feature2, feature3, feature4]

        prediction = []
        cls = None
        qt = None

        for i, op in enumerate(head.operation_order):
            layer = head.layers[i]
            if layer is None:
                continue
            if op == "temp_gnn":
                instance_feature = head.graph_model(
                    i,
                    instance_feature,
                    temp_instance_feature,
                    temp_instance_feature,
                    query_pos=anchor_embed,
                    key_pos=temp_anchor_embed,
                )
            elif op == "gnn":
                instance_feature = head.graph_model(
                    i,
                    instance_feature,
                    value=instance_feature,
                    query_pos=anchor_embed,
                )
            elif op in ("norm", "ffn"):
                instance_feature = layer(instance_feature)
            elif op == "deformable":
                bs, num_anchor = instance_feature.shape[:2]
                key_points = layer.kps_generator(anchor, instance_feature)
                weights = layer._get_weights(instance_feature, anchor_embed, metas)

                points_2d = _project_points_dist_onnx(
                    key_points, lidar2cam, cam_intrinsic, cam_distortion, image_wh
                )
                points_2d = points_2d * 2 - 1
                points_2d = points_2d.flatten(end_dim=1)  # (B*C, A, P, 2)

                features = []
                for fm in feature_maps:
                    features.append(torch.nn.functional.grid_sample(fm.flatten(end_dim=1), points_2d))
                features = torch.stack(features, dim=1)
                # (B, C, L, E, A, P) -> (B, A, C, L, P, E)
                num_levels = len(feature_maps)
                num_cams = feature_maps[0].shape[1]
                features = features.reshape(bs, num_cams, num_levels, -1, num_anchor, layer.num_pts).permute(
                    0, 4, 1, 2, 5, 3
                )

                features = layer.multi_view_level_fusion(features, weights)
                features = features.sum(dim=2)
                output = layer.output_proj(features)
                # cfg uses residual_mode="cat"
                instance_feature = torch.cat([output, instance_feature], dim=-1)
            elif op == "refine":
                return_cls = (
                    len(prediction) == head.num_single_frame_decoder - 1
                    or i == len(head.operation_order) - 1
                )
                anchor, cls, qt = _refine_forward_no_index_put(
                    layer,
                    instance_feature,
                    anchor,
                    anchor_embed,
                    time_interval=time_interval,
                    return_cls=return_cls,
                )
                prediction.append(anchor)
                if i != len(head.operation_order) - 1:
                    anchor_embed = head.anchor_encoder(anchor)

        return instance_feature, anchor, cls, qt


class Sparse4DHeadNextDist(nn.Module):
    """Head wrapper for subsequent frames (with explicit temporal cache IO).

    This mirrors the core idea of InstanceBank:
      - compute dt from timestamps
      - mask = abs(dt) <= max_time_interval
      - project cached anchors with pose T_prev2cur (dst <- src)
      - use temp_gnn to fuse cached features
      - update instance_feature/anchor by topk selecting + concat with cached ones
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        feature1,
        feature2,
        feature3,
        feature4,
        instance_feature,
        anchor,
        prev_cached_feature,
        prev_cached_anchor,
        prev_timestamp,
        cur_timestamp,
        T_prev2cur,
        projection_mat,
        lidar2cam,
        cam_intrinsic,
        cam_distortion,
        image_wh,
    ):
        head = self.model.head
        metas = {
            "projection_mat": projection_mat,
            "lidar2cam": lidar2cam,
            "cam_intrinsic": cam_intrinsic,
            "cam_distortion": cam_distortion,
            "image_wh": image_wh,
        }

        # dt: (B,)
        dt = (cur_timestamp - prev_timestamp).to(dtype=instance_feature.dtype)
        mask = torch.abs(dt) <= float(head.instance_bank.max_time_interval)
        # use default dt when masked or dt==0
        default_dt = float(head.instance_bank.default_time_interval)
        time_interval = torch.where(
            torch.logical_and(dt != 0, mask),
            dt,
            dt.new_tensor(default_dt),
        )

        # project cached anchors to current frame (cur <- prev)
        proj_cached_anchor = SparseBox3DKeyPointsGenerator.anchor_projection(
            prev_cached_anchor,
            [T_prev2cur],
            time_intervals=[-dt],
            velocity_mode=head.instance_bank.velocity_mode,
        )[0]

        anchor_embed = head.anchor_encoder(anchor)
        temp_anchor_embed = head.anchor_encoder(proj_cached_anchor)

        feature_maps = [feature1, feature2, feature3, feature4]
        prediction = []
        cls = None
        qt = None

        for i, op in enumerate(head.operation_order):
            layer = head.layers[i]
            if layer is None:
                continue
            if op == "temp_gnn":
                instance_feature = head.graph_model(
                    i,
                    instance_feature,
                    prev_cached_feature,
                    prev_cached_feature,
                    query_pos=anchor_embed,
                    key_pos=temp_anchor_embed,
                )
            elif op == "gnn":
                instance_feature = head.graph_model(
                    i,
                    instance_feature,
                    value=instance_feature,
                    query_pos=anchor_embed,
                )
            elif op in ("norm", "ffn"):
                instance_feature = layer(instance_feature)
            elif op == "deformable":
                bs, num_anchor = instance_feature.shape[:2]
                key_points = layer.kps_generator(anchor, instance_feature)
                weights = layer._get_weights(instance_feature, anchor_embed, metas)

                points_2d = _project_points_dist_onnx(
                    key_points, lidar2cam, cam_intrinsic, cam_distortion, image_wh
                )
                points_2d = points_2d * 2 - 1
                points_2d = points_2d.flatten(end_dim=1)

                features = []
                for fm in feature_maps:
                    features.append(torch.nn.functional.grid_sample(fm.flatten(end_dim=1), points_2d))
                features = torch.stack(features, dim=1)
                num_levels = len(feature_maps)
                num_cams = feature_maps[0].shape[1]
                features = features.reshape(bs, num_cams, num_levels, -1, num_anchor, layer.num_pts).permute(
                    0, 4, 1, 2, 5, 3
                )

                features = layer.multi_view_level_fusion(features, weights)
                features = features.sum(dim=2)
                output = layer.output_proj(features)
                instance_feature = torch.cat([output, instance_feature], dim=-1)
            elif op == "refine":
                return_cls = (
                    len(prediction) == head.num_single_frame_decoder - 1
                    or i == len(head.operation_order) - 1
                )
                anchor, cls, qt = _refine_forward_no_index_put(
                    layer,
                    instance_feature,
                    anchor,
                    anchor_embed,
                    time_interval=time_interval,
                    return_cls=return_cls,
                )
                prediction.append(anchor)

                # Mirror InstanceBank.update selection right after single-frame decoder
                if len(prediction) == head.num_single_frame_decoder:
                    N = head.instance_bank.num_anchor - head.instance_bank.num_temp_instances
                    cls_score = cls.max(dim=-1).values
                    _, (selected_feature, selected_anchor) = topk(
                        cls_score, N, instance_feature, anchor
                    )
                    selected_feature = torch.cat([prev_cached_feature, selected_feature], dim=1)
                    selected_anchor = torch.cat([proj_cached_anchor, selected_anchor], dim=1)
                    instance_feature = torch.where(mask[:, None, None], selected_feature, instance_feature)
                    anchor = torch.where(mask[:, None, None], selected_anchor, anchor)

                if i != len(head.operation_order) - 1:
                    anchor_embed = head.anchor_encoder(anchor)
                if len(prediction) > head.num_single_frame_decoder:
                    temp_anchor_embed = anchor_embed[:, : head.instance_bank.num_temp_instances]

        # Cache output for next frame: topk by sigmoid(confidence)
        conf = cls.max(dim=-1).values.sigmoid()
        conf_topk, (next_cached_feature, next_cached_anchor) = topk(
            conf, head.instance_bank.num_temp_instances, instance_feature, anchor
        )
        # (keep conf_topk unused but returned for optional debugging)
        return instance_feature, anchor, cls, qt, next_cached_feature, next_cached_anchor, conf_topk

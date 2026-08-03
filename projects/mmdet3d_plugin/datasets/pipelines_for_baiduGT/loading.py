import numpy as np
import mmcv
from mmdet.datasets.builder import PIPELINES
from os import path as osp

# Open3D 为必选依赖：PCD 仅允许走 Open3D 解析
try:
    import open3d as o3d  # type: ignore
except ImportError:
    o3d = None


@PIPELINES.register_module()
class LoadMultiImageDiffSizeFromFiles(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool, optional): Whether to convert the img to float32.
            Defaults to False.
        color_type (str, optional): Color type of the file.
            Defaults to 'unchanged'.
    """

    def __init__(self, to_float32=False, color_type="unchanged"):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        """Call function to load multi-view image from files.

        Args:
            results (dict): Result dict containing multi-view image filenames.

        Returns:
            dict: The result dict containing the multi-view image data.
                Added keys and values are described below.

                - filename (str): Multi-view image filenames.
                - img (np.ndarray): Multi-view image arrays.
                - img_shape (tuple[int]): Shape of multi-view image arrays.
                - ori_shape (tuple[int]): Shape of original image arrays.
                - pad_shape (tuple[int]): Shape of padded image arrays.
                - scale_factor (float): Scale factor.
                - img_norm_cfg (dict): Normalization configuration of images.
        """
        filenames = results["img_filename"]
        imgs = []
        img_shapes = []
        ori_shapes = []
        pad_shapes = []
        scale_factors = []
        img_norm_cfg = []

        for filename in filenames:
            # 检查文件是否存在
            if not osp.exists(filename):
                print(f"⚠️ 图像文件不存在: {filename}")
                # 抛出异常，让上层处理
                raise FileNotFoundError(f"图像文件不存在: {filename}")
                
            try:
                img = mmcv.imread(filename, self.color_type)
                if img is None:
                    print(f"⚠️ 无法读取图像文件: {filename}")
                    raise RuntimeError(f"无法读取图像文件: {filename}")
            except Exception as e:
                print(f"⚠️ 读取图像文件时出错 {filename}: {e}")
                raise
                
            if self.to_float32:
                img = img.astype(np.float32)
            
            imgs.append(img)
            img_shapes.append(img.shape)
            ori_shapes.append(img.shape)
            pad_shapes.append(img.shape) # Assuming no padding initially
            scale_factors.append(1.0) # Assuming no scaling initially

            num_channels = 1 if len(img.shape) < 3 else img.shape[2]
            img_norm_cfg.append(dict(
                mean=np.zeros(num_channels, dtype=np.float32),
                std=np.ones(num_channels, dtype=np.float32),
                to_rgb=False,
            ))

        results["filename"] = filenames
        results["img"] = imgs
        results["img_shape"] = img_shapes
        results["ori_shape"] = ori_shapes
        results["pad_shape"] = pad_shapes
        results["scale_factor"] = scale_factors
        results["img_norm_cfg"] = img_norm_cfg

        return results

    def __repr__(self):
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f"(to_float32={self.to_float32}, "
        repr_str += f"color_type='{self.color_type}')"
        return repr_str






@PIPELINES.register_module()
class LoadPcdPointsFromFile(object):
    """Load Points From File.

    Load points from file.

    Args:
        coord_type (str): The type of coordinates of points cloud.
            Available options includes:
            - 'LIDAR': Points in LiDAR coordinates.
            - 'DEPTH': Points in depth coordinates, usually for indoor dataset.
            - 'CAMERA': Points in camera coordinates.
        load_dim (int, optional): The dimension of the loaded points.
            Defaults to 6.
        use_dim (list[int], optional): Which dimensions of the points to use.
            Defaults to [0, 1, 2]. For KITTI dataset, set use_dim=4
            or use_dim=[0, 1, 2, 3] to use the intensity dimension.
        shift_height (bool, optional): Whether to use shifted height.
            Defaults to False.
        use_color (bool, optional): Whether to use color features.
            Defaults to False.
        file_client_args (dict, optional): Config dict of file clients,
            refer to
            https://github.com/open-mmlab/mmcv/blob/master/mmcv/fileio/file_client.py
            for more details. Defaults to dict(backend='disk').
    """

    def __init__(
        self,
        coord_type,
        load_dim=6,
        use_dim=[0, 1, 2],
        shift_height=False,
        use_color=False,
        file_client_args=dict(backend="disk"),
    ):
        self.shift_height = shift_height
        self.use_color = use_color
        if isinstance(use_dim, int):
            use_dim = list(range(use_dim))
        assert (
            max(use_dim) < load_dim
        ), f"Expect all used dimensions < {load_dim}, got {use_dim}"
        assert coord_type in ["CAMERA", "LIDAR", "DEPTH"]

        self.coord_type = coord_type
        self.load_dim = load_dim
        self.use_dim = use_dim
        self.file_client_args = file_client_args.copy()
        self.file_client = None

    def _load_points(self, pts_filename):
        """Private function to load point clouds data.

        Args:
            pts_filename (str): Filename of point clouds data.

        Returns:
            np.ndarray: An array containing point clouds data.
        """
        # PCD 仅允许走 Open3D；如果没装 open3d，直接报错提示缺少依赖。
        if pts_filename.lower().endswith(".pcd"):
            if o3d is None:
                raise ModuleNotFoundError(
                    "PCD 加载需要 open3d，但当前环境未安装 open3d（import open3d 失败）。"
                )

            errors = []
            # 1) Tensor API: 尝试读取 positions/intensity/timestamp/ring（缺失字段补 0）
            try:
                pcd = o3d.t.io.read_point_cloud(pts_filename)
                if "positions" not in pcd.point:
                    raise RuntimeError("Key positions not found in TensorMap")
                points_pos = pcd.point.positions.numpy().astype(np.float32)  # (N,3)
                N = points_pos.shape[0]

                def safe_field(key, default_value=0.0, dtype=np.float32):
                    if key in pcd.point:
                        return pcd.point[key].numpy().astype(dtype)
                    return np.full((N, 1), default_value, dtype=dtype)

                intensity = safe_field("intensity", 0.0, np.float32)
                timestamp = safe_field("timestamp", 0.0, np.float32)
                ring = safe_field("ring", 0, np.float32)

                points = np.concatenate(
                    [
                        points_pos,
                        intensity.reshape(-1, 1),
                        timestamp.reshape(-1, 1),
                        ring.reshape(-1, 1),
                    ],
                    axis=1,
                )
                return points.astype(np.float32)
            except Exception as e:
                errors.append(f"open3d.t.io.read_point_cloud failed: {e!r}")

            # 2) Legacy API: 只能读到 xyz，其它维度补 0（仍满足 load_dim）
            try:
                pcd2 = o3d.io.read_point_cloud(pts_filename)
                points_pos = np.asarray(pcd2.points, dtype=np.float32)
                N = points_pos.shape[0]
                if N == 0:
                    return np.zeros((0, self.load_dim), dtype=np.float32)
                pad = np.zeros((N, max(0, self.load_dim - 3)), dtype=np.float32)
                points = np.concatenate([points_pos[:, :3], pad], axis=1)
                return points.astype(np.float32)
            except Exception as e:
                errors.append(f"open3d.io.read_point_cloud failed: {e!r}")

            raise RuntimeError(
                "Open3D 读取 PCD 失败（仅允许 Open3D 路径，已禁用自定义 PCD 解析）。"
                f" pts={pts_filename}. Details: " + " | ".join(errors)
            )

        # 回退：使用原来的 mmcv + numpy 方式加载（适用于 .bin / .npy 等纯 float32 数据）
        if self.file_client is None:
            self.file_client = mmcv.FileClient(**self.file_client_args)
        try:
            pts_bytes = self.file_client.get(pts_filename)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
        except ConnectionError:
            mmcv.check_file_exist(pts_filename)
            if pts_filename.endswith(".npy"):
                points = np.load(pts_filename)
            else:
                points = np.fromfile(pts_filename, dtype=np.float32)

        return points

    def __call__(self, results):
        """Call function to load points data from file.

        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the point clouds data.
                Added key and value are described below.

                - points (:obj:`BasePoints`): Point clouds data.
        """
        pts_filename = results["pts_filename"]
        points = self._load_points(pts_filename)
        if isinstance(points, np.ndarray) and points.ndim == 2:
            if points.shape[1] != self.load_dim:
                raise RuntimeError(
                    f"点云维度不符合 load_dim={self.load_dim}: pts={pts_filename}, shape={points.shape}"
                )
        else:
            points = np.asarray(points, dtype=np.float32)
            if points.size % self.load_dim != 0:
                raise RuntimeError(
                    f"点云 buffer 长度无法被 load_dim={self.load_dim} 整除: pts={pts_filename}, size={points.size}"
                )
            points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3], np.expand_dims(height, 1), points[:, 3:]], 1
            )
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(
                    color=[
                        points.shape[1] - 3,
                        points.shape[1] - 2,
                        points.shape[1] - 1,
                    ]
                )
            )
        # --------------------------------------------------------
        # 在 BaiduGT 的 ref_frame="ego" 模式下，Dataset 会在 results 中提供：
        #   - "lidar2ego": 4x4 齐次变换矩阵（ego <- lidar_main）
        #   - "points_ref_frame": "ego"
        # 如果检测到这些字段，则把点云从 LiDAR 坐标系转换到 ego 坐标系，
        # 这样后续使用的 "lidar2img"（在 ego 模式下实际含义是 ego->img）
        # 与点云坐标系保持一致。
        lidar2ego = results.get("lidar2ego", None)
        if (
            isinstance(lidar2ego, np.ndarray)
            and lidar2ego.shape == (4, 4)
            and results.get("points_ref_frame", "lidar") == "ego"
        ):
            try:
                pts_xyz = points[:, :3]
                pts_xyz_h = np.concatenate(
                    [pts_xyz, np.ones((pts_xyz.shape[0], 1), dtype=pts_xyz.dtype)],
                    axis=1,
                )  # (N, 4)
                pts_xyz_e = (lidar2ego @ pts_xyz_h.T).T[:, :3]
                points[:, :3] = pts_xyz_e
            except Exception as e:
                print(
                    f"⚠️ 将点云从 LiDAR 转到 ego 坐标系失败(pts={pts_filename}): {e}，"
                    f"继续使用 LiDAR 坐标系的点云。"
                )

        results["points"] = points
        # points_class = getattr(BasePoints, self.coord_type)
        # results["points"] = points_class(
        #     points, points_dim=points.shape[-1], attribute_dims=attribute_dims
        # )
        return results

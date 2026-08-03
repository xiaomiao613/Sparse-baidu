import math
from mmcv.runner import HOOKS, Hook


def _set_rot_range(obj, rot_range):
    """
    递归向下找到真正的 Dataset 对象，并设置 data_aug_conf['rot3d_range']。

    兼容多种包装形式：
    - IterLoader / DataLoader: 通过 .dataset / ._dataloader / ._loader 继续向下找
    - Dataset 包装: 通过 .dataset 属性继续向下找
    - 真实 Dataset: 直接修改 .data_aug_conf
    """
    # 已到达真实 dataset
    if hasattr(obj, "data_aug_conf"):
        obj.data_aug_conf["rot3d_range"] = rot_range
        return

    # 常见封装字段名，从外到内逐层剥
    for attr in ["dataset", "_dataloader", "_loader", "data_loader"]:
        if hasattr(obj, attr):
            inner = getattr(obj, attr)
            _set_rot_range(inner, rot_range)
            return


@HOOKS.register_module()
class Rotate3DScheduleHook(Hook):
    """
    按 epoch 线性放大 3D 旋转幅度：
      0~max_epoch_1:     0 → max_deg_1
      max_epoch_1~_2:    max_deg_1 → max_deg_2
      max_epoch_2~_3:    max_deg_2 → max_deg_3
      >= max_epoch_3:    固定 max_deg_3
    """

    def __init__(
        self,
        iters_per_epoch,
        max_epoch_1=10,
        max_epoch_2=20,
        max_epoch_3=30,
        max_deg_1=10.0,
        max_deg_2=20.0,
        max_deg_3=30.0,
        update_interval=10,
    ):
        self.iters_per_epoch = iters_per_epoch
        self.max_epoch_1 = max_epoch_1
        self.max_epoch_2 = max_epoch_2
        self.max_epoch_3 = max_epoch_3
        self.max_deg_1 = max_deg_1
        self.max_deg_2 = max_deg_2
        self.max_deg_3 = max_deg_3
        self.update_interval = update_interval
        self._last_set = None

    def after_train_iter(self, runner):
        if runner.iter % self.update_interval != 0:
            return

        cur_epoch = runner.iter // self.iters_per_epoch
        max_deg = self._compute_max_deg(cur_epoch)
        rot_range = (-math.radians(max_deg), math.radians(max_deg))

        if rot_range == self._last_set:
            return

        # 这里传入的是 IterLoader，本地的 _set_rot_range 会自动向下找到真正的 Dataset
        _set_rot_range(runner.data_loader, rot_range)
        self._last_set = rot_range
        runner.logger.info(
            f"[Rotate3DScheduleHook] iter {runner.iter} (epoch ~{cur_epoch}) "
            f"set rot3d_range to [{rot_range[0]:.4f}, {rot_range[1]:.4f}] rad "
            f"(±{max_deg:.1f}°)"
        )

    def _compute_max_deg(self, epoch):
        if epoch < self.max_epoch_1:
            # 0 -> max_deg_1
            return self.max_deg_1 * epoch / max(self.max_epoch_1, 1)
        if epoch < self.max_epoch_2:
            # max_deg_1 -> max_deg_2
            t = (epoch - self.max_epoch_1) / max(self.max_epoch_2 - self.max_epoch_1, 1)
            return self.max_deg_1 + t * (self.max_deg_2 - self.max_deg_1)
        if epoch < self.max_epoch_3:
            # max_deg_2 -> max_deg_3
            t = (epoch - self.max_epoch_2) / max(self.max_epoch_3 - self.max_epoch_2, 1)
            return self.max_deg_2 + t * (self.max_deg_3 - self.max_deg_2)
        return self.max_deg_3

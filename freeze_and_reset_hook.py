"""
自定义Hook: 冻结指定模块参数 + 重置2D分支权重
"""

import torch
from mmcv.runner import HOOKS, Hook
from mmcv.runner import load_checkpoint


@HOOKS.register_module()
class FreezeAndResetHook(Hook):
    """
    在训练开始前执行两个操作:
    1. 冻结指定模块的参数（设置requires_grad=False）
    2. 重置2D分支的权重（从头开始训练）

    Args:
        freeze_modules (list): 要冻结的模块名称列表
        reset_modules (list): 要重置权重的模块名称列表
    """

    def __init__(self, freeze_modules=None, reset_modules=None):
        self.freeze_modules = freeze_modules or []
        self.reset_modules = reset_modules or []

    def before_run(self, runner):
        """
        在训练开始前执行
        """
        model = runner.model
        # 如果是DDP包装的模型，需要访问module属性
        if hasattr(model, 'module'):
            model = model.module

        # 1. 冻结指定模块的参数
        for module_name in self.freeze_modules:
            if hasattr(model, module_name):
                module = getattr(model, module_name)
                self._freeze_module(module, module_name)
                runner.logger.info(f"✓ Frozen module: {module_name}")
            else:
                runner.logger.warning(f"✗ Module not found: {module_name}")

        # 2. 重置指定模块的权重
        for module_name in self.reset_modules:
            if hasattr(model, module_name):
                module = getattr(model, module_name)
                self._reset_module(module, module_name)
                runner.logger.info(f"✓ Reset module weights: {module_name}")
            else:
                runner.logger.warning(f"✗ Module not found: {module_name}")

        # 3. 打印参数统计
        self._print_param_stats(runner)

    def _freeze_module(self, module, module_name):
        """
        冻结模块的所有参数
        """
        for param in module.parameters():
            param.requires_grad = False
        # 设置为eval模式
        module.eval()

    def _reset_module(self, module, module_name):
        """
        重置模块的权重（重新初始化）
        """
        # 调用模块自己的初始化方法
        if hasattr(module, 'init_weights'):
            module.init_weights()
        else:
            # 如果没有init_weights方法，尝试递归重置
            def reset_parameters(m):
                if hasattr(m, 'reset_parameters'):
                    m.reset_parameters()
            module.apply(reset_parameters)

    def _print_param_stats(self, runner):
        """
        打印参数统计信息
        """
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module

        total_params = 0
        trainable_params = 0
        frozen_params = 0

        for name, param in model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
            else:
                frozen_params += param.numel()

        runner.logger.info("=" * 60)
        runner.logger.info("Parameter Statistics:")
        runner.logger.info(f"  Total parameters:     {total_params:,}")
        runner.logger.info(f"  Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
        runner.logger.info(f"  Frozen parameters:    {frozen_params:,} ({frozen_params/total_params*100:.2f}%)")
        runner.logger.info("=" * 60)

        # 打印各模块的可训练状态
        runner.logger.info("Module-wise trainable status:")
        for module_name in ['img_backbone', 'img_neck', 'head', 'bbox2d_branch']:
            if hasattr(model, module_name):
                module = getattr(model, module_name)
                trainable = any(p.requires_grad for p in module.parameters())
                status = "✓ Trainable" if trainable else "✗ Frozen"
                runner.logger.info(f"  {module_name:20s}: {status}")
        runner.logger.info("=" * 60)

from mmdet.models import BACKBONES

try:
    from mmpretrain.models.backbones import ViTEVA02 as _ViTEVA02
except ImportError as e:
    raise ImportError(
        "mmpretrain is required for `ViTEVA02` backbone. "
        "Please install it via `pip install mmpretrain`."
    ) from e


@BACKBONES.register_module()
class ViTEVA02(_ViTEVA02):
    """Wrapper that registers mmpretrain's ViTEVA02 into mmdet registry."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


from .transform import (
    InstanceNameFilter,
    CircleObjectRangeFilter,
    NormalizeMultiviewImage,
    NuScenesSparse4DAdaptor,
    MultiScaleDepthMapGenerator,
)
from .augment import (
    ResizeCropFlipImage,
    BBoxRotation,
    PhotoMetricDistortionMultiViewImage,
)
from .loading import LoadMultiViewImageFromFiles, LoadPointsFromFile

# Import BaiduGT pipeline components to register them
from ..pipelines_for_baiduGT.loading import LoadMultiImageDiffSizeFromFiles, LoadPcdPointsFromFile
from ..pipelines_for_baiduGT.resize_crop_img import ResizeCropImage
from ..pipelines_for_baiduGT.undistortion import UndistortImage
from ..pipelines_for_baiduGT.transformBaiduGT import BaiduGTSparse4DAdaptor
from ..pipelines_for_baiduGT.bevdet_style_loading import PrepareImageInputs

__all__ = [
    "InstanceNameFilter",
    "ResizeCropFlipImage",
    "BBoxRotation",
    "CircleObjectRangeFilter",
    "MultiScaleDepthMapGenerator",
    "NormalizeMultiviewImage",
    "PhotoMetricDistortionMultiViewImage",
    "NuScenesSparse4DAdaptor",
    "LoadMultiViewImageFromFiles",
    "LoadPointsFromFile",
    # BaiduGT components
    "LoadMultiImageDiffSizeFromFiles",
    "LoadPcdPointsFromFile",
    "ResizeCropImage",
    "UndistortImage",
    "BaiduGTSparse4DAdaptor",
    "PrepareImageInputs",
]

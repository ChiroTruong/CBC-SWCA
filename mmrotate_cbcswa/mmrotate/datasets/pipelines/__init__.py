# Copyright (c) OpenMMLab. All rights reserved.
from .loading import LoadPatchFromImage#, LoadAnnotationPairs
from .transforms import PolyRandomRotate, RMosaic, RRandomFlip, RResize, MyGaussianBlur, \
                        MyPhotoMetricDistortion, MyRandomGrayscale, InstanceSwitching

# from .multispectral_transforms import MultiNormalize
# from .formatting import MyDefaultFormatBundle
__all__ = [
    'LoadPatchFromImage', 'RResize', 'RRandomFlip', 'PolyRandomRotate',
    'RMosaic',# 'LoadAnnotationPairs'#, 'MultiNormalize', 'MyDefaultFormatBundle'
    'MyGaussianBlur', 'MyPhotoMetricDistortion', 'MyRandomGrayscale',
    'InstanceSwitching'
]

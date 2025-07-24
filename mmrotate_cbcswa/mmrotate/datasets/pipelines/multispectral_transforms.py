import numpy as np
import mmcv
from ..builder import ROTATED_PIPELINES


# @ROTATED_PIPELINES.register_module()
# class MultiNormalize:
#     """Normalize the image.

#     Added key is "img_norm_cfg".

#     Args:
#         mean (sequence): Mean values of 3 channels.
#         std (sequence): Std values of 3 channels.
#         to_rgb (bool): Whether to convert the image from BGR to RGB,
#             default is true.
#     """

#     def __init__(self, mean_list, std_list, to_rgb=True):
#         self.mean = [np.array(mean, dtype=np.float32) for mean in mean_list]
#         self.std = [np.array(std, dtype=np.float32) for std in std_list]
#         self.to_rgb = to_rgb

#     def __call__(self, results):
#         """Call function to normalize images.

#         Args:
#             results (dict): Result dict from loading pipeline.

#         Returns:
#             dict: Normalized results, 'img_norm_cfg' key is added into
#                 result dict.
#         """
#         for i, key in enumerate(results.get('img_fields', ['img1', 'img2'])):
#             results[key] = mmcv.imnormalize(results[key], self.mean[i], self.std[i], 
#                                             self.to_rgb)
#         results['img_norm_cfg'] = dict(
#             mean=self.mean, std=self.std, to_rgb=self.to_rgb)
#         return results

#     def __repr__(self):
#         repr_str = self.__class__.__name__
#         repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
#         return repr_str
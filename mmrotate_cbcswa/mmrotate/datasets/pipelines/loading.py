# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import mmcv
import numpy as np
from mmdet.datasets.pipelines import LoadImageFromFile
from mmdet.datasets.pipelines import LoadAnnotations

from ..builder import ROTATED_PIPELINES

# @ROTATED_PIPELINES.register_module()
# class LoadImagePairFromFile(LoadImageFromFile):
#     """Load dualspectral image pair from two files.

#     Required keys are "img_prefix" and "img_info" (a dict that must contain the
#     key "filename"). Added or updated keys are "filename", "img", "img_shape",
#     "ori_shape" (same as `img_shape`), "pad_shape" (same as `img_shape`),
#     "scale_factor" (1.0) and "v/t_img_norm_cfg" (means=0 and stds=1).

#     Args:
#         spectrals (tuple/list): Names of folders denoting different spectrals.
#         to_float32 (bool): Whether to convert the loaded image to a float32
#             numpy array. If set to False, the loaded image is an uint8 array.
#             Defaults to False.
#         color_type (str): The flag argument for :func:`mmcv.imfrombytes`.
#             Defaults to 'color'.
#         file_client_args (dict): Arguments to instantiate a FileClient.
#             See :class:`mmcv.fileio.FileClient` for details.
#             Defaults to ``dict(backend='disk')``.
#     """
#     def __init__(self,
#                  spectrals=('visible', 'thermal'),
#                  to_float32=False,
#                  color_type='color',
#                  file_client_args=dict(backend='disk')):
#         self.to_float32 = to_float32
#         self.color_type = color_type
#         self.file_client_args = file_client_args.copy()
#         self.file_client = None
#         self.spectrals = spectrals
        
#     def __call__(self, results):
#         if self.file_client is None:
#             self.file_client = mmcv.FileClient(**self.file_client_args)

#         if results['img_prefix'] is not None:
#             filename1 = osp.join(results['img_prefix'], self.spectrals[0], 
#                                 results['img_info']['filename'])
#             filename2 = osp.join(results['img_prefix'], self.spectrals[1], 
#                                 results['img_info']['filename'])
#         else:
#             filename1 = osp.join(self.spectrals[0], results['img_info']['filename'])
#             filename2 = osp.join(self.spectrals[1], results['img_info']['filename'])
        
#         # if not osp.exists(filename1):
#         #     filename1 = filename1.replace('ir', 'rgb')
#         # if not osp.exists(filename2):
#         #     filename2 = filename2.replace('rgb', 'ir')
        
#         img1_bytes = self.file_client.get(filename1)
#         img2_bytes = self.file_client.get(filename2)
#         img1 = mmcv.imfrombytes(img1_bytes, flag=self.color_type)
#         img2 = mmcv.imfrombytes(img2_bytes, flag=self.color_type)
#         if self.to_float32:
#             img1 = img1.astype(np.float32)
#             img2 = img2.astype(np.float32)

#         results['filename'] = (filename1, filename2)
#         results['ori_filename'] = results['img_info']['filename']
#         results['img1'] = img1
#         results['img2'] = img2
#         #
#         results['img_shape'] = img1.shape
#         results['ori_shape'] = img1.shape
#         #
#         results['img_shape1'] = img1.shape
#         results['ori_shape1'] = img1.shape
#         results['img_shape2'] = img2.shape
#         results['ori_shape2'] = img2.shape

#         results['img_fields'] = ['img1', 'img2']
#         return results

#     def __repr__(self):
#         repr_str = (f'{self.__class__.__name__}('
#                     f'to_float32={self.to_float32}, '
#                     f'spectrals={self.spectrals},'
#                     f"color_type='{self.color_type}', "
#                     f'file_client_args={self.file_client_args})')
#         return repr_str


@ROTATED_PIPELINES.register_module()
class LoadPatchFromImage(LoadImageFromFile):
    """Load an patch from the huge image.

    Similar with :obj:`LoadImageFromFile`, but only reserve a patch of
    ``results['img']`` according to ``results['win']``.
    """

    def __call__(self, results):
        """Call functions to add image meta information.

        Args:
            results (dict): Result dict with image in ``results['img']``.

        Returns:
            dict: The dict contains the loaded patch and meta information.
        """

        img = results['img']
        x_start, y_start, x_stop, y_stop = results['win']
        width = x_stop - x_start
        height = y_stop - y_start

        patch = img[y_start:y_stop, x_start:x_stop]
        if height > patch.shape[0] or width > patch.shape[1]:
            patch = mmcv.impad(patch, shape=(height, width))

        if self.to_float32:
            patch = patch.astype(np.float32)

        results['filename'] = None
        results['ori_filename'] = None
        results['img'] = patch
        results['img_shape'] = patch.shape
        results['ori_shape'] = patch.shape
        results['img_fields'] = ['img']
        return results


# @ROTATED_PIPELINES.register_module()
# class LoadAnnotationPairs(LoadAnnotations):
#     def __init__(self,
#                  with_bbox=True,
#                  with_label=True,
#                  with_mask=False,
#                  with_seg=False,
#                  poly2mask=True,
#                  denorm_bbox=False,
#                  file_client_args=dict(backend='disk')):
#         super(LoadAnnotationPairs, self).__init__(
#             with_bbox=with_bbox,
#             with_label=with_label,
#             with_mask=with_mask,
#             with_seg=with_seg,
#             poly2mask=poly2mask,
#             denorm_bbox=denorm_bbox,
#             file_client_args=file_client_args
#         )

#     def _load_bboxes(self, results):
#         """Private function to load bounding box annotations.
#         Args:
#             results (dict): Result dict from :obj:`mmdet.CustomDataset`.
#         Returns:
#             dict: The dict contains loaded bounding box annotations.
#         """
#         ann_info1 = results['ann_info']['ann1']
#         ann_info2 = results['ann_info']['ann2']
#         # results['gt_bboxes'] = (ann_info1['bboxes'].copy(), ann_info2['bboxes'].copy())
#         bboxes1 = ann_info1['bboxes'].copy()
#         bboxes2 = ann_info2['bboxes'].copy()

#         if self.denorm_bbox:
#             h, w = results['img_shape'][:2]
#             bbox_num1 = bboxes1.shape[0]
#             bbox_num2 = bboxes2.shape[0]
#             if bbox_num1 != 0:
#                 bboxes1[:, 0::2] *= w
#                 bboxes1[:, 1::2] *= h
#             if bbox_num2 != 0:
#                 bboxes2[:, 0::2] *= w
#                 bboxes2[:, 1::2] *= h

#             bboxes1 = bboxes1.astype(np.float32)
#             bboxes2 = bboxes2.astype(np.float32)
        
#         gt_bboxes_ignore1 = ann_info1.get('bboxes_ignore', None)
#         gt_bboxes_ignore2 = ann_info2.get('bboxes_ignore', None)
#         if gt_bboxes_ignore1 is not None and gt_bboxes_ignore2 is not None:
#             results['gt_bboxes_ignore1'] = gt_bboxes_ignore1.copy()
#             results['gt_bboxes_ignore2'] = gt_bboxes_ignore2.copy()

#             results['bbox_fields'].append('gt_bboxes_ignore1')
#             results['bbox_fields'].append('gt_bboxes_ignore2')
        
#         results['gt_bboxes1'] = bboxes1
#         results['gt_bboxes2'] = bboxes2
#         results['bbox_fields'].append('gt_bboxes1')
#         results['bbox_fields'].append('gt_bboxes2')

#         gt_is_group_ofs1 = ann_info1.get('gt_is_group_ofs', None)
#         gt_is_group_ofs2 = ann_info2.get('gt_is_group_ofs', None)
#         if gt_is_group_ofs1 is not None:
#             results['gt_is_group_ofs1'] = gt_is_group_ofs1.copy()
#         if gt_is_group_ofs2 is not None:
#             results['gt_is_group_ofs2'] = gt_is_group_ofs2.copy()

#         return results

#     def _load_labels(self, results):
#         """Private function to load label annotations.
#         Args:
#             results (dict): Result dict from :obj:`mmdet.CustomDataset`.
#         Returns:
#             dict: The dict contains loaded label annotations.
#         """
#         labels1 = results['ann_info']['ann1']['labels'].copy()
#         labels2 = results['ann_info']['ann2']['labels'].copy()
#         results['gt_labels1'] = labels1
#         results['gt_labels2'] = labels2
#         return results

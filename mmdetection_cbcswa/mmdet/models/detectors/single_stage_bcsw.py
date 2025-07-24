# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.core import bbox2result
from mmcv.runner import ModuleList

from ..builder import DETECTORS, build_backbone, build_head, build_neck
from .base import BaseDetector
from ..utils import DeformableConv2d, nchw_to_nlc, nlc_to_nchw
from ..backbones import SwinBlockMMSequence


@DETECTORS.register_module()
class SingleStageDetectorBCSW(BaseDetector):
    """Base class for single-stage detectors.

    Single-stage detectors directly and densely predict bounding boxes on the
    output features of the backbone+neck.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 bbox_head=None,
                 bc_head=None,
                 sw_fusion=False,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(SingleStageDetectorBCSW, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone_ss = build_backbone(backbone)
        self.backbone_rf = build_backbone(backbone)
        if sw_fusion:
            # self.backbone = build_backbone(backbone)
            # # op = (n - (k * d - 1) + 2p / s)
            # self.deform_conv = DeformableConv2d(neck['out_channels']*2,
            #                                     neck['out_channels'],
            #                                     1,
            #                                     padding=0)
            sw_inchannels = [neck['out_channels'] for _ in range(neck['num_outs'])]
            self.sw_module = SwinFusion(sw_inchannels, 
                                        window_size=7,
                                        mlp_ratio=1,
                                        depths=(2, 2, 2, 2, 2),
                                        num_heads=(8, 8, 8, 8, 8),
                                        drop_rate=0.2)

        else:
            # self.backbone = build_backbone(backbone['subbackbone'])
            # self.backbone2 = build_backbone(backbone['subbackbone'])
            self.conv1x1 = nn.Conv2d(neck['out_channels']*2,
                                    neck['out_channels'],
                                    1)
        if neck is not None:
            self.neck = build_neck(neck)

        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = build_head(bbox_head)
        if bc_head is not None:
            bc_head.update(train_cfg=train_cfg)
            bc_head.update(test_cfg=test_cfg)
            self.bc_head = build_head(bc_head)
        else:
            self.bc_head = None

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.sw_fusion = sw_fusion

        self.new_data = dict(gt_bboxes=dict(), gt_labels=dict(), img_metas=dict())
        self.iter = 0

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x1 = self.backbone_ss(img[0])
        x2 = self.backbone_rf(img[1])
        if self.with_neck:
            x1 = self.neck(x1)
            x2 = self.neck(x2)
        return x1, x2

    def forward_dummy(self, img):
        """Used for computing network flops.

        See `mmdetection/tools/analysis_tools/get_flops.py`
        """
        x = self.extract_feat(img)
        outs = self.bbox_head(x)
        return outs

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None):
        """
        Args:
            img (Tensor): Input images of shape (N, C, H, W).
                Typically these should be mean centered and std scaled.
            img_metas (list[dict]): A List of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                :class:`mmdet.datasets.pipelines.Collect`.
            gt_bboxes (list[Tensor]): Each item are the truth boxes for each
                image in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (list[Tensor]): Class indices corresponding to each box
            gt_bboxes_ignore (None | list[Tensor]): Specify which bounding
                boxes can be ignored when computing the loss.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        # super(SingleStageDetectorBCSW, self).forward_train(img, img_metas)
        losses = dict()

        self.img_metas = img_metas

        if self.bc_head is not None:
            if self.bc_head.bc_cfg is not None:
                if self.epoch == 0:
                    gt_bboxes_ss = gt_bboxes
                    gt_labels_ss = gt_labels
                else:
                    gt_bboxes_ss, gt_labels_ss = self.update_gt_ss()
            else:
                gt_bboxes_ss = gt_bboxes
                gt_labels_ss = gt_labels

        x_ss, x_rf = self.extract_feat(img)

        if self.bc_head is not None:

            cls_scores_rf, bbox_preds_rf, centernesses_rf, \
            cls_scores_ss, bbox_preds_ss, centernesses_ss = self.bc_head((x_ss, x_rf))
            
            pre_loss = self.bc_head.loss(
                cls_scores_rf, 
                bbox_preds_rf, 
                centernesses_rf, 
                cls_scores_ss, 
                bbox_preds_ss, 
                centernesses_ss, 
                gt_bboxes,
                gt_bboxes_ss,
                gt_labels,
                gt_labels_ss,
                img_metas,
                gt_bboxes_ignore=None)
            
            losses.update(pre_loss)
        
        if self.sw_fusion:
            # x = [self.deform_conv(torch.cat([x1[i], x2[i]], dim=1)) for i in range(len(x1))]
            x = self.sw_module(x_ss, x_rf)
        else:
            x = [self.conv1x1(torch.cat([x_ss[i], x_rf[i]], dim=1)) for i in range(len(x_rf))]
        # import pdb; pdb.set_trace()
        bbox_loss = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
                                              gt_labels, gt_bboxes_ignore)
        
        losses.update(bbox_loss)
        return losses

    def simple_test(self, img, img_metas, rescale=False):
        """Test function without test-time augmentation.

        Args:
            img (torch.Tensor): Images with shape (N, C, H, W).
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[list[np.ndarray]]: BBox results of each image and classes.
                The outer list corresponds to each image. The inner list
                corresponds to each class.
        """
        x1, x2 = self.extract_feat(img)

        if self.sw_fusion:
            x = self.sw_module(x1, x2)
        else:
            x = [self.conv1x1(torch.cat([x1[i], x2[i]], dim=1)) for i in range(len(x1))]
        
        results_list = self.bbox_head.simple_test(
            x, img_metas, rescale=rescale)
        bbox_results = [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list
        ]
        return bbox_results

    def update_gt_ss(self):
        gt_bboxes_ss = []
        gt_labels_ss = []
        for img_meta in self.img_metas:
            last_img_meta = self.new_data['img_metas'][img_meta['ori_filename']]
            # for l_img_meta in last_img_metas:
            #     if l_img_meta['ori_filename'] == img_meta['ori_filename']:
            #         break
            new_bboxes = self.new_data['gt_bboxes'][img_meta['ori_filename']]
            new_labels = self.new_data['gt_labels'][img_meta['ori_filename']]
            if last_img_meta['flip'] != img_meta['flip']:
                new_bboxes = flip_bboxes(new_bboxes, 'horizontal', img_meta['img_shape'])
            gt_bboxes_ss.append(new_bboxes)
            gt_labels_ss.append(new_labels)
        return gt_bboxes_ss, gt_labels_ss

    def get_new_gt_bboxes(self):
        return self.bc_head.corrected_gts
    
    def get_new_gt_labels(self):
        return self.bc_head.corrected_labels
    
    def get_img_metas(self):
        return self.img_metas
    
    def set_epoch(self, epoch):
        self.epoch = epoch
        self.bc_head.epoch = epoch

    def set_inner_iter(self, iter):
        self.inner_iter = iter
    
    def set_new_data(self, data):
        self.new_data = data

    def set_max_epochs(self, max_epochs):
        self.bc_head.max_epochs = max_epochs
        
    def aug_test(self, imgs, img_metas, rescale=False):
        """Test function with test time augmentation.

        Args:
            imgs (list[Tensor]): the outer list indicates test-time
                augmentations and inner Tensor should have a shape NxCxHxW,
                which contains all images in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch. each dict has image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[list[np.ndarray]]: BBox results of each image and classes.
                The outer list corresponds to each image. The inner list
                corresponds to each class.
        """
        assert hasattr(self.bbox_head, 'aug_test'), \
            f'{self.bbox_head.__class__.__name__}' \
            ' does not support test-time augmentation'

        feats = self.extract_feats(imgs)
        results_list = self.bbox_head.aug_test(
            feats, img_metas, rescale=rescale)
        bbox_results = [
            bbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list
        ]
        return bbox_results

    def onnx_export(self, img, img_metas, with_nms=True):
        """Test function without test time augmentation.

        Args:
            img (torch.Tensor): input images.
            img_metas (list[dict]): List of image information.

        Returns:
            tuple[Tensor, Tensor]: dets of shape [N, num_det, 5]
                and class labels of shape [N, num_det].
        """
        x = self.extract_feat(img)
        outs = self.bbox_head(x)
        # get origin input shape to support onnx dynamic shape

        # get shape as tensor
        img_shape = torch._shape_as_tensor(img)[2:]
        img_metas[0]['img_shape_for_onnx'] = img_shape
        # get pad input shape to support onnx dynamic shape for exporting
        # `CornerNet` and `CentripetalNet`, which 'pad_shape' is used
        # for inference
        img_metas[0]['pad_shape_for_onnx'] = img_shape

        if len(outs) == 2:
            # add dummy score_factor
            outs = (*outs, None)
        # TODO Can we change to `get_bboxes` when `onnx_export` fail
        det_bboxes, det_labels = self.bbox_head.onnx_export(
            *outs, img_metas, with_nms=with_nms)

        return det_bboxes, det_labels

class SwinFusion(nn.Module):
    def __init__(self, 
                 in_channels,
                 window_size,
                 mlp_ratio=4,
                 depths=(2, 2, 2, 2),
                 num_heads=(3, 6, 12, 24),
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 use_abs_pos_embed=False,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                ):
        super(SwinFusion, self).__init__()
        self.in_channels = in_channels
        self.use_abs_pos_embed = use_abs_pos_embed
        num_layers = len(depths)

        # set stochastic depth decay rule
        total_depth = sum(depths)
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, total_depth)
        ]
        self.f_stages = ModuleList()
        for i in range(num_layers):
            stage = SwinBlockMMSequence(
                embed_dims=in_channels[i],
                num_heads=num_heads[i],
                feedforward_channels=int(mlp_ratio * in_channels[i]),
                depth=depths[i],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.f_stages.append(stage)
        
        self.deform_conv1 = DeformableConv2d(in_channels[0],
                                            in_channels[0],
                                            3,
                                            padding=2,
                                            dilation=2)
        self.deform_conv2 = DeformableConv2d(in_channels[0],
                                            in_channels[0],
                                            3,
                                            padding=2,
                                            dilation=2)
        self.conv1 = nn.Conv2d(in_channels[0],
                                 in_channels[0],
                                 1)
        self.conv2 = nn.Conv2d(in_channels[0],
                               in_channels[0],
                               1)
        self.norm1 = LayerNorm(in_channels[0], data_format='channels_first')
        self.norm2 = LayerNorm(in_channels[0], data_format='channels_first')
        
        self.gelu = nn.GELU()
    
    def forward(self, x1, x2):
        outs = []
        for i, f_stage in enumerate(self.f_stages):
            bs, c, h, w = x1[i].shape
            x1_ = x1[i]
            x2_ = x2[i]
            x1_ = nchw_to_nlc(x1_)
            x2_ = nchw_to_nlc(x2_)
            hw_shape = (h, w)
            x1_, x2_, out_hw, _, _, _ = f_stage(x1_, x2_, hw_shape)
            x1_ = nlc_to_nchw(x1_, out_hw)
            x2_ = nlc_to_nchw(x2_, out_hw)
            # take 1
            # x_ = self.conv1x1(torch.cat((x1_, x2_), dim=1))
            # take 2 
            # import pdb; pdb.set_trace()
            x1_ = self.gelu(self.conv1(self.norm1(self.deform_conv1(x1_))))
            x2_ = self.gelu(self.conv2(self.norm2(self.deform_conv2(x2_))))
            x_ =  x1_ + x2_
            outs.append(x_)
            # take 3
            # outs.append(x2_)
            
        return outs

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

def flip_bboxes(pred_bboxes, flip_dir, img_shape):
    if flip_dir == 'horizontal':
            pred_bboxes[:, 0] = img_shape[1] - pred_bboxes[:, 0]
            pred_bboxes[:, 2] = img_shape[1] - pred_bboxes[:, 2]
            pred_bboxes[:, [0, 1, 2, 3]] = pred_bboxes[:, [2, 1, 0, 3]]
            # temp = pred_bboxes[:, 0] # 指针？？
            # pred_bboxes[:, 0] = pred_bboxes[:, 2]
            # pred_bboxes[:, 2] = temp
    elif flip_dir == 'vertical':
            pred_bboxes[:, 1] = img_shape[0] - pred_bboxes[:, 1]
            pred_bboxes[:, 3] = img_shape[0] - pred_bboxes[:, 3]
            pred_bboxes[:, [0, 1, 2, 3]] = pred_bboxes[:, [0, 3, 2, 1]]
    else:
        raise NotImplementedError(flip_dir)
    return pred_bboxes

# Copyright (c) OpenMMLab. All rights reserved.
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule, ModuleList
from mmcv.cnn import build_norm_layer
from mmcv.utils import to_2tuple

from mmdet.models.backbones import WindowMSA
from mmdet.models.utils import nchw_to_nlc, nlc_to_nchw

from mmrotate.core import rbbox2result, norm_angle
from ..builder import ROTATED_DETECTORS, build_backbone, build_head, build_neck
from .base import RotatedBaseDetector
from ..dense_heads import RotatedBCHeadEnsemble

@ROTATED_DETECTORS.register_module()
class RotatedSingleStageDetectorMTBCSWOrac(RotatedBaseDetector):
    """Base class for rotated single-stage detectors.

    Single-stage detectors directly and densely predict bounding boxes on the
    output features of the backbone+neck.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 bbox_head=None,
                 bc_head=None,
                 sw_align=False,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(RotatedSingleStageDetectorMTBCSWOrac, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)
        self.backbone2 = build_backbone(backbone)
        if neck is not None:
            self.neck = build_neck(neck)
        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = build_head(bbox_head)
        if bc_head is not None:
            bc_head.update(train_cfg=train_cfg)
            bc_head.update(test_cfg=test_cfg)
            self.bc_head_ensemble = RotatedBCHeadEnsemble(bc_head)
        else:
            self.bc_head_ensemble = None

        self.conv1x1 = nn.Conv2d(neck['out_channels']*2, neck['out_channels'], 1)
        self.sw_align = sw_align
        if sw_align is not None:
            self.spatial_transformer = SpatialTransformer(neck['out_channels'])

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        # self.new_data = dict(gt_bboxes=dict(), gt_labels=dict(), img_metas=dict())

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        img1, img2 = img
        x1 = self.backbone(img1)
        x2 = self.backbone2(img2)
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
                      gt_bboxes1,
                      gt_labels1,
                      gt_bboxes2,
                      gt_labels2,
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
        losses = dict()
        self.img_metas = img_metas
        x_ss, x_rf = self.extract_feat(img)
        if self.bc_head_ensemble is not None:
            bc_loss = self.bc_head_ensemble.forward_train((x_ss, x_rf), 
                                                          img_metas,
                                                          gt_bboxes2,
                                                          gt_labels2,
                                                          gt_bboxes1,
                                                          gt_labels1)
            
            losses.update(bc_loss)
        if self.sw_align:
            x_ss = self.spatial_transformer(x_ss, x_rf)
        
        img_metas_rf = []
        for img_meta in img_metas:
            img_meta_rf = img_meta.copy()
            img_meta_rf['ori_shape'] = img_meta['ori_shape2']
            img_meta_rf['img_shape'] = img_meta['img_shape2']
            img_meta_rf['pad_shape'] = img_meta['pad_shape2']
            img_meta_rf['scale_factor'] = img_meta['scale_factor2']
            img_metas_rf.append(img_meta_rf)

        x = [self.conv1x1(torch.cat((x_ss[i], x_rf[i]), 1)) for i in range(len(x_rf))]
        bbox_loss = self.bbox_head.forward_train(x, img_metas_rf, gt_bboxes2,
                                              gt_labels2, gt_bboxes_ignore)
        losses.update(bbox_loss)
        return losses

    def simple_test(self, img, img_metas, rescale=False):
        """Test function without test time augmentation.

        Args:
            imgs (list[torch.Tensor]): List of multiple images
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[list[np.ndarray]]: BBox results of each image and classes. \
                The outer list corresponds to each image. The inner list \
                corresponds to each class.
        """
        x1, x2 = self.extract_feat(img)
        if self.sw_align:
            x1 = self.spatial_transformer(x1, x2)

        x = [self.conv1x1(torch.cat((x1[i], x2[i]), 1)) for i in range(len(x1))]
        outs = self.bbox_head(x)
        bbox_list = self.bbox_head.get_bboxes(
            *outs, img_metas, rescale=rescale)

        bbox_results = [
            rbbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in bbox_list
        ]
        return bbox_results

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
            list[list[np.ndarray]]: BBox results of each image and classes. \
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
            rbbox2result(det_bboxes, det_labels, self.bbox_head.num_classes)
            for det_bboxes, det_labels in results_list
        ]
        return bbox_results
    
    def update_gt_ss(self):
        gt_bboxes_ss = []
        gt_labels_ss = []
        for img_meta in self.img_metas:
            last_img_meta = self.new_data['img_metas'][img_meta['ori_filename']]
            new_bboxes = self.new_data['gt_bboxes'][img_meta['ori_filename']]
            new_labels = self.new_data['gt_labels'][img_meta['ori_filename']]
            if last_img_meta['flip']:
                new_bboxes = bbox_flip(new_bboxes, img_meta['img_shape'],  last_img_meta['flip_direction'], version='le90')
            if img_meta['flip']:
                new_bboxes = bbox_flip(new_bboxes, img_meta['img_shape'], img_meta['flip_direction'], version='le90')
            gt_bboxes_ss.append(new_bboxes)
            gt_labels_ss.append(new_labels)
        return gt_bboxes_ss, gt_labels_ss

    def get_new_gt_bboxes(self):
        return self.bc_head_ensemble.corrected_gts
    
    def get_new_gt_labels(self):
        return self.bc_head_ensemble.corrected_labels
    
    def get_img_metas(self):
        return self.img_metas
    
    def set_epoch(self, epoch):
        self.epoch = epoch
        self.bc_head_ensemble.bc_head.epoch = epoch
        self.bc_head_ensemble.bc_head_tc.epoch = epoch

    def set_inner_iter(self, iter):
        self.inner_iter = iter
    
    def set_new_data(self, data):
        self.new_data = data

    def set_max_epochs(self, max_epochs):
        self.bc_head_ensemble.bc_head.max_epochs = max_epochs
        self.bc_head_ensemble.bc_head_tc.max_epochs = max_epochs

def bbox_flip(bboxes, img_shape, direction, version='oc'):
    """Flip bboxes horizontally or vertically.

    Args:
        bboxes(ndarray): shape (..., 5*k)
        img_shape(tuple): (height, width)

    Returns:
        numpy.ndarray: Flipped bounding boxes.
    """
    assert bboxes.shape[-1] % 5 == 0
    orig_shape = bboxes.shape
    bboxes = bboxes.reshape((-1, 5))
    flipped = bboxes.detach().clone()
    if direction == 'horizontal':
        flipped[:, 0] = img_shape[1] - bboxes[:, 0] - 1
    elif direction == 'vertical':
        flipped[:, 1] = img_shape[0] - bboxes[:, 1] - 1
    elif direction == 'diagonal':
        flipped[:, 0] = img_shape[1] - bboxes[:, 0] - 1
        flipped[:, 1] = img_shape[0] - bboxes[:, 1] - 1
        return flipped.reshape(orig_shape)
    else:
        raise ValueError(f'Invalid flipping direction "{direction}"')
    if version == 'oc':
        rotated_flag = (bboxes[:, 4] != np.pi / 2)
        flipped[rotated_flag, 4] = np.pi / 2 - bboxes[rotated_flag, 4]
        flipped[rotated_flag, 2] = bboxes[rotated_flag, 3]
        flipped[rotated_flag, 3] = bboxes[rotated_flag, 2]
    else:
        flipped[:, 4] = norm_angle(np.pi - bboxes[:, 4], version)
    return flipped.reshape(orig_shape)

class OffsetWMCA(WindowMSA):
    """Window based multi-head cross-attention (W-MSA) Offset Prediction module with relative
    position bias.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (tuple[int]): The height and width of the window.
        qkv_bias (bool, optional):  If True, add a learnable bias to q, k, v.
            Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Default: 0.0
        proj_drop_rate (float, optional): Dropout ratio of output. Default: 0.
        init_cfg (dict | None, optional): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 out_dims,
                 num_heads,
                 window_size,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0.,
                 proj_drop_rate=0.,
                 init_cfg=None):

        super(OffsetWMCA, self).__init__(embed_dims,
                                  num_heads,
                                  window_size,
                                  qkv_bias=qkv_bias,
                                  qk_scale=qk_scale,
                                  attn_drop_rate=attn_drop_rate,
                                  proj_drop_rate=proj_drop_rate,
                                  init_cfg=init_cfg)
        # self.qkv2 = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        # only use x1to2
        # self.proj = nn.Linear(embed_dims, out_dims)
        # use both
        self.proj = nn.Linear(embed_dims * 2, out_dims)
        # self._init_weight()

    def _init_weight(self):
        nn.init.constant_(self.proj.weight, 0.)
        nn.init.constant_(self.proj.bias, 0.)

    def forward(self, x1, x2, mask=None):
        # x1: sensed ; x2: reference
        assert x1.shape == x2.shape
        B, N, C = x1.shape
        # import pdb; pdb.set_trace()
        qkv1 = self.qkv(x1).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv2 = self.qkv(x2).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)

        # make torchscript happy (cannot use tensor as tuple)
        q1, k1, v1 = qkv1[0], qkv1[1], qkv1[2]
        q2, k2, v2 = qkv2[0], qkv2[1], qkv2[2]

        attn1 = self._get_attn(q2, k1, x1.shape, mask)
        attn2 = self._get_attn(q1, k2, x1.shape, mask)

        x1to2 = (attn1 @ v1).transpose(1, 2).reshape(B, N, C)
        # x1offset = self.proj(x1to2)
        # x1to2 = self.proj_drop(x1to2)

        x2to1 = (attn2 @ v2).transpose(1, 2).reshape(B, N, C)
        # x2to1 = self.proj2(x2to1)
        # x2to1 = self.proj_drop(x2to1)
        ## using only x1to2
        # return x1offset#, x2to1

        ## using x1to2 and x2to1
        x1offset = self.proj(torch.cat([x1to2, x2to1], dim=-1))
        return x1offset#, x2

    def _get_attn(self, q, k, shape, mask=None):
        B, N, C = shape

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N,
                             N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        return attn


class OffsetShiftWMCA(BaseModule):
    """Shifted Window Multihead Cross-Attention Module.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): The height and width of the window.
        shift_size (int, optional): The shift step of each window towards
            right-bottom. If zero, act as regular window-msa. Defaults to 0.
        qkv_bias (bool, optional): If True, add a learnable bias to q, k, v.
            Default: True
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Defaults: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Defaults: 0.
        proj_drop_rate (float, optional): Dropout ratio of output.
            Defaults: 0.
        dropout_layer (dict, optional): The dropout_layer used before output.
            Defaults: dict(type='DropPath', drop_prob=0.).
        init_cfg (dict, optional): The extra config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 out_dims,
                 num_heads,
                 window_size,
                 shift_size=0,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0,
                 proj_drop_rate=0,
                 dropout_layer=dict(type='DropPath', drop_prob=0.),
                 init_cfg=None):
        super().__init__(init_cfg)

        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= self.shift_size < self.window_size
        self.out_dims = out_dims

        self.w_mca = OffsetWMCA(
            embed_dims=embed_dims,
            out_dims=out_dims,
            num_heads=num_heads,
            window_size=to_2tuple(window_size),
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
            init_cfg=None)

        # self.drop = build_dropout(dropout_layer)
    
    def forward(self, input_query1, input_query2, hw_shape):
        B, L, C = input_query1.shape
        H, W = hw_shape
        assert L == H * W, 'input feature has wrong size'
        query1 = input_query1.view(B, H, W, C)
        query2 = input_query2.view(B, H, W, C)

        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        query1 = F.pad(query1, (0, 0, 0, pad_r, 0, pad_b))
        query2 = F.pad(query2, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = query1.shape[1], query1.shape[2]

        # cyclic shift
        if self.shift_size > 0:
            shifted_query1 = torch.roll(
                query1,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2))
            shifted_query2 = torch.roll(
                query2,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2))
            # calculate attention mask for SW-MSA
            img_mask = torch.zeros((1, H_pad, W_pad, 1), device=query1.device)
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            # nW, window_size, window_size, 1
            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(
                -1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0,
                                              float(-100.0)).masked_fill(
                                                  attn_mask == 0, float(0.0))
        else:
            shifted_query1 = query1
            shifted_query2 = query2
            attn_mask = None
        
        query_windows1 = self.window_partition(shifted_query1) # nW*B, window_size, window_size, C
        query_windows1 = query_windows1.view(-1, self.window_size**2, C) # nW*B, window_size*window_size, C
        query_windows2 = self.window_partition(shifted_query2) # nW*B, window_size, window_size, C
        query_windows2 = query_windows2.view(-1, self.window_size**2, C) # nW*B, window_size*window_size, C

        # W-MCA/SW-MCA (nW*B, window_size*window_size, C)
        # attn_windows1, attn_windows2 = self.w_mca(query_windows1, query_windows2, mask=attn_mask)
        attn_windows1 = self.w_mca(query_windows1, query_windows2, mask=attn_mask)

        # merge windows
        attn_windows1 = attn_windows1.view(-1, self.window_size,
                                         self.window_size, self.out_dims) # offset prediction
        # attn_windows2 = attn_windows2.view(-1, self.window_size,
        #                                  self.window_size, C)
        # B H' W' C
        shifted_x1 = self.window_reverse(attn_windows1, H_pad, W_pad)
        # shifted_x2 = self.window_reverse(attn_windows2, H_pad, W_pad)
        # reverse cyclic shift
        if self.shift_size > 0:
            x1 = torch.roll(
                shifted_x1,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2))
            # x2 = torch.roll(
            #     shifted_x2,
            #     shifts=(self.shift_size, self.shift_size),
            #     dims=(1, 2))
        else:
            x1 = shifted_x1
            # x2 = shifted_x2

        if pad_r > 0 or pad_b:
            x1 = x1[:, :H, :W, :].contiguous()
            # x2 = x2[:, :H, :W, :].contiguous()

        # x1 = x1.view(B, H * W, self.out_dims) # offset prediction
        x1 = x1.permute(0, 3, 1, 2)
        # x2 = x2.view(B, H * W, C)
        dx = x1[:, 0, :, :]
        dy = x1[:, 1, :, :]

        batch_size, height, width = dx.shape

        x_mesh, y_mesh = meshgrid(height, width)

        x_mesh = x_mesh.expand([batch_size, height, width])
        y_mesh = y_mesh.expand([batch_size, height, width])
        x_new = dx + x_mesh
        y_new = dy + y_mesh

        # my bilinear / nearest
        x1 = interpolate(input_query1.view(B, H, W, C).permute(0,3,1,2), x_new, y_new, mode='bilinear')
        x1 = nchw_to_nlc(x1)
        x2 = input_query2

        return x1, x2

    def window_reverse(self, windows, H, W):
        """
        Args:
            windows: (num_windows*B, window_size, window_size, C)
            H (int): Height of image
            W (int): Width of image
        Returns:
            x: (B, H, W, C)
        """
        window_size = self.window_size
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size,
                         window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def window_partition(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        window_size = self.window_size
        x = x.view(B, H // window_size, window_size, W // window_size,
                   window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size, window_size, C)
        return windows

class OPBlock(BaseModule):
    def __init__(self,
                 embed_dims,
                 out_dims,
                 num_heads,
                 window_size=7,
                 shift=False,
                 qkv_bias=True,
                 qk_scale=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),                 
                 ):
        super(OPBlock, self).__init__()
        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = OffsetShiftWMCA(
            embed_dims=embed_dims,
            out_dims=out_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale)

    def forward(self, x1, x2, hw_shape):
        x1_norm = self.norm1(x1)
        x2_norm = self.norm1(x2)
        x1, x2 = self.attn(x1_norm, x2_norm, hw_shape)

        return x1, x2


class OPBlockSequence(BaseModule):
    def __init__(self,
                 embed_dims,
                 out_dims,
                 num_heads,
                 depth,
                 window_size=7,
                 qkv_bias=True,
                 qk_scale=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN')):
        super(OPBlockSequence, self).__init__()
        self.out_dims = out_dims
        self.blocks = ModuleList()
        for i in range(depth):
            block = OPBlock(
                embed_dims=embed_dims,
                out_dims=out_dims,
                num_heads=num_heads,
                window_size=window_size,
                shift=False if i % 2 == 0 else True,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg)
            self.blocks.append(block)

    def forward(self, x1, x2, hw_shape):
        for block in self.blocks:
            x1, x2 = block(x1, x2, hw_shape) # nlc
        return x1, x2, hw_shape#, x1, x2, hw_shape


class SpatialTransformer(nn.Module):
    def __init__(self,
                 in_channels,
                 window_size=7,
                 mlp_ratio=1,
                 depths=(2, 2, 2, 2, 2),
                 num_heads=(8, 8, 8, 8, 8),
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 use_abs_pos_embed=False,
                 with_cp=False,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),):
        super().__init__()
        self.in_channels = in_channels

        num_layers = len(depths)
        total_depth = sum(depths)

        self.p_stages = ModuleList()
        for i in range(num_layers):
            stage = OPBlockSequence(
                embed_dims=in_channels,
                out_dims=2, # 18: 2*3*3
                num_heads=num_heads[i],
                depth=depths[i],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg)
            self.p_stages.append(stage)
        
    def forward(self, ss_feat, rf_feat):
        # deformation_matrix = self.predictor(torch.cat((ss_feat[0], rf_feat[0]), dim=1))
        # ss_offsets = []
        deformed_ss = []
        for i, p_stage in enumerate(self.p_stages):
        # for i in range(len(ss_feat)):
            bs, c, h, w = ss_feat[i].shape
            x_ss = ss_feat[i]
            x_rf = rf_feat[i]
            # swf
            x_ss = nchw_to_nlc(x_ss)
            x_rf = nchw_to_nlc(x_rf)
            hw_shape = (h, w)
            x_ss, x_rf, out_hw = p_stage(x_ss, x_rf, hw_shape)
            
            x_ss = nlc_to_nchw(x_ss, out_hw)
            deformed_ss.append(x_ss)

            # baseline
            # ss_offset = self.predictor(torch.cat((x_ss, x_rf), 1))
            # ss_offsets.append(ss_offset)

        return deformed_ss


def meshgrid(height, width):
    x_t = torch.matmul(torch.ones([height, 1]), torch.transpose(torch.unsqueeze(torch.linspace(0.0, width -1.0, width), 1), 1, 0))
    y_t = torch.matmul(torch.unsqueeze(torch.linspace(0.0, height - 1.0, height), 1), torch.ones([1, width]))

    x_t = x_t.expand([height, width]).cuda()
    y_t = y_t.expand([height, width]).cuda()

    return x_t, y_t

def repeat(x, n_repeats):
    rep = torch.transpose(torch.unsqueeze(torch.ones(n_repeats), 1), 1, 0)
    rep = rep.long()
    x = torch.matmul(torch.reshape(x, (-1, 1)), rep).cuda()

    return torch.squeeze(torch.reshape(x, (-1, 1)))


def interpolate(im, x, y, mode='bilinear'):
    im = im.permute(0, 2, 3, 1)

    im = F.pad(im, (0,0,1,1,1,1,0,0))

    batch_size, height, width, channels = im.shape

    batch_size, out_height, out_width = x.shape

    x = x.reshape(1, -1)
    y = y.reshape(1, -1)

    x = x + 1
    y = y + 1

    max_x = width - 1
    max_y = height - 1

    x0 = torch.floor(x).long()
    x1 = x0 + 1
    y0 = torch.floor(y).long()
    y1 = y0 + 1

    x0 = torch.clamp(x0, 0, max_x)
    x1 = torch.clamp(x1, 0, max_x)
    y0 = torch.clamp(y0, 0, max_y)
    y1 = torch.clamp(y1, 0, max_y)

    dim2 = width
    dim1 = width*height
    base = repeat(torch.arange(0, batch_size)*dim1, out_height*out_width)

    base_y0 = base + y0*dim2
    base_y1 = base + y1*dim2

    idx_a = base_y0 + x0
    idx_b = base_y1 + x0
    idx_c = base_y0 + x1
    idx_d = base_y1 + x1

    # use indices to lookup pixels in the flat image and restore
    # channels dim
    im_flat = torch.reshape(im, [-1, channels])
    im_flat = im_flat.float()
    dim, _ = idx_a.transpose(1,0).shape
    Ia = torch.gather(im_flat, 0, idx_a.transpose(1,0).expand(dim, channels))
    Ib = torch.gather(im_flat, 0, idx_b.transpose(1,0).expand(dim, channels))
    Ic = torch.gather(im_flat, 0, idx_c.transpose(1,0).expand(dim, channels))
    Id = torch.gather(im_flat, 0, idx_d.transpose(1,0).expand(dim, channels))

    # and finally calculate interpolated values
    x1_f = x1.float()
    y1_f = y1.float()

    dx = x1_f - x
    dy = y1_f - y

    wa = (dx * dy).transpose(1,0)
    wb = (dx * (1-dy)).transpose(1,0)
    wc = ((1-dx) * dy).transpose(1,0)
    wd = ((1-dx) * (1-dy)).transpose(1,0)

    # zy: nearest
    if mode == 'nearest':
        # import pdb; pdb.set_trace()
        w = torch.stack([wa,wb,wc,wd], dim=0)
        mw, m_ind = torch.max(w, dim=0)

        wa_ind = torch.where(m_ind==0)
        wb_ind = torch.where(m_ind==1)
        wc_ind = torch.where(m_ind==2)
        wd_ind = torch.where(m_ind==3)
        
        new_wa = wa.new_zeros(wa.shape)
        new_wa[wa_ind] = 1
        new_wb = wa.new_zeros(wb.shape)
        new_wb[wb_ind] = 1
        new_wc = wa.new_zeros(wc.shape)
        new_wc[wc_ind] = 1
        new_wd = wa.new_zeros(wd.shape)
        new_wd[wd_ind] = 1
        output = torch.sum(torch.squeeze(torch.stack([new_wa*Ia, new_wb*Ib, new_wc*Ic, new_wd*Id], dim=1)), 1)
    
    elif mode == 'bilinear':
        # bilinear
        output = torch.sum(torch.squeeze(torch.stack([wa*Ia, wb*Ib, wc*Ic, wd*Id], dim=1)), 1)
    
    output = torch.reshape(output, [-1, out_height, out_width, channels])

    return output.permute(0, 3, 1, 2)

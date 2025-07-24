# Copyright (c) OpenMMLab. All rights reserved.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, Scale
from mmcv.runner import force_fp32

from mmdet.core import (anchor_inside_flags, build_assigner, build_sampler,
                        images_to_levels, levels_to_images, multi_apply, reduce_mean, unmap)
from ..builder import HEADS, build_loss
from .anchor_head import AnchorHead
from mmdet.core.utils import filter_scores_and_topk, select_single_mlvl


@HEADS.register_module()
class ATSSQPreBCHead(AnchorHead):
    """
    ATSS head with QLS and bbox correction.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 pred_kernel_size=3,
                 stacked_convs=4,
                 conv_cfg=None,
                 norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                 reg_decoded_bbox=True,
                 centerness=None,
                 bc_cfg=None,
                 loss_centerness=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 init_cfg=dict(
                     type='Normal',
                     layer='Conv2d',
                     std=0.01,
                     override=dict(
                         type='Normal',
                         name='atss_cls',
                         std=0.01,
                         bias_prob=0.01)),
                 **kwargs):
        self.pred_kernel_size = pred_kernel_size
        self.stacked_convs = stacked_convs
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        super(ATSSQPreBCHead, self).__init__(
            num_classes,
            in_channels,
            reg_decoded_bbox=reg_decoded_bbox,
            init_cfg=init_cfg,
            **kwargs)

        self.sampling = False
        if self.train_cfg:
            self.assigner = build_assigner(self.train_cfg.assigner)
            # SSD sampling=False so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)
        self.loss_centerness = build_loss(loss_centerness)
        self.centerness = centerness
        
        self.bc_cfg = bc_cfg

    def _init_layers(self):
        """Initialize layers of the head."""
        self.relu = nn.ReLU(inplace=True)
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            self.cls_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg))
            self.reg_convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg))
        pred_pad_size = self.pred_kernel_size // 2
        self.atss_cls = nn.Conv2d(
            self.feat_channels,
            self.num_anchors * self.cls_out_channels,
            self.pred_kernel_size,
            padding=pred_pad_size)
        self.atss_reg = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * 4,
            self.pred_kernel_size,
            padding=pred_pad_size)
        self.atss_centerness = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * 1,
            self.pred_kernel_size,
            padding=pred_pad_size)

        self.scales = nn.ModuleList(
            [Scale(1.0) for _ in self.prior_generator.strides])

    def forward(self, feats):
        """Forward features from the upstream network.

        Args:
            feats (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: Usually a tuple of classification scores and bbox prediction
                cls_scores (list[Tensor]): Classification scores for all scale
                    levels, each is a 4D-tensor, the channels number is
                    num_anchors * num_classes.
                bbox_preds (list[Tensor]): Box energies / deltas for all scale
                    levels, each is a 4D-tensor, the channels number is
                    num_anchors * 4.
        """
        return multi_apply(self.forward_single, feats, self.scales)

    def forward_single(self, feat, scale):
        """Forward feature of a single scale level.

        Args:
            x (Tensor): Features of a single scale level.
            scale (:obj: `mmcv.cnn.Scale`): Learnable scale module to resize
                the bbox prediction.

        Returns:
            tuple:
                cls_score (Tensor): Cls scores for a single scale level
                    the channels number is num_anchors * num_classes.
                bbox_pred (Tensor): Box energies / deltas for a single scale
                    level, the channels number is num_anchors * 4.
                centerness (Tensor): Centerness for a single scale level, the
                    channel number is (N, num_anchors * 1, H, W).
        """        
        cls_feat = feat
        reg_feat = feat

        for cls_conv in self.cls_convs:
            cls_feat = cls_conv(cls_feat)
        for reg_conv in self.reg_convs:
            reg_feat = reg_conv(reg_feat)
        cls_score = self.atss_cls(cls_feat)
        # we just follow atss, not apply exp in bbox_pred
        bbox_pred = scale(self.atss_reg(reg_feat)).float()
        centerness = self.atss_centerness(reg_feat)

        return cls_score, bbox_pred, centerness

    def loss_single(self, anchors, cls_score, bbox_pred, centerness, labels,
                    label_weights, bbox_targets, num_total_samples):
        """Compute loss of a single scale level.

        Args:
            cls_score (Tensor): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W).
            bbox_pred (Tensor): Box energies / deltas for each scale
                level with shape (N, num_anchors * 4, H, W).
            anchors (Tensor): Box reference for each scale level with shape
                (N, num_total_anchors, 4).
            labels (Tensor): Labels of each anchors with shape
                (N, num_total_anchors).
            label_weights (Tensor): Label weights of each anchor with shape
                (N, num_total_anchors)
            bbox_targets (Tensor): BBox regression targets of each anchor
                weight shape (N, num_total_anchors, 4).
            num_total_samples (int): Number os positive samples that is
                reduced over all GPUs.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """

        anchors = anchors.reshape(-1, 4)
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(
            -1, self.cls_out_channels).contiguous()
        bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4)
        centerness = centerness.permute(0, 2, 3, 1).reshape(-1)
        bbox_targets = bbox_targets.reshape(-1, 4)
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        
        # classification loss
        loss_cls = self.loss_cls(
            cls_score, labels, label_weights, avg_factor=num_total_samples)
        
        # FG cat_id: [0, num_classes -1], BG cat_id: num_classes
        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0)
                    & (labels < bg_class_ind)).nonzero().squeeze(1)
        
        if len(pos_inds) > 0:
            pos_bbox_targets = bbox_targets[pos_inds]
            pos_bbox_pred = bbox_pred[pos_inds]
            pos_anchors = anchors[pos_inds]
            pos_centerness = centerness[pos_inds]

            centerness_targets = self.centerness_target(
                pos_anchors, pos_bbox_targets)
            pos_decode_bbox_pred = self.bbox_coder.decode(
                pos_anchors, pos_bbox_pred)

            # regression loss
            loss_bbox = self.loss_bbox(
                pos_decode_bbox_pred,
                pos_bbox_targets,
                weight=centerness_targets,
                avg_factor=1.0)

            # centerness loss
            loss_centerness = self.loss_centerness(
                pos_centerness,
                centerness_targets,
                avg_factor=num_total_samples)

        else:
            loss_bbox = bbox_pred.sum() * 0
            loss_centerness = centerness.sum() * 0
            centerness_targets = bbox_targets.new_tensor(0.)

        return loss_cls, loss_bbox, loss_centerness, centerness_targets.sum()

    @force_fp32(apply_to=('cls_scores', 'bbox_preds', 'centernesses'))
    def loss(self,
             cls_scores,
             bbox_preds,
             centernesses,
             gt_bboxes,
             gt_labels,
             img_metas,
             gt_bboxes_ignore=None):
        """Compute losses of the head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Box energies / deltas for each scale
                level with shape (N, num_anchors * 4, H, W)
            centernesses (list[Tensor]): Centerness for each scale
                level with shape (N, num_anchors * 1, H, W)
            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (list[Tensor]): class indices corresponding to each box
            img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            gt_bboxes_ignore (list[Tensor] | None): specify which bounding
                boxes can be ignored when computing the loss.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels
        num_level = len(cls_scores)
        batch_size = cls_scores[0].shape[0]

        device = cls_scores[0].device
        anchor_list, valid_flag_list = self.get_anchors(
            featmap_sizes, img_metas, device=device)
        label_channels = self.cls_out_channels if self.use_sigmoid_cls else 1

        cls_reg_targets = self.get_targets(
            anchor_list,
            valid_flag_list,
            gt_bboxes,
            img_metas,
            gt_bboxes_ignore_list=gt_bboxes_ignore,
            gt_labels_list=gt_labels,
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            label_channels=label_channels)
        if cls_reg_targets is None:
            return None

        (anchor_list, labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, quality_targets_list, num_total_pos, num_total_neg, pos_matched_gt_inds) = cls_reg_targets

        num_total_samples = reduce_mean(
            torch.tensor(num_total_pos, dtype=torch.float,
                         device=device)).item()
        num_total_samples = max(num_total_samples, 1.0)
                
        losses_cls, losses_bbox, loss_centerness,\
            bbox_avg_factor= multi_apply(
                self.loss_single,
                anchor_list,
                cls_scores,
                bbox_preds,
                centernesses,
                labels_list,
                label_weights_list,
                bbox_targets_list,
                num_total_samples=num_total_samples)
        
        bbox_avg_factor = sum(bbox_avg_factor)
        bbox_avg_factor = reduce_mean(bbox_avg_factor).clamp_(min=1).item()
        losses_bbox = list(map(lambda x: x / bbox_avg_factor, losses_bbox))

        return dict(
            loss_cls=losses_cls,
            loss_bbox=losses_bbox,
            loss_centerness=loss_centerness,
            )#, quality_targets_list

    # target correction for sensed modality
    def get_corrected_gts(self,
                          x,
                          img_metas,
                          gt_bboxes,
                          gt_labels):
        cls_scores, bbox_preds, centernesses = self(x)

        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.prior_generator.num_levels

        device = cls_scores[0].device
        anchor_list, valid_flag_list = self.get_anchors(
            featmap_sizes, img_metas, device=device)
        label_channels = self.cls_out_channels if self.use_sigmoid_cls else 1

        cls_reg_targets = self.get_targets(
            anchor_list,
            valid_flag_list,
            gt_bboxes,
            img_metas,
            gt_bboxes_ignore_list=None,
            gt_labels_list=gt_labels,
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            label_channels=label_channels)
        if cls_reg_targets is None:
            return None
        
        (anchor_list, labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, quality_targets_list, num_total_pos, num_total_neg, pos_matched_gt_inds) = cls_reg_targets

        if self.bc_cfg is not None:
            new_gt_bboxes, new_gt_labels = self.gt_correction(anchor_list,
                    cls_scores, 
                    bbox_preds, 
                    labels_list,
                    quality_targets_list, 
                    gt_bboxes,
                    gt_labels,
                    pos_matched_gt_inds,
                    img_metas=img_metas)
            
            return new_gt_bboxes, new_gt_labels
        else:
            return gt_bboxes, gt_labels

    def gt_correction(self, 
                      anchors, 
                      cls_scores, 
                      bbox_preds, 
                      labels, 
                      quality_targets,
                      gt_bboxes, 
                      gt_labels, 
                      pos_matched_gt_inds,
                      img_metas=None):
        num_imgs = len(pos_matched_gt_inds)
        # by levels to by images
        cls_score_list = levels_to_images(cls_scores, self.cls_out_channels, num_imgs)
        bbox_pred_list = levels_to_images(bbox_preds, 4, num_imgs)

        flatten_cls_scores = torch.cat(cls_score_list)
        flatten_bbox_preds = torch.cat(bbox_pred_list)

        anchor_list = levels_to_images(anchors, 4, num_imgs)
        label_list = levels_to_images(labels, 1, num_imgs)
        quality_target_list = levels_to_images(quality_targets, 1, num_imgs)

        flatten_anchors = torch.cat(anchor_list)
        flatten_labels = torch.cat(label_list)
        flatten_quality_targets = torch.cat(quality_target_list)

        gt_num_per_image = [bboxes.size(0) for bboxes in gt_bboxes]
        gt_bboxes_sumnum = [0]*num_imgs
        for i in range(num_imgs):
            gt_bboxes_sumnum[i] = gt_num_per_image[i]
            if i>0:
                gt_bboxes_sumnum[i] += gt_bboxes_sumnum[i-1]
                pos_matched_gt_inds[i] += gt_bboxes_sumnum[i-1]

        flatten_gt_bboxes = torch.cat(gt_bboxes, dim=0)
        flatten_gt_labels = torch.cat(gt_labels)
        pos_matched_gt_inds = torch.cat(pos_matched_gt_inds)
        
        bg_class_ind = self.num_classes
        pos_inds = ((flatten_labels >= 0)
                    & (flatten_labels < bg_class_ind)).nonzero().squeeze(1)
        if len(pos_inds) > 0:
            pos_bbox_pred = flatten_bbox_preds[pos_inds]
            pos_cls_score = flatten_cls_scores[pos_inds]
            pos_labels = flatten_labels[pos_inds]
            pos_anchors = flatten_anchors[pos_inds]
            pos_quality_target = flatten_quality_targets[pos_inds]
            
            if self.num_classes == 1:
                pos_prob = pos_cls_score.sigmoid()
            else:
                pos_prob = torch.diag(pos_cls_score[:, pos_labels])
                pos_prob = pos_prob.sigmoid()
                
            pos_bbox_preds_bags = []
            pos_confidence_bags = []
            correct_mask = flatten_gt_bboxes.new_ones((flatten_gt_bboxes.size(0),), dtype=torch.long)
            gt_bboxes_sumnum.insert(0, 0)

            # batch adaptive threshold selection
            if 'at' in self.bc_cfg['sample_selection']:
                if self.bc_cfg['score'] == 'q*':
                    thrhold = pos_quality_target.mean()# + pos_quality_target.std()
                elif self.bc_cfg['score'] == 'prob':
                    thrhold = pos_prob.mean()# + pos_prob.std()
                else:
                    raise NotImplementedError(self.bc_cfg['score'])

            for i in range(flatten_gt_bboxes.size(0)):
                mask = pos_matched_gt_inds==i
                # hard threshold
                if 'ht' in self.bc_cfg['sample_selection']:
                    mask_h = pos_prob>=0.3
                    mask = mask & mask_h

                if self.bc_cfg['score'] == 'q*':
                    conf_bag = pos_quality_target[mask]
                elif self.bc_cfg['score'] == 'prob':
                    conf_bag = pos_prob[mask]
                else:
                    raise NotImplementedError(self.bc_cfg['score'])

                bbox_bag = pos_bbox_pred[mask,:]
                anchors_bag = pos_anchors[mask,:]

                # batch adaptive threshold selection / sample topk selection
                # if self.bc_cfg['sample_selection'] in ['at', 'topk']:
                if 'at' in self.bc_cfg['sample_selection']:
                    mask2 = conf_bag > thrhold

                    conf_bag = conf_bag[mask2]
                    bbox_bag = bbox_bag[mask2,:]
                    anchors_bag = anchors_bag[mask2,:]

                if 'topk' in self.bc_cfg['sample_selection']:
                    mask3 = sample_selection(conf_bag, 'topk')
                    mask3 = mask3.long()

                    conf_bag = conf_bag[mask3]
                    bbox_bag = bbox_bag[mask3,:]
                    anchors_bag = anchors_bag[mask3,:]

                decoded_bbox_bag = self.bbox_coder.decode(
                    anchors_bag, bbox_bag)
            
                pos_bbox_preds_bags.append(decoded_bbox_bag)
                pos_confidence_bags.append(conf_bag)
                
            
            correct_mask = correct_mask.bool()
            
            if torch.all(~correct_mask):
                corrected_gts = [flatten_gt_bboxes.new_zeros((0, 4)) for _ in range(num_imgs)]
                corrected_labels = [flatten_gt_labels.new_zeros(0,) for _ in range(num_imgs)]
            else:
                corrected_gts = self.bbox_correction(pos_bbox_preds_bags, 
                                           pos_confidence_bags, 
                                           flatten_gt_bboxes[correct_mask,:], 
                                           self.epoch)
                corrected_gts = corrected_gts.detach()
                corrected_gts = corrected_gts.split(gt_num_per_image, 0)
                
                corrected_labels = flatten_gt_labels[correct_mask].detach().split(gt_num_per_image, 0)
        else:
            corrected_gts = gt_bboxes.copy()
            corrected_labels = gt_labels.copy()
            
        self.corrected_gts = corrected_gts
        self.corrected_labels = corrected_labels

        return corrected_gts, corrected_labels
    
    def bbox_correction(self, pos_dec_bbox_preds, pos_scores, gt_bboxes, epoch):
        if epoch < round(self.max_epochs * self.bc_cfg['gamma']):
            beta = epoch / (round(self.max_epochs * self.bc_cfg['gamma']) - 1) * self.bc_cfg['beta']
            # beta = self.bc_cfg['beta']
        else:
            beta = self.bc_cfg['beta']

        outs = []
        for i in range(gt_bboxes.size(0)):
            gt_bbox = gt_bboxes[i:(i+1),:]
            if pos_dec_bbox_preds[i].size(0) > 0:
                bbox_preds = pos_dec_bbox_preds[i]
                # type 1
                # confidence = pos_scores[i].unsqueeze(-1) * beta
                # out = confidence * bbox_preds + (1 - confidence) * gt_bbox.expand(confidence.shape[0], -1)
                # type 2
                confidence = torch.softmax(pos_scores[i].unsqueeze(-1), 0)
                # avg_bbox_pred = torch.sum(confidence * bbox_preds, 0)
                # out = beta * avg_bbox_pred + (1 - beta) * gt_bbox

                # only update box center
                gt_w = gt_bbox[:, 2] - gt_bbox[:, 0]
                gt_h = gt_bbox[:, 3] - gt_bbox[:, 1]
                gt_cx = (gt_bbox[:, 0] + gt_bbox[:, 2]) / 2.0
                gt_cy = (gt_bbox[:, 1] + gt_bbox[:, 3]) / 2.0
                gt_point = torch.stack((gt_cx, gt_cy), dim=1)

                preds_cx = (bbox_preds[:, 0] + bbox_preds[:, 2]) / 2.0
                preds_cy = (bbox_preds[:, 1] + bbox_preds[:, 3]) / 2.0
                bbox_points = torch.stack((preds_cx, preds_cy), dim=1)
                avg_bbpx_point = torch.sum(confidence * bbox_points, 0)

                # out_point = confidence * bbox_points + (1 - confidence) * gt_point.expand(confidence.shape[0], -1)
                # out_point = out_point.mean(dim=0, keepdim=True)
                out_point = beta * avg_bbpx_point + (1 - beta) * gt_point

                out = torch.cat([out_point[:, 0] - gt_w / 2.0, out_point[:, 1] - gt_h / 2.0,\
                                 out_point[:, 0] + gt_w / 2.0, out_point[:, 1] + gt_h / 2.0], 0)
                out = out.unsqueeze(0)
                # import pdb; pdb.set_trace()
                ### for analysis
                # out = bbox_preds

                # out = out.mean(dim=0, keepdim=True)

            else:
                out = gt_bbox
            outs.append(out)
        return torch.cat(outs,0)

    def centerness_target(self, anchors, gts):
        # only calculate pos centerness targets, otherwise there may be nan
        anchors_cx = (anchors[:, 2] + anchors[:, 0]) / 2
        anchors_cy = (anchors[:, 3] + anchors[:, 1]) / 2
        l_ = anchors_cx - gts[:, 0]
        t_ = anchors_cy - gts[:, 1]
        r_ = gts[:, 2] - anchors_cx
        b_ = gts[:, 3] - anchors_cy

        left_right = torch.stack([l_, r_], dim=1)
        top_bottom = torch.stack([t_, b_], dim=1)
        if self.centerness == 0:
            centerness = torch.sqrt(
                (left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) *
                (top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0]))
        elif self.centerness == 1:
            r = (top_bottom.sum(dim=-1) + left_right.sum(dim=-1)) / 2
            centerness = (left_right.min(dim=-1)[0] + top_bottom.min(dim=-1)[0]) / r
        centerness = torch.clamp(centerness, min=0, max=1)
        assert not torch.isnan(centerness).any()
        return centerness

    def get_targets(self,
                    anchor_list,
                    valid_flag_list,
                    gt_bboxes_list,
                    img_metas,
                    gt_bboxes_ignore_list=None,
                    gt_labels_list=None,
                    cls_scores=None,
                    bbox_preds=None,
                    label_channels=1,
                    unmap_outputs=True):
        """Get targets for ATSS head.

        This method is almost the same as `AnchorHead.get_targets()`. Besides
        returning the targets as the parent method does, it also returns the
        anchors as the first element of the returned tuple.
        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Box energies / deltas for each scale
                level with shape (N, num_anchors * 4, H, W)
        """
        num_imgs = len(img_metas)
        assert len(anchor_list) == len(valid_flag_list) == num_imgs

        # anchor number of multi levels
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        num_level_anchors_list = [num_level_anchors] * num_imgs

        # concat all level anchors and flags to a single tensor
        for i in range(num_imgs):
            assert len(anchor_list[i]) == len(valid_flag_list[i])
            anchor_list[i] = torch.cat(anchor_list[i])
            valid_flag_list[i] = torch.cat(valid_flag_list[i])

        # compute targets for each image
        if gt_bboxes_ignore_list is None:
            gt_bboxes_ignore_list = [None for _ in range(num_imgs)]
        if gt_labels_list is None:
            gt_labels_list = [None for _ in range(num_imgs)]
        if cls_scores is None:
            cls_scores = [None for _ in range(num_imgs)]
        if bbox_preds is None:
            bbox_preds = [None for _ in range(num_imgs)]
        
        num_levels = len(cls_scores)
        cls_score_list = []
        bbox_pred_list = []

        # mlvl_cls_score_list = [
        #     cls_score.permute(0, 2, 3, 1).reshape(
        #         num_imgs, -1, self.num_base_priors * self.cls_out_channels)
        #     for cls_score in cls_scores
        # ]
        # mlvl_bbox_pred_list = [
        #     bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1,
        #                                           self.num_base_priors * 4)
        #     for bbox_pred in bbox_preds
        # ]
        mlvl_cls_score_list = [
            cls_score.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.cls_out_channels)
            for cls_score in cls_scores
        ]
        mlvl_bbox_pred_list = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]

        for i in range(num_imgs):
            mlvl_cls_tensor_list = [
                mlvl_cls_score_list[j][i] for j in range(num_levels)
            ]
            mlvl_bbox_tensor_list = [
                mlvl_bbox_pred_list[j][i] for j in range(num_levels)
            ]
            cat_mlvl_cls_score = torch.cat(mlvl_cls_tensor_list, dim=0)
            cat_mlvl_bbox_pred = torch.cat(mlvl_bbox_tensor_list, dim=0)
            cls_score_list.append(cat_mlvl_cls_score)
            bbox_pred_list.append(cat_mlvl_bbox_pred)

        (all_anchors, all_labels, all_label_weights, all_bbox_targets,
         all_bbox_weights, all_quality_targets, pos_inds_list, neg_inds_list, pos_matched_gt_inds) = multi_apply(
             self._get_target_single,
             anchor_list,
             valid_flag_list,
             num_level_anchors_list,
             gt_bboxes_list,
             gt_bboxes_ignore_list,
             gt_labels_list,
             img_metas,
             cls_score_list,
             bbox_pred_list,
             label_channels=label_channels,
             unmap_outputs=unmap_outputs)
        # no valid anchors
        if any([labels is None for labels in all_labels]):
            return None
        # sampled anchors of all images
        num_total_pos = sum([max(inds.numel(), 1) for inds in pos_inds_list])
        num_total_neg = sum([max(inds.numel(), 1) for inds in neg_inds_list])
        
        # split targets to a list w.r.t. multiple levels
        anchors_list = images_to_levels(all_anchors, num_level_anchors)
        labels_list = images_to_levels(all_labels, num_level_anchors)
        label_weights_list = images_to_levels(all_label_weights,
                                              num_level_anchors)
        bbox_targets_list = images_to_levels(all_bbox_targets,
                                             num_level_anchors)
        bbox_weights_list = images_to_levels(all_bbox_weights,
                                             num_level_anchors)
        quality_targets_list = images_to_levels(all_quality_targets,
                                             num_level_anchors)
        return (anchors_list, labels_list, label_weights_list,
                bbox_targets_list, bbox_weights_list, quality_targets_list, num_total_pos,
                num_total_neg, pos_matched_gt_inds)

    def _get_target_single(self,
                           flat_anchors,
                           valid_flags,
                           num_level_anchors,
                           gt_bboxes,
                           gt_bboxes_ignore,
                           gt_labels,
                           img_meta,
                           cls_scores,
                           bbox_preds,
                           label_channels=1,
                           unmap_outputs=True):
        """Compute regression, classification targets for anchors in a single
        image.

        Args:
            flat_anchors (Tensor): Multi-level anchors of the image, which are
                concatenated into a single tensor of shape (num_anchors ,4)
            valid_flags (Tensor): Multi level valid flags of the image,
                which are concatenated into a single tensor of
                    shape (num_anchors,).
            num_level_anchors Tensor): Number of anchors of each scale level.
            gt_bboxes (Tensor): Ground truth bboxes of the image,
                shape (num_gts, 4).
            gt_bboxes_ignore (Tensor): Ground truth bboxes to be
                ignored, shape (num_ignored_gts, 4).
            gt_labels (Tensor): Ground truth labels of each box,
                shape (num_gts,).
            img_meta (dict): Meta info of the image.
            cls_scores (Tensor): Box scores for each scale level
                Has shape (num_anchors * num_classes, H, W)
            bbox_preds (Tensor): Box energies / deltas for each scale
                level with shape (num_anchors * 4, H, W)
            label_channels (int): Channel of label.
            unmap_outputs (bool): Whether to map outputs back to the original
                set of anchors.

        Returns:
            tuple: N is the number of total anchors in the image.
                labels (Tensor): Labels of all anchors in the image with shape
                    (N,).
                label_weights (Tensor): Label weights of all anchor in the
                    image with shape (N,).
                bbox_targets (Tensor): BBox targets of all anchors in the
                    image with shape (N, 4).
                bbox_weights (Tensor): BBox weights of all anchors in the
                    image with shape (N, 4)
                pos_inds (Tensor): Indices of positive anchor with shape
                    (num_pos,).
                neg_inds (Tensor): Indices of negative anchor with shape
                    (num_neg,).
        """
        inside_flags = anchor_inside_flags(flat_anchors, valid_flags,
                                           img_meta['img_shape'][:2],
                                           self.train_cfg.allowed_border)
        if not inside_flags.any():
            return (None, ) * 7
        # assign gt and sample anchors
        anchors = flat_anchors[inside_flags, :]

        num_level_anchors_inside = self.get_num_level_anchors_inside(
            num_level_anchors, inside_flags)
        
        dec_bbox_preds = self.bbox_coder.decode(anchors, bbox_preds)

        assign_result = self.assigner.assign(anchors, num_level_anchors_inside,
                                             gt_bboxes, gt_bboxes_ignore,
                                             gt_labels,
                                             cls_scores=cls_scores,
                                             bbox_preds=dec_bbox_preds) # ATSS assigner

        sampling_result = self.sampler.sample(assign_result, anchors,
                                              gt_bboxes)
        
        num_valid_anchors = anchors.shape[0]
        bbox_targets = torch.zeros_like(anchors)
        bbox_weights = torch.zeros_like(anchors)
        labels = anchors.new_full((num_valid_anchors, ),
                                  self.num_classes,
                                  dtype=torch.long)
        label_weights = anchors.new_zeros(num_valid_anchors, dtype=torch.float)
        quality_targets = torch.clamp(assign_result.max_overlaps, min=0, max=1)
        

        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        if len(pos_inds) > 0:
            if self.reg_decoded_bbox:
                pos_bbox_targets = sampling_result.pos_gt_bboxes
            else:
                pos_bbox_targets = self.bbox_coder.encode(
                    sampling_result.pos_bboxes, sampling_result.pos_gt_bboxes)

            bbox_targets[pos_inds, :] = pos_bbox_targets
            bbox_weights[pos_inds, :] = 1.0
            if gt_labels is None:
                # Only rpn gives gt_labels as None
                # Foreground is the first class since v2.5.0
                labels[pos_inds] = 0
            else:
                labels[pos_inds] = gt_labels[
                    sampling_result.pos_assigned_gt_inds]
            if self.train_cfg.pos_weight <= 0:
                label_weights[pos_inds] = 1.0
            else:
                label_weights[pos_inds] = self.train_cfg.pos_weight
        if len(neg_inds) > 0:
            label_weights[neg_inds] = 1.0
        
        # map up to original set of anchors
        if unmap_outputs:
            num_total_anchors = flat_anchors.size(0)
            anchors = unmap(anchors, num_total_anchors, inside_flags)
            labels = unmap(
                labels, num_total_anchors, inside_flags, fill=self.num_classes)
            label_weights = unmap(label_weights, num_total_anchors,
                                  inside_flags)
            bbox_targets = unmap(bbox_targets, num_total_anchors, inside_flags)
            bbox_weights = unmap(bbox_weights, num_total_anchors, inside_flags)

        return (anchors, labels, label_weights, bbox_targets, bbox_weights, quality_targets,
                pos_inds, neg_inds, sampling_result.pos_assigned_gt_inds)

    def get_num_level_anchors_inside(self, num_level_anchors, inside_flags):
        split_inside_flags = torch.split(inside_flags, num_level_anchors)
        num_level_anchors_inside = [
            int(flags.sum()) for flags in split_inside_flags
        ]
        return num_level_anchors_inside

    @force_fp32(apply_to=('cls_scores', 'bbox_preds'))
    def get_bboxes(self,
                   cls_scores,
                   bbox_preds,
                   centernesses,
                   score_factors=None,
                   img_metas=None,
                   cfg=None,
                   rescale=False,
                   with_nms=True,
                   **kwargs):
        """Transform network outputs of a batch into bbox results.

        Note: When score_factors is not None, the cls_scores are
        usually multiplied by it then obtain the real score used in NMS,
        such as CenterNess in FCOS, IoU branch in ATSS.

        Args:
            cls_scores (list[Tensor]): Classification scores for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * num_classes, H, W).
            bbox_preds (list[Tensor]): Box energies / deltas for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * 4, H, W).
            score_factors (list[Tensor], Optional): Score factor for
                all scale level, each is a 4D-tensor, has shape
                (batch_size, num_priors * 1, H, W). Default None.
            img_metas (list[dict], Optional): Image meta info. Default None.
            cfg (mmcv.Config, Optional): Test / postprocessing configuration,
                if None, test_cfg would be used.  Default None.
            rescale (bool): If True, return boxes in original image space.
                Default False.
            with_nms (bool): If True, do nms before return boxes.
                Default True.

        Returns:
            list[list[Tensor, Tensor]]: Each item in result_list is 2-tuple.
                The first item is an (n, 5) tensor, where the first 4 columns
                are bounding box positions (tl_x, tl_y, br_x, br_y) and the
                5-th column is a score between 0 and 1. The second item is a
                (n,) tensor where each item is the predicted class label of
                the corresponding box.
        """
        assert len(cls_scores) == len(bbox_preds)

        if score_factors is None:
            # e.g. Retina, FreeAnchor, Foveabox, etc.
            with_score_factors = False
        else:
            # e.g. FCOS, PAA, ATSS, AutoAssign, etc.
            with_score_factors = True
            assert len(cls_scores) == len(score_factors)

        num_levels = len(cls_scores)

        featmap_sizes = [cls_scores[i].shape[-2:] for i in range(num_levels)]
        mlvl_priors = self.prior_generator.grid_priors(
            featmap_sizes,
            dtype=cls_scores[0].dtype,
            device=cls_scores[0].device)

        result_list = []

        for img_id in range(len(img_metas)):
            img_meta = img_metas[img_id]
            cls_score_list = select_single_mlvl(cls_scores, img_id)
            bbox_pred_list = select_single_mlvl(bbox_preds, img_id)
            if with_score_factors:
                score_factor_list = select_single_mlvl(score_factors, img_id)
            else:
                score_factor_list = [None for _ in range(num_levels)]

            results = self._get_bboxes_single(cls_score_list, bbox_pred_list,
                                              score_factor_list, mlvl_priors,
                                              img_meta, cfg, rescale, with_nms,
                                              **kwargs)
            result_list.append(results)
        return result_list


def sample_selection(scores, mode='topk'):
    if mode == 'topk':
        if scores.size(0) >= 1:
            mask = torch.topk(scores, 1).indices
            # mask = mask.squeeze(-1)
        else:
            mask = scores.new_ones((scores.size(0),))
    return mask


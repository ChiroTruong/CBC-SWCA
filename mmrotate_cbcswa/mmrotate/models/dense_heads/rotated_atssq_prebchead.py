# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmcv.runner import force_fp32

from mmdet.core import images_to_levels, multi_apply, unmap

from mmrotate.core import obb2hbb, rotated_anchor_inside_flags
from ..builder import ROTATED_HEADS
from .rotated_retina_head import RotatedRetinaHead
from .utils import get_num_level_anchors_inside


@ROTATED_HEADS.register_module()
class RotatedATSSQPreBCHead(RotatedRetinaHead):
    r"""An anchor-based head used in `ATSS
    <https://arxiv.org/abs/1912.02424>`_.

    The head contains two subnetworks. The first classifies anchor boxes and
    the second regresses deltas for the anchors.

    """  # noqa: W605
    # target correction for sensed modality
    def __init__(self,                  
                 num_classes,
                 in_channels,
                 bc_cfg=None,
                 stacked_convs=4,
                 conv_cfg=None,
                 norm_cfg=None,
                 anchor_generator=dict(
                     type='AnchorGenerator',
                     octave_base_scale=4,
                     scales_per_octave=3,
                     ratios=[0.5, 1.0, 2.0],
                     strides=[8, 16, 32, 64, 128]),
                 init_cfg=dict(
                     type='Normal',
                     layer='Conv2d',
                     std=0.01,
                     override=dict(
                         type='Normal',
                         name='retina_cls',
                         std=0.01,
                         bias_prob=0.01)),
                 **kwargs):
        super(RotatedATSSQPreBCHead, self).__init__(num_classes, 
                                                    in_channels, 
                                                    stacked_convs, 
                                                    conv_cfg, 
                                                    norm_cfg, 
                                                    anchor_generator, 
                                                    init_cfg, 
                                                    **kwargs)
        self.bc_cfg = bc_cfg
    
    def get_corrected_gts(self,
                          x,
                          img_metas,
                          gt_bboxes,
                          gt_labels):
        cls_scores, bbox_preds = self(x)

        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.anchor_generator.num_levels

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
            label_channels=label_channels,
            return_sampling_results=True)
        if cls_reg_targets is None:
            return None
        
        (anchor_list, labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, num_total_pos, num_total_neg, sampling_result_list) = cls_reg_targets
        pos_matched_gt_inds = [s.pos_assigned_gt_inds for s in sampling_result_list]

        if self.bc_cfg is not None:
            new_gt_bboxes, new_gt_labels = self.gt_correction(anchor_list,
                    cls_scores, 
                    bbox_preds, 
                    labels_list,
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
                      gt_bboxes, 
                      gt_labels, 
                      pos_matched_gt_inds,
                      img_metas=None):
        num_imgs = len(pos_matched_gt_inds)
        # by levels to by images
        cls_score_list = levels_to_images(cls_scores, self.cls_out_channels, num_imgs)
        bbox_pred_list = levels_to_images(bbox_preds, 5, num_imgs)

        flatten_cls_scores = torch.cat(cls_score_list)
        flatten_bbox_preds = torch.cat(bbox_pred_list)

        anchor_list = levels_to_images(anchors, 5, num_imgs)
        label_list = levels_to_images(labels, 1, num_imgs)

        flatten_anchors = torch.cat(anchor_list)
        flatten_labels = torch.cat(label_list)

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
                thrhold = pos_prob.mean() + pos_prob.std()

            for i in range(flatten_gt_bboxes.size(0)):
                mask = pos_matched_gt_inds==i
                # hard threshold
                if 'ht' in self.bc_cfg['sample_selection']:
                    mask_h = pos_prob>=0.3
                    mask = mask & mask_h

                conf_bag = pos_prob[mask]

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
                corrected_gts = [flatten_gt_bboxes.new_zeros((0, 5)) for _ in range(num_imgs)]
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
        # (cx,cy,w,h,a)
        if epoch < round(self.max_epochs * self.bc_cfg['gamma']):
            beta = epoch / (round(self.max_epochs * self.bc_cfg['gamma']) - 1) * self.bc_cfg['beta']
        else:
            beta = self.bc_cfg['beta']

        outs = []
        for i in range(gt_bboxes.size(0)):
            gt_bbox = gt_bboxes[i:(i+1),:]
            if pos_dec_bbox_preds[i].size(0) > 0:
                bbox_preds = pos_dec_bbox_preds[i]
                confidence = torch.softmax(pos_scores[i].unsqueeze(-1), 0)

                # only update box center
                gt_w = gt_bbox[:, 2]
                gt_h = gt_bbox[:, 3]
                gt_cx = gt_bbox[:, 0]
                gt_cy = gt_bbox[:, 1]
                gt_point = torch.stack((gt_cx, gt_cy), dim=1)
                
                preds_cx = bbox_preds[:, 0]
                preds_cy = bbox_preds[:, 1]
                bbox_points = torch.stack((preds_cx, preds_cy), dim=1)
                avg_bbpx_point = torch.sum(confidence * bbox_points, 0)
                out_point = beta * avg_bbpx_point + (1 - beta) * gt_point

                # angle = gt_bbox[:, -1]
                # preds_angle = bbox_preds[:, -1]
                # out_angle = beta * preds_angle + (1 - beta) * angle
                
                out = torch.cat([out_point[:, 0], out_point[:, 1],\
                                 gt_w, gt_h, gt_bbox[:, -1]], 0)
                out = out.unsqueeze(0)
            else:
                out = gt_bbox
            outs.append(out)
        return torch.cat(outs,0)

    def _get_targets_single(self,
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
        """Compute regression and classification targets for anchors in a
        single image.

        Args:
            flat_anchors (torch.Tensor): Multi-level anchors of the image,
                which are concatenated into a single tensor of shape \
                (num_anchors, 5)
            valid_flags (torch.Tensor): Multi level valid flags of the image,
                which are concatenated into a single tensor of \
                shape (num_anchors,).
            num_level_anchors (torch.Tensor): Number of anchors of each \
                scale level
            gt_bboxes (torch.Tensor): Ground truth bboxes of the image,
                shape (num_gts, 5).
            img_meta (dict): Meta info of the image.
            gt_bboxes_ignore (torch.Tensor): Ground truth bboxes to be \
                ignored, shape (num_ignored_gts, 5).
            img_meta (dict): Meta info of the image.
            gt_labels (torch.Tensor): Ground truth labels of each box,
                shape (num_gts,).
            label_channels (int): Channel of label.
            unmap_outputs (bool): Whether to map outputs back to the original \
                set of anchors.

        Returns:
            tuple:
                labels_list (list[Tensor]): Labels of all anchor
                label_weights_list (list[Tensor]): Label weights of all anchor
                bbox_targets_list (list[Tensor]): BBox targets of all anchor
                bbox_weights_list (list[Tensor]): BBox weights of all anchor
                pos_inds (int): Indices of positive anchor
                neg_inds (int): Indices of negative anchor
                sampling_result: object `SamplingResult`, sampling result.
        """
        inside_flags = rotated_anchor_inside_flags(
            flat_anchors, valid_flags, img_meta['img_shape'][:2],
            self.train_cfg.allowed_border)
        if not inside_flags.any():
            return (None, ) * 7
        # assign gt and sample anchors
        anchors = flat_anchors[inside_flags, :]

        num_level_anchors_inside = get_num_level_anchors_inside(
            num_level_anchors, inside_flags)
        
        dec_bbox_preds = self.bbox_coder.decode(anchors, bbox_preds)
        
        if self.assign_by_circumhbbox is not None:
            gt_bboxes_assign = obb2hbb(gt_bboxes, self.assign_by_circumhbbox)
            assign_result = self.assigner.assign(
                anchors, num_level_anchors_inside, gt_bboxes_assign,
                gt_bboxes_ignore, None if self.sampling else gt_labels,
                cls_scores=cls_scores, bbox_preds=dec_bbox_preds)
        else:
            assign_result = self.assigner.assign(
                anchors, num_level_anchors_inside, gt_bboxes, gt_bboxes_ignore,
                None if self.sampling else gt_labels,
                cls_scores=cls_scores, bbox_preds=dec_bbox_preds)

        sampling_result = self.sampler.sample(assign_result, anchors,
                                              gt_bboxes)

        num_valid_anchors = anchors.shape[0]
        bbox_targets = torch.zeros_like(anchors)
        bbox_weights = torch.zeros_like(anchors)
        labels = anchors.new_full((num_valid_anchors, ),
                                  self.num_classes,
                                  dtype=torch.long)
        label_weights = anchors.new_zeros(num_valid_anchors, dtype=torch.float)

        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        if len(pos_inds) > 0:
            if not self.reg_decoded_bbox:
                pos_bbox_targets = self.bbox_coder.encode(
                    sampling_result.pos_bboxes, sampling_result.pos_gt_bboxes)
            else:
                pos_bbox_targets = sampling_result.pos_gt_bboxes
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
                labels, num_total_anchors, inside_flags,
                fill=self.num_classes)  # fill bg label
            label_weights = unmap(label_weights, num_total_anchors,
                                  inside_flags)
            bbox_targets = unmap(bbox_targets, num_total_anchors, inside_flags)
            bbox_weights = unmap(bbox_weights, num_total_anchors, inside_flags)

        return (anchors, labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds, sampling_result)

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
                    unmap_outputs=True,
                    return_sampling_results=False):
        """Compute regression and classification targets for anchors in
        multiple images.

        Args:
            anchor_list (list[list[Tensor]]): Multi level anchors of each \
                image. The outer list indicates images, and the inner list \
                corresponds to feature levels of the image. Each element of \
                the inner list is a tensor of shape (num_anchors, 5).
            valid_flag_list (list[list[Tensor]]): Multi level valid flags of \
                each image. The outer list indicates images, and the inner \
                list corresponds to feature levels of the image. Each element \
                of the inner list is a tensor of shape (num_anchors, )
            gt_bboxes_list (list[Tensor]): Ground truth bboxes of each image.
            img_metas (list[dict]): Meta info of each image.
            gt_bboxes_ignore_list (list[Tensor]): Ground truth bboxes to be \
                ignored.
            gt_labels_list (list[Tensor]): Ground truth labels of each box.
            label_channels (int): Channel of label.
            unmap_outputs (bool): Whether to map outputs back to the original \
                set of anchors.

        Returns:
            tuple: Usually returns a tuple containing learning targets.

                - labels_list (list[Tensor]): Labels of each level.
                - label_weights_list (list[Tensor]): Label weights of \
                    each level
                - bbox_targets_list (list[Tensor]): BBox targets of each level
                - bbox_weights_list (list[Tensor]): BBox weights of each level
                - num_total_pos (int): Number of positive samples in all images
                - num_total_neg (int): Number of negative samples in all images
            additional_returns: This function enables user-defined returns \
                from self._get_targets_single`. These returns are currently \
                refined to properties at each feature map (HxW dimension).
                The results will be concatenated after the end
        """
        num_imgs = len(img_metas)
        assert len(anchor_list) == len(valid_flag_list) == num_imgs

        # anchor number of multi levels
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        num_level_anchors_list = [num_level_anchors] * num_imgs
        # concat all level anchors to a single tensor
        concat_anchor_list = []
        concat_valid_flag_list = []
        for i in range(num_imgs):
            assert len(anchor_list[i]) == len(valid_flag_list[i])
            concat_anchor_list.append(torch.cat(anchor_list[i]))
            concat_valid_flag_list.append(torch.cat(valid_flag_list[i]))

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

        mlvl_cls_score_list = [
            cls_score.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.cls_out_channels)
            for cls_score in cls_scores
        ]
        mlvl_bbox_pred_list = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 5)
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

        results = multi_apply(
            self._get_targets_single,
            concat_anchor_list,
            concat_valid_flag_list,
            num_level_anchors_list,
            gt_bboxes_list,
            gt_bboxes_ignore_list,
            gt_labels_list,
            img_metas,
            cls_score_list,
            bbox_pred_list,
            label_channels=label_channels,
            unmap_outputs=unmap_outputs)
        (all_anchors, all_labels, all_label_weights, all_bbox_targets, all_bbox_weights,
         pos_inds_list, neg_inds_list, sampling_results_list) = results
        # rest_results = list(results[7:])  # user-added return values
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
        res = (anchors_list, labels_list, label_weights_list, bbox_targets_list,
               bbox_weights_list, num_total_pos, num_total_neg)
        if return_sampling_results:
            res = res + (sampling_results_list, )
        # for i, r in enumerate(rest_results):  # user-added return values
        #     rest_results[i] = images_to_levels(r, num_level_anchors)

        return res #+ tuple(rest_results)

    @force_fp32(apply_to=('cls_scores', 'bbox_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             gt_bboxes,
             gt_labels,
             img_metas,
             gt_bboxes_ignore=None):
        """Compute losses of the head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Box energies / deltas for each scale
                level with shape (N, num_anchors * 5, H, W)
            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 5) in [cx, cy, w, h, a] format.
            gt_labels (list[Tensor]): class indices corresponding to each box
            img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss. Default: None

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        assert len(featmap_sizes) == self.anchor_generator.num_levels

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
        (anchors_list, labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        num_total_samples = (
            num_total_pos + num_total_neg if self.sampling else num_total_pos)

        # anchor number of multi levels
        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        # concat all level anchors and flags to a single tensor
        concat_anchor_list = []
        for i, _ in enumerate(anchor_list):
            concat_anchor_list.append(torch.cat(anchor_list[i]))
        all_anchor_list = images_to_levels(concat_anchor_list,
                                           num_level_anchors)

        losses_cls, losses_bbox = multi_apply(
            self.loss_single,
            cls_scores,
            bbox_preds,
            all_anchor_list,
            labels_list,
            label_weights_list,
            bbox_targets_list,
            bbox_weights_list,
            num_total_samples=num_total_samples)
        return dict(loss_cls=losses_cls, loss_bbox=losses_bbox)

# by zy
def levels_to_images(targets, channel, num_images):
    """Convert targets by image to targets by feature level.

    [target_level0, target_level1, ...] -> [target_img0, target_img1]
    """
    num_levels = len(targets)
    target_list = []

    if targets[0].dim() == 4:
        mlvl_target_list = [
                t.permute(0, 2, 3, 1).reshape(
                    num_images, -1, channel)
                for t in targets
            ]
    else:
        mlvl_target_list = targets

    for i in range(num_images):
        mlvl_target_tensor_list = [
            mlvl_target_list[j][i] for j in range(num_levels)]
        cat_mlvl_target = torch.cat(mlvl_target_tensor_list, dim=0)
        target_list.append(cat_mlvl_target)
    return target_list

def sample_selection(scores, mode='topk'):
    if mode == 'topk':
        if scores.size(0) >= 1:
            mask = torch.topk(scores, 1).indices
        else:
            mask = scores.new_ones((scores.size(0),))
    return mask

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmdet.core import multi_apply
from ..builder import HEADS, build_loss
from .anchor_head import AnchorHead

@HEADS.register_module()
class QueryHead(AnchorHead):
    """QueryDet: Cascaded Sparse Query for Accelerating High-Resolution Small
    Object Detection.
    """

    def __init__(self,
                 in_channels,
                 feat_channels=256,
                 stacked_convs=4,
                 pred_channels=1,
                 pred_kernel_size=3,
                 pred_prior=None,
                 small_center_dis_coeff=[1.,1.],
                 small_obj_scale=[[0,8],[0,16]],
                 anchor_generator=dict(
                     type='QueryAnchorGenerator',
                     scales=[128],
                     ratios=[1.0],
                     strides=[8, 16],
                     center_offset=0.5),
                 loss_query=dict(
                     type='FocalLoss',
                     use_sigmoid=True,
                     gamma=1.2,
                     loss_weight=10.0),
                 conv_cfg=None,
                 norm_cfg=None,
                 init_cfg=dict(
                     type='Normal',
                     layer='Conv2d',
                     std=0.01),
                 ):
        self.in_channels = in_channels
        self.stacked_convs = stacked_convs
        self.pred_channels = pred_channels
        self.pred_kernel_size = pred_kernel_size
        self.small_center_dis_coeff = small_center_dis_coeff
        self.small_obj_scale = small_obj_scale
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        super(QueryHead, self).__init__(1, in_channels, anchor_generator=anchor_generator, init_cfg=init_cfg)
        self.loss_query = build_loss(loss_query)

    def _init_layers(self):
        """Initialize layers of the head."""
        self.relu = nn.ReLU()
        self.convs = nn.ModuleList()
        for i in range(self.stacked_convs):
            chn = self.in_channels if i == 0 else self.feat_channels
            self.convs.append(
                ConvModule(
                    chn,
                    self.feat_channels,
                    3,
                    stride=1,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg))
        pred_pad_size = self.pred_kernel_size // 2
        self.pred_net = nn.Conv2d(
            self.feat_channels,
            self.num_anchors * self.pred_channels,
            self.pred_kernel_size,
            padding=pred_pad_size)

    def forward(self, feats):
        preds = []
        for feat in feats:
            for conv in self.convs:
                feat = conv(feat)
            feat = self.relu(feat)
            pred = self.pred_net(feat)
            preds.append(pred)
        return (preds,)

    def get_anchors(self, featmap_sizes, img_metas, device='cuda'):
        """Get anchors according to feature map sizes.

        Args:
            featmap_sizes (list[tuple]): Multi-level feature map sizes.
            img_metas (list[dict]): Image meta info.
            device (torch.device | str): Device for returned tensors

        Returns:
            tuple:
                anchor_list (list[Tensor]): Anchors of each image.
                valid_flag_list (list[Tensor]): Valid flags of each image.
        """
        num_imgs = len(img_metas)

        # since feature map sizes of all images are the same, we only compute
        # anchors for one time
        multi_level_anchors, multi_level_centers = self.prior_generator.grid_priors(
            featmap_sizes, device=device)
        return multi_level_centers
    
    def get_targets(self, anchor_centers, gt_bboxes):
        small_gt_cls = []
        for lind, anchor_center in enumerate(anchor_centers):
            per_layer_small_gt = []
            for gt_bboxes_per_image in gt_bboxes:
                gt_bboxes_scales = get_box_scales(gt_bboxes_per_image)

                # small_inds = (gt_bboxes_scales < self.small_obj_scale[lind][1]) & (gt_bboxes_scales >= self.small_obj_scale[lind][0])    
                small_gt_bboxes = gt_bboxes_per_image#[small_inds]
                gt_cx = (small_gt_bboxes[:, 0] + small_gt_bboxes[:, 2]) / 2.0
                gt_cy = (small_gt_bboxes[:, 1] + small_gt_bboxes[:, 3]) / 2.0
                small_gt_center = torch.stack((gt_cx, gt_cy), dim=1)

                center_dis, minarg = get_anchor_center_min_dis(small_gt_center, anchor_center)
                small_obj_target = torch.zeros_like(center_dis)
                
                if len(gt_bboxes_per_image) > 0:
                    # min_small_target_scale = (gt_bboxes_scales[small_inds])[minarg]
                    min_small_target_scale = gt_bboxes_scales[minarg]
                    # import pdb; pdb.set_trace()
                    small_obj_target[center_dis < min_small_target_scale * self.small_center_dis_coeff[lind]] = 1

                per_layer_small_gt.append(small_obj_target.long())
            small_gt_cls.append(torch.stack(per_layer_small_gt))

        return small_gt_cls
    
    def loss(self,
             query_preds,
             gt_bboxes,
             gt_labels,
             img_metas,
             gt_bboxes_ignore=None):
        featmap_sizes = [featmap.size()[-2:] for featmap in query_preds]
        anchor_centers_list = self.get_anchors(featmap_sizes, img_metas)
        query_targets = self.get_targets(anchor_centers_list, gt_bboxes)
        if query_targets is None:
            return None
        loss_query = []
        for query_pred, query_target in zip(query_preds, query_targets):
            query_pred = query_pred.permute(0, 2, 3, 1).reshape(-1, 1)
            query_target = query_target.reshape(-1)
            
            loss_query.append(self.loss_query(query_pred, query_target))
        return dict(loss_query=loss_query)
        
    def get_params(self):
        weights = [x.conv.weight.data for x in self.convs] + [self.pred_net.weight.data]
        biases  = [x.conv.bias.data for x in self.convs] + [self.pred_net.bias.data]
        
        return weights, biases
    
    def _bn_convert(self):
        assert not self.training
        if self._bn_converted:
            return
        for i in range(self.stacked_convs):
            running_mean = self.convs[i].bn.running_mean.data
            running_var = self.convs[i].bn.running_mean.data
            gamma = self.convs[i].bn.weight.data
            beta  = self.convs[i].bn.bias.data 
            bn_scale = gamma * torch.rsqrt(running_var + 1e-10)
            bn_bias  = beta - bn_scale * running_mean


def get_box_scales(boxes):
    return torch.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    
def get_anchor_center_min_dis(box_centers: torch.Tensor, anchor_centers: torch.Tensor):
    """
    Args:
        box_centers: [N, 2]
        anchor_centers: [M, 2]
    Returns:
        
    """
    N, _ = box_centers.size()
    M, _ = anchor_centers.size()
    if N == 0:
        return torch.ones_like(anchor_centers)[:, 0] * 99999, (torch.zeros_like(anchor_centers)[:, 0]).long()
    acenters = anchor_centers.view(-1, 1, 2)
    acenters = acenters.repeat(1, N, 1)
    bcenters = box_centers.view(1, -1, 2)
    bcenters = bcenters.repeat(M, 1, 1)
    
    dis = torch.sqrt(torch.sum((acenters - bcenters)**2, dim=2))

    mindis, minind = torch.min(input=dis, dim=1)

    return mindis, minind
           
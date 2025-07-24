# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.ops import box_iou_rotated

from .builder import ROTATED_IOU_CALCULATORS

import torch

@ROTATED_IOU_CALCULATORS.register_module()
class RBboxOverlaps2D(object):
    """2D Overlaps (e.g. IoUs, GIoUs) Calculator."""
    def __init__(self, mode='iou'):
        self.mode = mode

    def __call__(self,
                 bboxes1,
                 bboxes2,
                 mode='iou',
                 is_aligned=False,
                 version='oc'):
        """Calculate IoU between 2D bboxes.

        Args:
            bboxes1 (torch.Tensor): bboxes have shape (m, 5) in
                <cx, cy, w, h, a> format, or shape (m, 6) in
                 <cx, cy, w, h, a2, score> format.
            bboxes2 (torch.Tensor): bboxes have shape (m, 5) in
                <cx, cy, w, h, a> format, shape (m, 6) in
                 <cx, cy, w, h, a, score> format, or be empty.
                 If ``is_aligned `` is ``True``, then m and n must be equal.
            mode (str): "iou" (intersection over union), "iof" (intersection
                over foreground), or "giou" (generalized intersection over
                union).
            is_aligned (bool, optional): If True, then m and n must be equal.
                Default False.
            version (str, optional): Angle representations. Defaults to 'oc'.

        Returns:
            Tensor: shape (m, n) if ``is_aligned `` is False else shape (m,)
        """
        assert bboxes1.size(-1) in [0, 5, 6]
        assert bboxes2.size(-1) in [0, 5, 6]

        if bboxes2.size(-1) == 6:
            bboxes2 = bboxes2[..., :5]
        if bboxes1.size(-1) == 6:
            bboxes1 = bboxes1[..., :5]
        return rbbox_overlaps(bboxes1.contiguous(), bboxes2.contiguous(), self.mode,
                              is_aligned)

    def __repr__(self):
        """str: a string describing the module"""
        repr_str = self.__class__.__name__ + '()'
        return repr_str


def rbbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False):
    """Calculate overlap between two set of bboxes.

    Args:
        bboxes1 (torch.Tensor): shape (B, m, 5) in <cx, cy, w, h, a> format
            or empty.
        bboxes2 (torch.Tensor): shape (B, n, 5) in <cx, cy, w, h, a> format
            or empty.
        mode (str): "iou" (intersection over union), "iof" (intersection over
            foreground) or "giou" (generalized intersection over union).
            Default "iou".
        is_aligned (bool, optional): If True, then m and n must be equal.
            Default False.

    Returns:
        Tensor: shape (m, n) if ``is_aligned`` is False else shape (m,)
    """
    assert mode in ['iou', 'iof', 'siwd']
    # Either the boxes are empty or the length of boxes's last dimension is 5
    assert (bboxes1.size(-1) == 5 or bboxes1.size(0) == 0)
    assert (bboxes2.size(-1) == 5 or bboxes2.size(0) == 0)

    rows = bboxes1.size(0)
    cols = bboxes2.size(0)
    if is_aligned:
        assert rows == cols

    if rows * cols == 0:
        return bboxes1.new(rows, 1) if is_aligned else bboxes1.new(rows, cols)

    # resolve `rbbox_overlaps` abnormal when input rbbox is too small.
    clamped_bboxes1 = bboxes1.detach().clone()
    clamped_bboxes2 = bboxes2.detach().clone()
    clamped_bboxes1[:, 2:4].clamp_(min=1e-3)
    clamped_bboxes2[:, 2:4].clamp_(min=1e-3)
    if mode in ['iou', 'iof']:
        return box_iou_rotated(clamped_bboxes1, clamped_bboxes2, mode, is_aligned)
    elif mode in ['siwd']:
        w1 = clamped_bboxes1[..., :, None, 2]
        h1 = clamped_bboxes1[..., :, None, 3]
        w2 = clamped_bboxes2[..., None, :, 2]
        h2 = clamped_bboxes2[..., None, :, 3]
        # import pdb; pdb.set_trace()
        # S = clamped_bboxes1.new_tensor([[(w1+w2)/2, 0],
        #                                 [0,(h1+h2)/2]])
        # S_inv = torch.inverse(S)
        aw = (w1+w2)/2
        ah = (h1+h2)/2
        xy1, Sigma1 = xy_wh_r_2_xy_sigma(clamped_bboxes1)
        xy2, Sigma2 = xy_wh_r_2_xy_sigma(clamped_bboxes2)
        
        xy1 = xy1.unsqueeze(1)
        xy2 = xy2.unsqueeze(0)
        Sigma1 = Sigma1.unsqueeze(1)
        Sigma2 = Sigma2.unsqueeze(0)

        xy_distance = (xy1 - xy2).square().sum(dim=-1)

        # xy_distance = xy1 - xy2
        # xy_distance = 4*xy_distance[..., 0]**2 / (w1+w2)**2 + 4*xy_distance[..., 1]**2 / (h1+h2)**2

        whr_distance = Sigma1.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        whr_distance = whr_distance + Sigma2.diagonal(
            dim1=-2, dim2=-1).sum(dim=-1)
        _t_tr = (Sigma1*Sigma2).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        # _t_tr = (Sigma1.bmm(Sigma2)).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        # import pdb; pdb.set_trace()
        _t_det_sqrt = (Sigma1.det() * Sigma2.det()).clamp(1e-7).sqrt()
        whr_distance = whr_distance + (-2) * (
            (_t_tr + 2 * _t_det_sqrt).clamp(1e-7).sqrt())

        distance = (xy_distance + whr_distance).clamp(1e-7).sqrt()
        # return distance
        normalized = torch.exp(-distance*2)
        return normalized


def xy_wh_r_2_xy_sigma(xywhr):
    """Convert oriented bounding box to 2-D Gaussian distribution.

    Args:
        xywhr (torch.Tensor): rbboxes with shape (N, 5).

    Returns:
        xy (torch.Tensor): center point of 2-D Gaussian distribution
            with shape (N, 2).
        sigma (torch.Tensor): covariance matrix of 2-D Gaussian distribution
            with shape (N, 2, 2).
    """
    _shape = xywhr.shape
    assert _shape[-1] == 5
    xy = xywhr[..., :2]
    wh = xywhr[..., 2:4].clamp(min=1e-7, max=1e7).reshape(-1, 2)
    r = xywhr[..., 4]
    cos_r = torch.cos(r)
    sin_r = torch.sin(r)
    R = torch.stack((cos_r, -sin_r, sin_r, cos_r), dim=-1).reshape(-1, 2, 2)
    S = 0.5 * torch.diag_embed(wh)

    sigma = R.bmm(S.square()).bmm(R.permute(0, 2,
                                            1)).reshape(_shape[:-1] + (2, 2))

    return xy, sigma
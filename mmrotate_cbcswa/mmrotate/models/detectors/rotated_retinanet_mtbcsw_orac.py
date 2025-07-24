# Copyright (c) OpenMMLab. All rights reserved.
from ..builder import ROTATED_DETECTORS
from .single_stage_mtbcsw import RotatedSingleStageDetectorMTBCSW


@ROTATED_DETECTORS.register_module()
class RotatedRetinaNetMTBCSWOrac(RotatedSingleStageDetectorMTBCSW):
    """Implementation of Rotated `RetinaNet.`__

    __ https://arxiv.org/abs/1708.02002
    """

    def __init__(self,
                 backbone,
                 neck,
                 bbox_head,
                 bc_head=None,
                 sw_align=False,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(RotatedRetinaNetMTBCSWOrac,
              self).__init__(backbone, neck, bbox_head, bc_head, sw_align, train_cfg, test_cfg,
                             pretrained, init_cfg)

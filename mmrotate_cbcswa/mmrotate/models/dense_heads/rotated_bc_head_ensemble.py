import torch
import torch.nn as nn
from ..builder import ROTATED_HEADS, build_head

@ROTATED_HEADS.register_module()
class RotatedBCHeadEnsemble(nn.Module):
    def __init__(self, 
                 head
                 ):
        super().__init__()
        self.bc_head = build_head(head)
        self.bc_head_tc = build_head(head)
        self.bc_cfg = head['bc_cfg']

    def forward_train(self, x, img_metas, gt_bboxes, gt_labels, gt_bboxes_ss=None, gt_labels_ss=None):
        x_ss, x_rf = x
        bc_losses = dict()
        # supervised 
        bc_sup_loss_dict = self.bc_head.forward_train(x_rf,
                                               img_metas,
                                               gt_bboxes,
                                               gt_labels=gt_labels)

        for key, value in bc_sup_loss_dict.copy().items():
            bc_sup_loss_dict['sup_'+key] = bc_sup_loss_dict.pop(key)
        bc_losses.update(bc_sup_loss_dict)
        
        if self.bc_cfg is not None:
            # gt correction
            with torch.no_grad():
                gt_bboxes_ss, gt_labels_ss = self.bc_head_tc.get_corrected_gts(x_ss, 
                                                            img_metas, 
                                                            gt_bboxes_ss,
                                                            gt_labels=gt_labels_ss)
                
                # test no mt
                # gt_bboxes_ss, gt_labels_ss = self.bc_head.get_corrected_gts(x_ss, 
                #                             img_metas, 
                #                             gt_bboxes_ss,
                #                             gt_labels=gt_labels_ss)

                self.corrected_gts = gt_bboxes_ss
                self.corrected_labels = gt_labels_ss
        else:
            if gt_bboxes_ss is None and gt_labels_ss is None:
                gt_bboxes_ss = gt_bboxes
                gt_labels_ss = gt_labels
        # unsupervised
        bc_unsup_loss_dict  = self.bc_head.forward_train(x_ss,
                                                    img_metas,
                                                    gt_bboxes_ss,
                                                    gt_labels=gt_labels_ss)
        for key, value in bc_unsup_loss_dict.copy().items():
            bc_unsup_loss_dict['unsup_'+key] = bc_unsup_loss_dict.pop(key)
        bc_losses.update(bc_unsup_loss_dict)
        # import pdb; pdb.set_trace()
        return bc_losses
    


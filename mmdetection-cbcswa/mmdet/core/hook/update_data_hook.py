# Copyright (c) OpenMMLab. All rights reserved.
import pickle as pkl
import numpy as np
import os
from mmcv.runner.hooks import HOOKS, Hook
from mmcv.parallel import DataContainer as DC


@HOOKS.register_module()
class UpdateDataHook(Hook):
    """Update Data hook.

    This hook will update data per batch. Currently
    only gt bbox update is implemented.

    """
    def __init__(self, save_path, load_from=None, interval=1):
        self.interval = interval
        self.save_path = save_path
        self.load_from = load_from
    
    def before_run(self, runner):
        runner.new_gt_bboxes = dict()
        runner.new_gt_labels = dict()
        runner.img_metas = dict()
        runner.model.module.set_max_epochs(runner.max_epochs)
        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)
        if self.load_from is not None:
            with open(self.load_from, 'rb') as f:
                new_data = pkl.load(f)
                runner.model.module.set_new_data(new_data)
                runner.new_gt_bboxes = new_data['gt_bboxes']
                runner.new_gt_labels = new_data['gt_labels']
                runner.img_metas = new_data['img_metas']


    # only for debugging
    # def before_train_iter(self, runner):
    #     runner.data_batch['new_gt_bboxes'] = DC(torch.LongTensor([1]))
    # def before_train_epoch(self, runner):
    #     runner.img_metas = []

    def after_train_iter(self, runner):
        new_gt_bboxes = runner.model.module.get_new_gt_bboxes()
        new_gt_labels = runner.model.module.get_new_gt_labels()
        img_metas = runner.model.module.get_img_metas()
        
        for i, img_meta in enumerate(img_metas):
            runner.new_gt_bboxes[img_meta['ori_filename']] = new_gt_bboxes[i]
            runner.new_gt_labels[img_meta['ori_filename']] = new_gt_labels[i]
            runner.img_metas[img_meta['ori_filename']] = img_meta

    
    def after_train_epoch(self, runner):
        new_data = dict(gt_bboxes=runner.new_gt_bboxes,
                        gt_labels=runner.new_gt_labels,
                        img_metas=runner.img_metas)
        runner.model.module.set_new_data(new_data)
        
        save_file = os.path.join(self.save_path, 'new_data_' + str(runner.epoch) + '.pkl')
        with open(save_file, 'wb') as f:
            pkl.dump(new_data, f)


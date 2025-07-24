# Copyright (c) OpenMMLab. All rights reserved.
import math
import torch
from collections import OrderedDict

from mmcv.parallel import is_module_wrapper
from mmcv.runner.hooks import HOOKS, Hook

@HOOKS.register_module()
class MTBCUpdateHook(Hook):
    """Exponential Moving Average Hook.

    Use Exponential Moving Average on all parameters of model in training
    process. All parameters have a ema backup, which update by the formula
    as below. EMAHook takes priority over EvalHook and CheckpointHook. Note,
    the original model parameters are actually saved in ema field after train.

    Args:
        momentum (float): The momentum used for updating ema parameter.
            Ema's parameter are updated with the formula:
           `ema_param = (1-momentum) * ema_param + momentum * cur_param`.
            Defaults to 0.0002.
        skip_buffers (bool): Whether to skip the model buffers, such as
            batchnorm running stats (running_mean, running_var), it does not
            perform the ema operation. Default to False.
        interval (int): Update ema parameter every interval iteration.
            Defaults to 1.
        resume_from (str, optional): The checkpoint path. Defaults to None.
        momentum_fun (func, optional): The function to change momentum
            during early iteration (also warmup) to help early training.
            It uses `momentum` as a constant. Defaults to None.
    """

    def __init__(self,
                 momentum=0.0002,
                 interval=1,
                 skip_buffers=False,
                 resume_from=None,
                #  momentum_fun=None,
                 total_iter=2000):
        assert 0 < momentum < 1
        self.momentum = momentum
        self.skip_buffers = skip_buffers
        self.interval = interval
        self.checkpoint = resume_from
        self.momentum_fun = lambda x: (1 - self.momentum) * math.exp(-(
            1 + x) / total_iter) + self.momentum

    def get_momentum(self, runner):
        return self.momentum_fun(runner.iter) if self.momentum_fun else \
                        self.momentum
    @torch.no_grad()
    def after_train_iter(self, runner):
        """Update ema parameter every self.interval iterations."""
        if (runner.iter + 1) % self.interval != 0:
            return
        model = runner.model
        if is_module_wrapper(model):
            st_model = model.module.bc_head_ensemble.bc_head
            tc_model = model.module.bc_head_ensemble.bc_head_tc
        st_model_parameters = st_model.state_dict()

        new_teacher_parameter = OrderedDict()
        momentum = self.get_momentum(runner)
        for name, parameter in tc_model.state_dict().items():
            # exclude num_tracking
            if name in st_model_parameters.keys():
                new_teacher_parameter[name] = st_model_parameters[name] * (1 - momentum) +\
                 parameter.data * momentum

        runner.model.module.bc_head_ensemble.bc_head_tc.load_state_dict(new_teacher_parameter)
        
    # def after_train_epoch(self, runner):
    #     """We load parameter values from ema backup to model before the
    #     EvalHook."""
    #     self._swap_ema_parameters()

    # def before_train_epoch(self, runner):
    #     """We recover model's parameter from ema backup after last epoch's
    #     EvalHook."""
    #     self._swap_ema_parameters()

    # def _swap_ema_parameters(self):
    #     """Swap the parameter of model with parameter in ema_buffer."""
    #     for name, value in self.st_model_parameters.items():
    #         temp = value.data.clone()
    #         ema_buffer = self.model_buffers[self.param_ema_buffer[name]]
    #         value.data.copy_(ema_buffer.data)
    #         ema_buffer.data.copy_(temp)

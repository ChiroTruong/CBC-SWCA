# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer, constant_init, trunc_normal_init
from mmcv.cnn.bricks.transformer import FFN, build_dropout
from mmcv.cnn.utils.weight_init import trunc_normal_
from mmcv.runner import BaseModule, ModuleList
from mmcv.utils import to_2tuple

from ..builder import BACKBONES, build_backbone
from ...utils import get_root_logger

from .swin import WindowMSA, SwinTransformer

class WMCrossA(WindowMSA):
    """Window based multi-head cross-attention (W-MSA) module with relative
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
                 num_heads,
                 window_size,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0.,
                 proj_drop_rate=0.,
                 init_cfg=None):

        super(WMCrossA, self).__init__(embed_dims,
                                  num_heads,
                                  window_size,
                                  qkv_bias=qkv_bias,
                                  qk_scale=qk_scale,
                                  attn_drop_rate=attn_drop_rate,
                                  proj_drop_rate=proj_drop_rate,
                                  init_cfg=init_cfg)
        self.qkv2 = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.proj2 = nn.Linear(embed_dims, embed_dims)

    def forward(self, x1, x2, mask=None):
        assert x1.shape == x2.shape
        B, N, C = x1.shape
        qkv1 = self.qkv(x1).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv2 = self.qkv2(x2).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)

        # make torchscript happy (cannot use tensor as tuple)
        q1, k1, v1 = qkv1[0], qkv1[1], qkv1[2]
        q2, k2, v2 = qkv2[0], qkv2[1], qkv2[2]

        attn1 = self._get_attn(q2, k1, x1.shape, mask)
        attn2 = self._get_attn(q1, k2, x1.shape, mask)

        x1to2 = (attn1 @ v1).transpose(1, 2).reshape(B, N, C)
        x1to2 = self.proj(x1to2)
        x1to2 = self.proj_drop(x1to2)

        x2to1 = (attn2 @ v2).transpose(1, 2).reshape(B, N, C)
        x2to1 = self.proj2(x2to1)
        x2to1 = self.proj_drop(x2to1)
        return x1to2, x2to1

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


class ShiftWMCA(BaseModule):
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

        self.w_mca = WMCrossA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=to_2tuple(window_size),
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
            init_cfg=None)

        self.drop = build_dropout(dropout_layer)
    
    def forward(self, query1, query2, hw_shape):
        B, L, C = query1.shape
        H, W = hw_shape
        assert L == H * W, 'input feature has wrong size'
        query1 = query1.view(B, H, W, C)
        query2 = query2.view(B, H, W, C)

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
        attn_windows1, attn_windows2 = self.w_mca(query_windows1, query_windows2, mask=attn_mask)

        # merge windows
        attn_windows1 = attn_windows1.view(-1, self.window_size,
                                         self.window_size, C)
        attn_windows2 = attn_windows2.view(-1, self.window_size,
                                         self.window_size, C)
        # B H' W' C
        shifted_x1 = self.window_reverse(attn_windows1, H_pad, W_pad)
        shifted_x2 = self.window_reverse(attn_windows2, H_pad, W_pad)
        # reverse cyclic shift
        if self.shift_size > 0:
            x1 = torch.roll(
                shifted_x1,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2))
            x2 = torch.roll(
                shifted_x2,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2))
        else:
            x1 = shifted_x1
            x2 = shifted_x2

        if pad_r > 0 or pad_b:
            x1 = x1[:, :H, :W, :].contiguous()
            x2 = x2[:, :H, :W, :].contiguous()

        x1 = x1.view(B, H * W, C)
        x2 = x2.view(B, H * W, C)

        x1 = self.drop(x1)
        x2 = self.drop(x2)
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


class SwinBlockMM(BaseModule):
    """"
    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        window_size (int, optional): The local window scale. Default: 7.
        shift (bool, optional): whether to shift window or not. Default False.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float, optional): Stochastic depth rate. Default: 0.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 window_size=7,
                 shift=False,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):

        super(SwinBlockMM, self).__init__()

        self.init_cfg = init_cfg
        self.with_cp = with_cp

        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = ShiftWMCA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            init_cfg=None)

        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None)
        
    def forward(self, x1, x2, hw_shape):
        
        def _inner_forward(x1, x2):
            x1_norm = self.norm1(x1)
            x2_norm = self.norm1(x2)
            x1to2, x2to1 = self.attn(x1_norm, x2_norm, hw_shape)

            x1 = x1 + x2to1
            x2 = x2 + x1to2

            identity1 = x1
            identity2 = x2
            x1 = self.norm2(x1)
            x1 = self.ffn(x1, identity=identity1)
            x2 = self.norm2(x2)
            x2 = self.ffn(x2, identity=identity2)

            return x1, x2

        if self.with_cp and x1.requires_grad:
            x1, x2 = cp.checkpoint(_inner_forward, x1, x2)
        else:
            x1, x2 = _inner_forward(x1, x2)

        return x1, x2
    

class SwinBlockMMSequence(BaseModule):
    """Implements one stage in Swin Transformer.

    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        depth (int): The number of blocks in this stage.
        window_size (int, optional): The local window scale. Default: 7.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float | list[float], optional): Stochastic depth
            rate. Default: 0.
        downsample (BaseModule | None, optional): The downsample operation
            module. Default: None.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 depth,
                 window_size=7,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.blocks = ModuleList()
        for i in range(depth):
            block = SwinBlockMM(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                window_size=window_size,
                shift=False if i % 2 == 0 else True,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.blocks.append(block)

    def forward(self, x1, x2, hw_shape):
        for block in self.blocks:
            x1, x2 = block(x1, x2, hw_shape)

        return x1, x2, hw_shape, x1, x2, hw_shape


@BACKBONES.register_module()
class SwinTransformerMM(BaseModule):
    """ Swin Transformer Two Stream
    """

    def __init__(self,
                 subbackbone,
                 in_channels=(192, 384, 768, 768),
                 window_size=7,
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
        super(SwinTransformerMM, self).__init__()
        self.stream1 = build_backbone(subbackbone)
        self.stream2 = build_backbone(subbackbone)
        self.num_features = self.stream1.num_features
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
        
        # Add a norm layer for each output
        for i in self.stream1.out_indices:
            layer = build_norm_layer(norm_cfg, self.stream1.num_features[i])[1]
            layer_name = f'norm{i}'
            self.add_module(layer_name, layer)

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(SwinTransformerMM, self).train(mode)
        self.stream1._freeze_stages()
        self.stream2._freeze_stages()

    # def init_weights(self):
    #     self.stream1.init_weights()
    #     self.stream2.init_weights()

    #     logger = get_root_logger()
    #     if self.init_cfg is None:
    #         logger.warn(f'No pre-trained weights for '
    #                     f'{self.__class__.__name__}, '
    #                     f'training start from scratch')
    #         if self.use_abs_pos_embed:
    #             trunc_normal_(self.absolute_pos_embed, std=0.02)
    #         for m in self.f_stages.modules():
    #             if isinstance(m, nn.Linear):
    #                 trunc_normal_init(m, std=.02, bias=0.)
    #             elif isinstance(m, nn.LayerNorm):
    #                 constant_init(m, 1.0)

    #         for i in self.stream1.out_indices:
    #             norm_layer = getattr(self, f'norm{i}')
    #             constant_init(norm_layer, 1.0)

    def forward(self, x1, x2):
        x1, hw_shape = self.stream1._position_embed(x1)
        x2, hw_shape2 = self.stream2._position_embed(x2)

        x1, x2, hw_shape, _, _, _ = self.f_stages[0](x1, x2, hw_shape)

        outs1, outs2 = [], []
        for i in range(len(self.stream1.stages)):
        # for i, f_stage in enumerate(self.f_stages):
            x1, hw_shape, out1, out_hw_shape = self.stream1.stages[i](x1, hw_shape)
            x2, hw_shape2, out2, _ = self.stream2.stages[i](x2, hw_shape2)
            # out1, out2, out_hw_shape, _, _, _ = self.f_stages[i](out1, out2, out_hw_shape)
            if i+1 < len(self.stream1.stages):
                x1, x2, hw_shape, _, _, _, = self.f_stages[i+1](x1, x2, hw_shape)
            hw_shape2 = hw_shape
            
            if i in self.stream1.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out1 = norm_layer(out1)
                out1 = out1.view(-1, *out_hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs1.append(out1)
                out2 = norm_layer(out2)
                out2 = out2.view(-1, *out_hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs2.append(out2)
        return outs1, outs2
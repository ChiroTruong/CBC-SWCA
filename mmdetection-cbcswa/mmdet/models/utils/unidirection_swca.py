import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import ModuleList, BaseModule
from mmcv.utils import to_2tuple

from ..backbones import WindowMSA


class UniWMCA(WindowMSA):
    """UniDirection Window based multi-head cross-attention (W-MCA) module with relative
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

        super(UniWMCA, self).__init__(embed_dims,
                                  num_heads,
                                  window_size,
                                  qkv_bias=qkv_bias,
                                  qk_scale=qk_scale,
                                  attn_drop_rate=attn_drop_rate,
                                  proj_drop_rate=proj_drop_rate,
                                  init_cfg=init_cfg)
        # self.qkv2 = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        # self.proj = nn.Linear(embed_dims, embed_dims)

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
        x1offset = self.proj(x1to2)
        # x1to2 = self.proj_drop(x1to2)

        x2to1 = (attn2 @ v2).transpose(1, 2).reshape(B, N, C)
        x2to1 = self.proj2(x2to1)
        # x2to1 = self.proj_drop(x2to1)
        ## using only x1to2
        return x1offset, x2to1

        ## using x1to2 and x2to1
        # x1offset = self.proj(torch.cat([x1to2, x2to1], dim=-1))
        # return x1offset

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

        self.w_mca = OffsetWMCA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=to_2tuple(window_size),
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
            init_cfg=None)

        # self.drop = build_dropout(dropout_layer)
    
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
                                         self.window_size, 2) # offset prediction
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

        x1 = x1.view(B, H * W, 2) # offset prediction
        x2 = x2.view(B, H * W, C)

        # x1 = self.drop(x1)
        # x2 = self.drop(x2)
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

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from torch.nn.functional import scaled_dot_product_attention as sdpa

__all__ = ['MHCol_attn']

import logging
logger = logging.getLogger(__name__)

USE_FLASH_ATTN = False
try:
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:  # Ampere or newer
        from flash_attn.flash_attn_interface import flash_attn_func  # 需要安装 flash_attn 库 -> https://github.com/Dao-AILab/flash-attention/releases/
        USE_FLASH_ATTN = True
    else:
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        logger.warning("FlashAttention is not available on this device. Using scaled_dot_product_attention instead.")
except Exception:
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    logger.warning("FlashAttention is not available on this device. Using scaled_dot_product_attention instead.")
    
class MHCol_attn(nn.Module):  # c_=256, num_heads=8, mlp_ratio=2.0, area=4
    def __init__(self, c_in, mlp_ratio=2, area=4):
        super().__init__()
        self.attn = AAttn(c_in, num_heads=8, area=area)
        mlp_hidden_dim = int(c_in * mlp_ratio)
        self.mlp = nn.Sequential(Conv(c_in, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, c_in, 1, act=False))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x

class AAttn(nn.Module):  # dim=256, num_heads=8, area=4
    def __init__(self, dim, num_heads, area=4):
        super().__init__()
        self.area = area  # 用于控制输入特征图的空间分割方式
        self.num_heads = num_heads  # 将输入特征分成多个头进行并行计算
        self.head_dim = dim // num_heads  # 每个头负责处理的特征维度
        # all_head_dim = head_dim * self.num_heads = dim // num_heads * num_head = dim

        self.query_conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1)
        self.out_proj = nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=1)

        self.pe = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)  # 定义一个7x7卷积层pe，用于引入位置编码(Positional Encoding)
        # g=dim 表示分组卷积(Grouped Convolution)，每组单独处理, 增强模型对空间信息的捕捉能力

    def forward(self, x):
        B, _, H, W = x.shape
        Q = self.query_conv(x)  # (b, c, h, w)
        K = self.key_conv(x)
        V = self.value_conv(x)
        Q = Q.permute(0, 3, 2, 1).contiguous().view(B * 4, W * H // 4, self.num_heads,
                                                    self.head_dim)  # (b, w, head_dim, h) -> (b*w, head_dim, h)
        K = K.permute(0, 3, 2, 1).contiguous().view(B * 4, W * H // 4, self.num_heads,
                                                    self.head_dim)  # (b*w, h, head_num, head_dim)
        V = V.permute(0, 3, 2, 1).contiguous().view(B * 4, W * H // 4, self.num_heads,
                                                    self.head_dim)
        # num_heads = 8, head_dim = dim // num_heads = 256 // 8
        # 按照最后一个维度将 qkv 分成三部分，分别对应 Query、Key 和 Value
        # 每个部分的形状为 (B, N, num_heads, head_dim)
        if x.is_cuda and USE_FLASH_ATTN:
            out = flash_attn_func(
                Q.contiguous().half(),
                K.contiguous().half(),
                V.contiguous().half()
            ).to(Q.dtype)
        else:
            out = sdpa(Q.permute(0, 2, 1, 3), K.permute(0, 2, 1, 3), V.permute(0, 2, 1, 3), attn_mask=None, dropout_p=0.0,
                     is_causal=False)
            out = out.permute(0, 2, 1, 3)
        out = out.view(B, W, H, -1).permute(0, 3, 2, 1)
        x = x + self.out_proj(out)
        return x

if __name__ == '__main__':
    model = MHCol_attn(256, 1.2)
    model.to('cuda')
    x = torch.randn(2, 256, 40, 40).to('cuda')
    output = model(x)
    print(output.shape)

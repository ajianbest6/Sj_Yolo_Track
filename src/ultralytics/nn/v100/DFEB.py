import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from torch.profiler import profile, record_function, ProfilerActivity

__all__ = ['DFEB']

class DFEB(nn.Module):
    def __init__(self, c_in, c_out, num_blocks=1, alpha=0.2, beta=0.8, shortcut_mode=True, residual=False):
        super(DFEB, self).__init__()
        self.split_channels = int(c_out * alpha)  # split比例
        self.main_channels = c_out - self.split_channels  # 主通道比例
        self.bottleneck = nn.ModuleList(Bottleneck(self.main_channels, shortcut_mode) for _ in range(num_blocks))
        self.init_conv = Conv(c_in, c_out, 1, 1)
        self.split_conv_channels = int(self.split_channels * beta)  # split卷积比例
        if beta != 0:
            self.split_conv = Conv(self.split_channels, self.split_conv_channels, 3, 1)
        self.channel_conv = Conv((1 + num_blocks) * self.main_channels + self.split_channels + self.split_conv_channels,
                                 c_out, 1, 1)
        init_values = 0.01  # or smaller
        self.gamma = nn.Parameter(init_values * torch.ones((c_out)), requires_grad=True) if residual else None

    def forward(self, x):
        y = list(self.init_conv(x).split((self.split_channels, self.main_channels), 1))  # x=[split, main] tensor类型
        if self.split_conv_channels != 0:
            y.extend(conv(y[-1]) for conv in self.bottleneck)
            y.append(self.split_conv(y[0]))
        else:
            y.extend(conv(y[-1]) for conv in self.bottleneck)
        if self.gamma is not None:
            return x + self.gamma.view(1, -1, 1, 1) * self.channel_conv(torch.cat(y, 1))
        return self.channel_conv(torch.cat(y, 1))


class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True):
        super().__init__()
        c_ = int(c * 1)
        self.cv1 = Conv(c, c_, (3, 3), 1)
        self.cv2 = Conv(c_, c, (3, 3), 1, g=1)
        self.add = shortcut

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


if __name__ == '__main__':
    model = DFEB(64, 64, 1, 0.2, 0.2, True, True)
    x = torch.rand(2, 64, 128, 128)  # 假设输入尺寸为 [batch_size, channels, height, width]
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function("model_inference"):
            _ = model(x)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

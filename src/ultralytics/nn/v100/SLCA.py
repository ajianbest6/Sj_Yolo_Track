import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv

__all__ = ['SLCA']

class SLCA(nn.Module):
    def __init__(self, input_channel):
        super(SLCA, self).__init__()
        mip = max(8, input_channel // 32)

        self.x_avg = nn.AdaptiveAvgPool2d((None, 1))
        self.y_avg = nn.AdaptiveAvgPool2d((1, None))
        self.ch_avg = nn.AdaptiveAvgPool2d(1)

        self.act = nn.Sigmoid()

        self.conv_1 = Conv(input_channel, mip, 1, 1, 0)
        self.conv_2 = nn.Conv2d(mip, input_channel, kernel_size=1, stride=1, padding=0)
        self.conv_3 = nn.Conv2d(input_channel, input_channel, 1, 1, 0, bias=True)

    def forward(self, x):  # torch.Size([2, 32, 64, 64])
        x_pool = self.x_avg(x)  # torch.Size([2, 32, 64, 1])
        y_pool = self.y_avg(x)  # torch.Size([2, 32, 1, 64])
        ch_pool = self.ch_avg(x)

        x_weight = self.act(self.conv_2(self.conv_1(x_pool))) # torch.Size([2, 32, 64, 1])
        y_weight = self.act(self.conv_2(self.conv_1(y_pool)))  # torch.Size([2, 32, 1, 64])
        ch_weight = self.act(self.conv_3(ch_pool))

        out = x * x_weight * y_weight * ch_weight
        return out

if __name__ == '__main__':
    torch.manual_seed(0)
    input_tensor = torch.rand(2, 32, 64, 64)
    model = SLCA(input_channel=32)
    output = model(input_tensor)

    print(f'Input shape: {input_tensor.shape}')
    print(f'Output shape: {output.shape}')

    # summary(model, input_size=(32, 64, 64))



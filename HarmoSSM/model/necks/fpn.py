import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.ops import ModulatedDeformConv2dPack, modulated_deform_conv2d


class GenerateGamma(nn.Module):

    def __init__(self, channels=128, mode="SE"):
        super(GenerateGamma, self).__init__()
        self.mode = mode
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(channels // 4, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        if self.mode == "SE":
            return self.sigmoid(avg_out)
        elif self.mode == "CBAM":
            max_out = self.fc(self.max_pool(x))
            out = avg_out + max_out
            return self.sigmoid(out)
        else:
            raise NotImplementedError


class GenerateBeta(nn.Module):

    def __init__(self, channels=128, mode="conv"):
        super(GenerateBeta, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=True), nn.ReLU(True)
        )
        if mode == "conv":
            self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        elif mode == "gatedconv":
            self.conv = GatedConv2d(channels, channels, 3, padding=1, bias=True)
        elif mode == "contextgatedconv":
            self.conv = ContextGatedConv2d(channels, channels, 3, padding=1, bias=True)
        else:
            raise NotImplementedError

    def forward(self, x):
        x = self.stem(x)
        return self.conv(x)


class FPN(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels=128,
        deform_groups=4,
        gamma_mode="SE",
        beta_mode="contextgatedconv",
    ):
        super(FPN, self).__init__()
        if len(in_channels) != 5:
            raise ValueError(
                f"EfficientNet-B2 FPN expects 5 input stages, got {len(in_channels)}"
            )
        c1, c2, c3, c4, c5 = in_channels
        self.p1 = DCNv2(
            in_channels=c1,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            deform_groups=deform_groups,
        )
        self.p2 = DCNv2(
            in_channels=c2,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            deform_groups=deform_groups,
        )
        self.p3 = DCNv2(
            in_channels=c3,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            deform_groups=deform_groups,
        )
        self.p4 = DCNv2(
            in_channels=c4,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            deform_groups=deform_groups,
        )
        self.p5 = DCNv2(
            in_channels=c5,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            deform_groups=deform_groups,
        )
        self.p5_bn = nn.BatchNorm2d(out_channels, affine=True)
        self.p4_bn = nn.BatchNorm2d(out_channels, affine=False)
        self.p3_bn = nn.BatchNorm2d(out_channels, affine=False)
        self.p2_bn = nn.BatchNorm2d(out_channels, affine=False)
        self.p1_bn = nn.BatchNorm2d(out_channels, affine=False)
        self.activation = nn.ReLU(True)
        self.p4_Gamma = GenerateGamma(out_channels, mode=gamma_mode)
        self.p4_beta = GenerateBeta(out_channels, mode=beta_mode)
        self.p3_Gamma = GenerateGamma(out_channels, mode=gamma_mode)
        self.p3_beta = GenerateBeta(out_channels, mode=beta_mode)
        self.p2_Gamma = GenerateGamma(out_channels, mode=gamma_mode)
        self.p2_beta = GenerateBeta(out_channels, mode=beta_mode)
        self.p1_Gamma = GenerateGamma(out_channels, mode=gamma_mode)
        self.p1_beta = GenerateBeta(out_channels, mode=beta_mode)
        self.p5_smooth = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.p4_smooth = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.p3_smooth = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.p2_smooth = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.p1_smooth = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, input):
        if len(input) != 5:
            raise ValueError(f"EfficientNet-B2 FPN expects 5 tensors, got {len(input)}")
        c1, c2, c3, c4, c5 = input
        p5 = self.activation(self.p5_bn(self.p5(c5)))
        p5_up = F.interpolate(
            p5, size=c4.shape[-2:], mode="bilinear", align_corners=False
        )
        p4 = self.p4_bn(self.p4(c4))
        p4_gamma, p4_beta = (self.p4_Gamma(p5_up), self.p4_beta(p5_up))
        p4 = self.activation(p4 * (1 + p4_gamma) + p4_beta)
        p4_up = F.interpolate(
            p4, size=c3.shape[-2:], mode="bilinear", align_corners=False
        )
        p3 = self.p3_bn(self.p3(c3))
        p3_gamma, p3_beta = (self.p3_Gamma(p4_up), self.p3_beta(p4_up))
        p3 = self.activation(p3 * (1 + p3_gamma) + p3_beta)
        p3_up = F.interpolate(
            p3, size=c2.shape[-2:], mode="bilinear", align_corners=False
        )
        p2 = self.p2_bn(self.p2(c2))
        p2_gamma, p2_beta = (self.p2_Gamma(p3_up), self.p2_beta(p3_up))
        p2 = self.activation(p2 * (1 + p2_gamma) + p2_beta)
        p2_up = F.interpolate(
            p2, size=c1.shape[-2:], mode="bilinear", align_corners=False
        )
        p1 = self.p1_bn(self.p1(c1))
        p1_gamma, p1_beta = (self.p1_Gamma(p2_up), self.p1_beta(p2_up))
        p1 = self.activation(p1 * (1 + p1_gamma) + p1_beta)
        p5 = self.p5_smooth(p5)
        p4 = self.p4_smooth(p4)
        p3 = self.p3_smooth(p3)
        p2 = self.p2_smooth(p2)
        p1 = self.p1_smooth(p1)
        return (p1, p2, p3, p4, p5)


class DsBnRelu(nn.Module):

    def __init__(
        self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1
    ):
        super(DsBnRelu, self).__init__()
        self.kernel_size = kernel_size
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        if self.kernel_size != 1:
            x = x.contiguous()
            if x.is_cuda:
                with torch.backends.cudnn.flags(enabled=False):
                    x = self.depthwise(x)
            else:
                x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class GatedConv2d(torch.nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super(GatedConv2d, self).__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.mask_conv2d = torch.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.sigmoid = torch.nn.Sigmoid()

    def gated(self, mask):
        return self.sigmoid(mask)

    def forward(self, input):
        x = self.conv2d(input)
        mask = self.mask_conv2d(input)
        x = x * self.gated(mask)
        return x


class ContextGatedConv2d(nn.Conv2d):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super(ContextGatedConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        if kernel_size == 1:
            self.ind = True
        else:
            self.ind = False
            self.oc = out_channels
            self.ks = kernel_size
            ws = kernel_size
            self.avg_pool = nn.AdaptiveAvgPool2d((ws, ws))
            self.num_lat = int(kernel_size * kernel_size / 2 + 1)
            self.ce = nn.Linear(ws * ws, self.num_lat, False)
            self.ce_bn = nn.BatchNorm1d(in_channels)
            self.ci_bn2 = nn.BatchNorm1d(in_channels)
            self.act = nn.ReLU(inplace=True)
            if in_channels // 16:
                self.g = 16
            else:
                self.g = in_channels
            self.ci = nn.Linear(
                self.g, out_channels // (in_channels // self.g), bias=False
            )
            self.ci_bn = nn.BatchNorm1d(out_channels)
            self.gd = nn.Linear(self.num_lat, kernel_size * kernel_size, False)
            self.gd2 = nn.Linear(self.num_lat, kernel_size * kernel_size, False)
            self.unfold = nn.Unfold(kernel_size, dilation, padding, stride)
            self.sig = nn.Sigmoid()

    def forward(self, x):
        if self.ind:
            return F.conv2d(
                x,
                self.weight,
                self.bias,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
        else:
            b, c, h, w = x.size()
            weight = self.weight
            gl = self.avg_pool(x).view(b, c, -1)
            out = self.ce(gl)
            ce2 = out
            out = self.ce_bn(out)
            out = self.act(out)
            out = self.gd(out)
            if self.g > 3:
                oc = (
                    self.ci(
                        self.act(
                            self.ci_bn2(ce2)
                            .view(b, c // self.g, self.g, -1)
                            .transpose(2, 3)
                        )
                    )
                    .transpose(2, 3)
                    .contiguous()
                )
            else:
                oc = (
                    self.ci(self.act(self.ci_bn2(ce2).transpose(2, 1)))
                    .transpose(2, 1)
                    .contiguous()
                )
            oc = oc.view(b, self.oc, -1)
            oc = self.ci_bn(oc)
            oc = self.act(oc)
            oc = self.gd2(oc)
            out = self.sig(
                out.view(b, 1, c, self.ks, self.ks)
                + oc.view(b, self.oc, 1, self.ks, self.ks)
            )
            x_un = self.unfold(x)
            b, _, l = x_un.size()
            out = (out * weight.unsqueeze(0)).view(b, self.oc, -1)
            return torch.matmul(out, x_un).view(
                b, self.oc, int(np.sqrt(l)), int(np.sqrt(l))
            )


class DCNv2(ModulatedDeformConv2dPack):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        out_channels = (
            self.deform_groups * 3 * self.kernel_size[0] * self.kernel_size[1]
        )
        pyconv_kernels = [1, 3, 5]
        pyconv_groups = [1, self.deform_groups // 2, self.deform_groups]
        pyconv_levels = []
        for pyconv_kernel, pyconv_group in zip(pyconv_kernels, pyconv_groups):
            pyconv_levels.append(
                nn.Sequential(
                    nn.Conv2d(
                        self.in_channels,
                        out_channels,
                        kernel_size=pyconv_kernel,
                        padding=pyconv_kernel // 2,
                        groups=pyconv_group,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(True),
                )
            )
        self.pyconv_levels = nn.Sequential(*pyconv_levels)
        self.offset = nn.Conv2d(out_channels * 3, out_channels, 1, bias=True)
        self.init_weights()

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for level in self.pyconv_levels:
            out.append(level(x))
        out = torch.cat(out, dim=1)
        out = self.offset(out)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        mask = torch.sigmoid(mask)
        return modulated_deform_conv2d(
            x,
            offset,
            mask,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.deform_groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.bfloat16:
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self._forward_impl(x.float()).to(dtype=x.dtype)
        return self._forward_impl(x)

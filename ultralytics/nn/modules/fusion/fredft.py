# FreDFT: Frequency Domain Fusion Transformer - LFEM, NLFEM, FDFTM
# Ported from FreDFT-main (models/common.py) for visible-infrared object detection.
# Logic kept identical; only change: DeformConv2d _get_p_n/_get_p_0 use offset.device for meshgrid (correct on GPU).

import numbers
import torch
import torch.nn as nn
from einops import rearrange

from ultralytics.nn.modules.conv import Conv, Concat


# ---------- DeformConv2d (for LFEM) ----------
class DeformConv2d(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, stride=1, bias=None, modulation=False):
        super(DeformConv2d, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)

        self.p_conv = nn.Conv2d(inc, 2 * kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
        nn.init.constant_(self.p_conv.weight, 0)
        self.p_conv.register_full_backward_hook(self._set_lr)

        self.modulation = modulation
        if modulation:
            self.m_conv = nn.Conv2d(inc, kernel_size * kernel_size, kernel_size=3, padding=1, stride=stride)
            nn.init.constant_(self.m_conv.weight, 0)
            self.m_conv.register_full_backward_hook(self._set_lr)

    @staticmethod
    def _set_lr(module, grad_input, grad_output):
        grad_input = (grad_input[i] * 0.1 for i in range(len(grad_input)))
        grad_output = (grad_output[i] * 0.1 for i in range(len(grad_output)))

    def forward(self, x):
        offset = self.p_conv(x)
        if self.modulation:
            m = torch.sigmoid(self.m_conv(x))

        dtype = offset.data.type()
        ks = self.kernel_size
        N = offset.size(1) // 2

        if self.padding:
            x = self.zero_padding(x)

        p = self._get_p(offset, dtype)
        p = p.contiguous().permute(0, 2, 3, 1)
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, x.size(2) - 1), torch.clamp(q_lt[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, x.size(2) - 1), torch.clamp(q_rb[..., N:], 0, x.size(3) - 1)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], dim=-1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], dim=-1)

        p = torch.cat([torch.clamp(p[..., :N], 0, x.size(2) - 1), torch.clamp(p[..., N:], 0, x.size(3) - 1)], dim=-1)

        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + g_rb.unsqueeze(dim=1) * x_q_rb + g_lb.unsqueeze(dim=1) * x_q_lb + g_rt.unsqueeze(dim=1) * x_q_rt

        if self.modulation:
            m = m.contiguous().permute(0, 2, 3, 1)
            m = m.unsqueeze(dim=1)
            m = torch.cat([m for _ in range(x_offset.size(1))], dim=1)
            x_offset *= m

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv(x_offset)
        return out

    def _get_p_n(self, N, dtype, device):
        p_n_x, p_n_y = torch.meshgrid(
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1, device=device),
            torch.arange(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1, device=device))
        p_n = torch.cat([torch.flatten(p_n_x), torch.flatten(p_n_y)], 0)
        p_n = p_n.view(1, 2 * N, 1, 1).type(dtype)
        return p_n

    def _get_p_0(self, h, w, N, dtype, device):
        p_0_x, p_0_y = torch.meshgrid(
            torch.arange(1, h * self.stride + 1, self.stride, device=device),
            torch.arange(1, w * self.stride + 1, self.stride, device=device))
        p_0_x = torch.flatten(p_0_x).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0_y = torch.flatten(p_0_y).view(1, 1, h, w).repeat(1, N, 1, 1)
        p_0 = torch.cat([p_0_x, p_0_y], 1).type(dtype)
        return p_0

    def _get_p(self, offset, dtype):
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        dev = offset.device
        p_n = self._get_p_n(N, dtype, dev)
        p_0 = self._get_p_0(h, w, N, dtype, dev)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x = x.contiguous().view(b, c, -1)
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        x_offset = x.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s + ks].contiguous().view(b, c, h, w * ks) for s in range(0, N, ks)], dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h * ks, w * ks)
        return x_offset


def channel_shuffle(x, groups):
    batch_size, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batch_size, -1, height, width)
    return x


# ---------- LFEM: Local Feature Enhancement Module ----------
class LFEM(nn.Module):
    def __init__(self, in_channels):
        super(LFEM, self).__init__()
        self.CBSk1 = Conv(in_channels, in_channels, 1, 1)
        self.CBSk3 = Conv(in_channels, in_channels, 3, 1)
        self.dconv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )
        self.dfconv = DeformConv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False, modulation=True)
        self.bn = nn.BatchNorm2d(in_channels)
        self.silu = nn.SiLU()
        self.dwconv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )
        self.CBS4C = Conv(4 * in_channels, in_channels, 1, 1)

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) == 2:
            rgb_fea, ir_fea = x[0], x[1]
        else:
            raise TypeError(f"LFEM expects list/tuple of 2 tensors (rgb, ir), got {type(x)}")

        rgb_fea0 = self.CBSk1(rgb_fea)
        rgb_fea1 = self.CBSk3(rgb_fea0)
        rgb_fea2 = self.dconv(rgb_fea0)
        rgb_fea3 = self.silu(self.bn(self.dfconv(rgb_fea0)))
        rgb_fea4 = self.dwconv(rgb_fea0)
        rgb_fea_cat = torch.cat([rgb_fea1, rgb_fea2, rgb_fea3, rgb_fea4], dim=1)
        rgb_fea_cat = channel_shuffle(rgb_fea_cat, 32)
        new_rgb_fea = self.CBS4C(rgb_fea_cat)
        new_rgb = new_rgb_fea + rgb_fea

        ir_fea0 = self.CBSk1(ir_fea)
        ir_fea1 = self.CBSk3(ir_fea0)
        ir_fea2 = self.dconv(ir_fea0)
        ir_fea3 = self.silu(self.bn(self.dfconv(ir_fea0)))
        ir_fea4 = self.dwconv(ir_fea0)
        ir_fea_cat = torch.cat([ir_fea1, ir_fea2, ir_fea3, ir_fea4], dim=1)
        ir_fea_cat = channel_shuffle(ir_fea_cat, 32)
        new_ir_fea = self.CBS4C(ir_fea_cat)
        new_ir = new_ir_fea + ir_fea

        return [new_rgb, new_ir]


# ---------- NLFEM: Cross-modal Global Modeling Module (CGMM) ----------
class NLFEM(nn.Module):
    def __init__(self, in_channels):
        super(NLFEM, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)
        self.key = Conv(in_channels, 1, 1, 1)
        self.value = Conv(in_channels, in_channels, 1, 1)
        self.convb = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=1, bias=False)
        self.conv_half = Conv(2, 1, 1, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.layernorm = nn.LayerNorm([in_channels, 1, 1])

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) == 2:
            rgb_fea, ir_fea = x[0], x[1]
        else:
            raise TypeError(f"NLFEM expects list/tuple of 2 tensors (rgb, ir), got {type(x)}")

        N, C, H, W = rgb_fea.shape
        rgb_fea_conv = self.conv(rgb_fea)
        ir_fea_conv = self.conv(ir_fea)

        rgb_avg = self.avg_pool(rgb_fea_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_max = self.max_pool(rgb_fea_conv).softmax(1).contiguous().view(N, 1, 1, C)
        rgb_key = self.key(rgb_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        rgb_value = self.value(rgb_fea).contiguous().view(N, 1, C, -1)

        ir_avg = self.avg_pool(ir_fea_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_max = self.max_pool(ir_fea_conv).softmax(1).contiguous().view(N, 1, 1, C)
        ir_key = self.key(ir_fea).contiguous().view(N, 1, -1, 1).softmax(2)
        ir_value = self.value(ir_fea).contiguous().view(N, 1, C, -1)

        rgb_fea_ = torch.matmul(ir_value, rgb_key).contiguous().view(N, C, 1, 1)
        rgb_fea_avg = torch.matmul(rgb_avg, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_max = torch.matmul(rgb_max, ir_value).contiguous().view(N, 1, H, W)
        rgb_fea_cat = torch.cat([rgb_fea_avg, rgb_fea_max], 1)
        out_rgb_fea = self.layernorm(self.convb(rgb_fea_)).sigmoid() * self.conv_half(rgb_fea_cat)

        ir_fea_ = torch.matmul(rgb_value, ir_key).contiguous().view(N, C, 1, 1)
        ir_fea_avg = torch.matmul(ir_avg, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_max = torch.matmul(ir_max, rgb_value).contiguous().view(N, 1, H, W)
        ir_fea_cat = torch.cat([ir_fea_avg, ir_fea_max], 1)
        out_ir_fea = self.layernorm(self.convb(ir_fea_)).sigmoid() * self.conv_half(ir_fea_cat)

        out_rgb = out_rgb_fea + rgb_fea
        out_ir = out_ir_fea + ir_fea
        return [out_rgb, out_ir]


# ---------- to_3d / to_4d for LayerNorm (4D <-> 3D) ----------
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class _FreDFT_LayerNorm(nn.Module):
    """LayerNorm for 4D input (B,C,H,W), used only inside FDCA/FDFTM."""

    def __init__(self, dim, LayerNorm_type):
        super(_FreDFT_LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


# ---------- FDFFN: Frequency Domain Feed-Forward Layer ----------
class FDFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FDFFN, self).__init__()
        self.patch_size = 2  # FreDFT 原版有，未在 forward 中使用，保留以完全一致
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv5x5 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, groups=hidden_features, bias=bias)
        self.dwconv7x7 = nn.Conv2d(hidden_features, hidden_features, kernel_size=7, stride=1, padding=3, groups=hidden_features, bias=bias)
        self.relu3 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.relu7 = nn.ReLU()
        self.dwconv3x3_1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv5x5_1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, groups=hidden_features, bias=bias)
        self.dwconv7x7_1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=7, stride=1, padding=3, groups=hidden_features, bias=bias)
        self.relu3_1 = nn.ReLU()
        self.relu5_1 = nn.ReLU()
        self.relu7_1 = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features * 3, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x3 = self.relu3(self.dwconv3x3(x))
        x5 = self.relu5(self.dwconv5x5(x))
        x7 = self.relu7(self.dwconv7x7(x))

        x3_patch_fft = torch.fft.rfft2(x3.float())
        x5_patch_fft = torch.fft.rfft2(x5.float())
        x7_patch_fft = torch.fft.rfft2(x7.float())

        x1_3, x2_3, x3_3 = x3_patch_fft.chunk(3, dim=1)
        x1_5, x2_5, x3_5 = x5_patch_fft.chunk(3, dim=1)
        x1_7, x2_7, x3_7 = x7_patch_fft.chunk(3, dim=1)

        x3_patch_fft = torch.cat([x1_3, x1_5, x1_7], dim=1)
        x5_patch_fft = torch.cat([x2_3, x2_5, x2_7], dim=1)
        x7_patch_fft = torch.cat([x3_3, x3_5, x3_7], dim=1)

        x3 = torch.fft.irfft2(x3_patch_fft, s=(x3.shape[2], x3.shape[3]))
        x5 = torch.fft.irfft2(x5_patch_fft, s=(x5.shape[2], x5.shape[3]))
        x7 = torch.fft.irfft2(x7_patch_fft, s=(x7.shape[2], x7.shape[3]))

        x3 = self.relu3_1(self.dwconv3x3_1(x3))
        x5 = self.relu5_1(self.dwconv5x5_1(x5))
        x7 = self.relu7_1(self.dwconv7x7_1(x7))

        x = torch.cat([x3, x5, x7], dim=1)
        x = self.project_out(x)
        return x


# ---------- FDCA: Multimodal Frequency Domain Attention ----------
class FDCA(nn.Module):
    def __init__(self, dim, bias):
        super(FDCA, self).__init__()
        self.norm1 = _FreDFT_LayerNorm(dim, LayerNorm_type='WithBias')
        self.patch_size = 2  # FreDFT 原版有，未在 forward 中使用，保留以完全一致
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, kernel_size=3, stride=1, padding=1, groups=dim * 6, bias=bias)
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = _FreDFT_LayerNorm(dim * 2, LayerNorm_type='WithBias')

    def forward(self, x):
        rgb_fea = x[0]
        ir_fea = x[1]

        rgb_fea_norm = self.norm1(rgb_fea)
        ir_fea_norm = self.norm1(ir_fea)

        rgb_hidden = self.to_hidden(rgb_fea_norm)
        ir_hidden = self.to_hidden(ir_fea_norm)

        rgb_q, rgb_k, rgb_v = self.to_hidden_dw(rgb_hidden).chunk(3, dim=1)
        ir_q, ir_k, ir_v = self.to_hidden_dw(ir_hidden).chunk(3, dim=1)

        rgb_q_fft = torch.fft.rfft2(rgb_q.float())
        rgb_k_fft = torch.fft.rfft2(rgb_k.float())
        ir_q_fft = torch.fft.rfft2(ir_q.float())
        ir_k_fft = torch.fft.rfft2(ir_k.float())

        rgb_out = rgb_q_fft * rgb_k_fft
        rgb_out = torch.fft.irfft2(rgb_out, s=(rgb_q.shape[2], rgb_q.shape[3]))
        ir_out = ir_q_fft * ir_k_fft
        ir_out = torch.fft.irfft2(ir_out, s=(ir_q.shape[2], ir_q.shape[3]))

        rgb_out = self.norm(rgb_out)
        ir_out = self.norm(ir_out)

        rgb_output = ir_v * rgb_out
        ir_output = rgb_v * ir_out

        rgb_output = self.project_out(rgb_output)
        ir_output = self.project_out(ir_output)
        return rgb_output, ir_output


# ---------- FDFTM: Frequency Domain Feature Aggregation Module (FDFAM) ----------
class FDFTM(nn.Module):
    def __init__(self, dim):
        super(FDFTM, self).__init__()
        bias = False
        LayerNorm_type = 'WithBias'
        ffn_expansion_factor = 3

        self.attn = FDCA(dim, bias)
        self.norm2 = _FreDFT_LayerNorm(dim, LayerNorm_type)
        self.ffn = FDFFN(dim, ffn_expansion_factor, bias)
        self.concat = Concat(dimension=1)
        self.conv = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.relu = nn.ReLU()

    def forward(self, x):
        if isinstance(x, (list, tuple)) and len(x) == 2:
            rgb_fea, ir_fea = x[0], x[1]
        else:
            raise TypeError(f"FDFTM expects list/tuple of 2 tensors (rgb, ir), got {type(x)}")

        rgb_fea_out, ir_fea_out = self.attn([rgb_fea, ir_fea])
        rgb_att_out = rgb_fea + rgb_fea_out
        ir_att_out = ir_fea + ir_fea_out
        rgb_fea = rgb_att_out + self.ffn(self.norm2(rgb_att_out))
        ir_fea = ir_att_out + self.ffn(self.norm2(ir_att_out))

        fea_cat = self.concat([rgb_fea, ir_fea])
        out_fea = self.relu(self.conv(fea_cat))
        return out_fea

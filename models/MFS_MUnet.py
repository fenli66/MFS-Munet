import torch
from torch import nn
import torch.nn.functional as F

from timm.models.layers import trunc_normal_
import math
from mamba_ssm import Mamba
import torch.fft as fft
from torchvision.ops import DeformConv2d




class PVMLayer(nn.Module):
    def __init__(self, input_dim, output_dim, d_state = 16, d_conv = 4, expand = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm = nn.LayerNorm(input_dim)

        self.mamba = Mamba(
                d_model=input_dim//4,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
        )
        self.proj = nn.Linear(input_dim, output_dim)
        self.skip_scale= nn.Parameter(torch.ones(1))
    
    def forward(self, x):
        B, C = x.shape[:2]  # B=24, C =[24, 32, 48, 64]  D =[32*32,16*16,8*8,8*8]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)

        x1, x2, x3, x4 = torch.chunk(x_norm, 4, dim=2)
        x_mamba1 = self.mamba(x1) + self.skip_scale * x1
        x_mamba2 = self.mamba(x2) + self.skip_scale * x2
        x_mamba3 = self.mamba(x3) + self.skip_scale * x3
        x_mamba4 = self.mamba(x4) + self.skip_scale * x4
        x_mamba = torch.cat([x_mamba1, x_mamba2,x_mamba3,x_mamba4], dim=2)

        x_mamba = self.norm(x_mamba)
        x_mamba = self.proj(x_mamba)
        out = x_mamba.transpose(-1, -2).reshape(B, self.output_dim, *img_dims)
        return out

class MFSModule(nn.Module):
    def __init__(self, input_dim, output_dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.freq_filter = FrequencyFilter(input_dim)
        self.spat_module = ProgressiveDeformableModule(input_dim, input_dim)
        
        self.norm = nn.LayerNorm(2*input_dim)
        self.mamba = Mamba(
            d_model=input_dim//2,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.proj = nn.Linear(2*input_dim, output_dim)
        self.skip_scale = nn.Parameter(torch.ones(1))
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        freq_feat = self.freq_filter(x)
        spat_feat = self.spat_module(x)
        
        concat = torch.cat([freq_feat, spat_feat], dim=1)
        
        n_tokens = concat.shape[2:].numel()
        x_flat = concat.reshape(B, 2*C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        
        x1, x2, x3, x4 = torch.chunk(x_norm, 4, dim=2)
        x_mamba1 = self.mamba(x1) + self.skip_scale * x1
        x_mamba2 = self.mamba(x2) + self.skip_scale * x2
        x_mamba3 = self.mamba(x3) + self.skip_scale * x3
        x_mamba4 = self.mamba(x4) + self.skip_scale * x4
        x_mamba = torch.cat([x_mamba1, x_mamba2, x_mamba3, x_mamba4], dim=2)
        
        x_mamba = self.norm(x_mamba)
        x_mamba = self.proj(x_mamba)
        out = x_mamba.transpose(-1, -2).reshape(B, self.output_dim, H, W)
        
        return out


class BidirectionalBridge(nn.Module):
    def __init__(self, c_list=[8, 16, 24, 32, 48], d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.c_list = c_list
        self.num_scales = len(c_list)
        
        self.mambas = nn.ModuleList([
            Mamba(
                d_model=c,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            ) for c in c_list
        ])
        
        self.norms = nn.ModuleList([nn.LayerNorm(c) for c in c_list])
        
        self.top_down_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_list[i+1], c_list[i], 1),
                nn.BatchNorm2d(c_list[i]),
                nn.ReLU(inplace=True)
            ) for i in range(self.num_scales - 1)
        ])
        
        self.bottom_up_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_list[i], c_list[i+1], 3, 2, 1),
                nn.BatchNorm2d(c_list[i+1]),
                nn.ReLU(inplace=True)
            ) for i in range(self.num_scales - 1)
        ])
        
        self.fusion_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c * 3, c, 1),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True)
            ) for c in c_list
        ])
        
        self.skip_scale = nn.Parameter(torch.ones(1))
        
    def forward(self, t1, t2, t3, t4, t5):
        features = [t1, t2, t3, t4, t5]
        B = t1.shape[0]
        
        mamba_outputs = []
        for i, feat in enumerate(features):
            C, H, W = feat.shape[1:]
            feat_seq = feat.reshape(B, C, H*W).transpose(1, 2)
            feat_mamba = self.mambas[i](feat_seq) + self.skip_scale * feat_seq
            feat_mamba = self.norms[i](feat_mamba)
            feat_mamba = feat_mamba.transpose(1, 2).reshape(B, C, H, W)
            mamba_outputs.append(feat_mamba)
        
        top_down_features = [None] * self.num_scales
        top_down_features[-1] = mamba_outputs[-1]
        
        for i in range(self.num_scales - 2, -1, -1):
            deeper_feat = top_down_features[i + 1]
            H, W = mamba_outputs[i].shape[2:]
            deeper_upsampled = F.interpolate(
                deeper_feat, 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            )
            top_down_features[i] = self.top_down_convs[i](deeper_upsampled)
        
        bottom_up_features = [None] * self.num_scales
        bottom_up_features[0] = mamba_outputs[0]
        
        for i in range(1, self.num_scales):
            shallower_feat = bottom_up_features[i - 1]
            bottom_up_features[i] = self.bottom_up_convs[i - 1](shallower_feat)
        
        outputs = []
        for i in range(self.num_scales):
            concat = torch.cat([
                mamba_outputs[i],
                top_down_features[i],
                bottom_up_features[i]
            ], dim=1)
            fused = self.fusion_convs[i](concat)
            fused = fused + features[i]
            outputs.append(fused)
        
        return tuple(outputs)


class FrequencyFilter(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        
        self.mask_generator = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, 1, 1),
            nn.Sigmoid()
        )
        
        self.freq_band_weights = nn.Parameter(torch.ones(3) / 3)
        
        self.channel_adjust = nn.Conv2d(in_channels, in_channels, 1)
        
    def split_freq_bands(self, msF, h, w):
        fh, fw = msF.shape[2:]
        
        low_mask = torch.zeros_like(msF)
        low_mask[:, :, :fh//3, :fw//3] = 1
        
        high_mask = torch.zeros_like(msF)
        high_mask[:, :, 2*fh//3:, 2*fw//3:] = 1
        
        mid_mask = 1 - low_mask - high_mask
        
        return msF * low_mask, msF * mid_mask, msF * high_mask
    
    def forward(self, x):
        b, c, h, w = x.shape
        
        msF = fft.rfft2(x, norm='ortho')
        
        low_freq, mid_freq, high_freq = self.split_freq_bands(msF, h, w)
        
        weights = F.softmax(self.freq_band_weights, dim=0)
        msF_weighted = (weights[0] * low_freq + 
                       weights[1] * mid_freq + 
                       weights[2] * high_freq)
        
        freq_out = torch.abs(fft.irfft2(msF_weighted, s=(h, w), norm='ortho'))
        
        mask = self.mask_generator(x)
        out = freq_out * mask + x * (1 - mask)
        
        out = self.channel_adjust(out)
        
        return out


class ProgressiveDeformableModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.base_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.offset_conv = nn.Conv2d(out_channels, 18, 3, 1, 1)
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)
        
        self.deform_conv = DeformConv2d(out_channels, out_channels, 3, 1, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        
        self.alpha = nn.Parameter(torch.zeros(1))
        
        self.residual = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        base_feat = self.base_conv(x)
        
        offset = self.offset_conv(base_feat)
        deform_feat = self.deform_conv(base_feat, offset)
        deform_feat = self.bn(deform_feat)
        
        alpha = torch.sigmoid(self.alpha)
        out = (1 - alpha) * base_feat + alpha * deform_feat
        
        residual = self.residual(x)
        out = self.relu(out + residual)
        
        return out


class MFS_Munet(nn.Module):
    
    def __init__(self, num_classes=4, input_channels=3, c_list=[8,16,24,32,48,64],
                bridge=True):
        super().__init__()

        self.bridge = bridge
        
        self.encoder1 = nn.Sequential(
            nn.Conv2d(input_channels, c_list[0], 3, stride=1, padding=1),
        )
        self.encoder2 =nn.Sequential(
            nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1),
        ) 
        self.encoder3 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1),
        )
        self.encoder4 = MFSModule(input_dim=c_list[2], output_dim=c_list[3])

        self.encoder5 = nn.Sequential(
            PVMLayer(input_dim=c_list[3], output_dim=c_list[4])
        )
        self.encoder6 = nn.Sequential(
            PVMLayer(input_dim=c_list[4], output_dim=c_list[5])
        )

        if bridge:
            self.scab = BidirectionalBridge(c_list[:5])
        self.decoder1 = nn.Sequential(
            PVMLayer(input_dim=c_list[5], output_dim=c_list[4])
        ) 
        self.decoder2 = nn.Sequential(
            PVMLayer(input_dim=c_list[4], output_dim=c_list[3])
        ) 
        self.decoder3 = MFSModule(input_dim=c_list[3], output_dim=c_list[2])
        self.decoder4 = nn.Sequential(
            nn.Conv2d(c_list[2], c_list[1], 3, stride=1, padding=1),
        )  
        self.decoder5 = nn.Sequential(
            nn.Conv2d(c_list[1], c_list[0], 3, stride=1, padding=1),
        )  
        self.ebn1 = nn.GroupNorm(4, c_list[0])
        self.ebn2 = nn.GroupNorm(4, c_list[1])
        self.ebn3 = nn.GroupNorm(4, c_list[2])
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])
        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])
        self.dbn4 = nn.GroupNorm(4, c_list[1])
        self.dbn5 = nn.GroupNorm(4, c_list[0])

        self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        
        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)),2,2))
        t1 = out
        out = F.gelu(F.max_pool2d(self.ebn2(self.encoder2(out)),2,2))
        t2 = out

        out = F.gelu(F.max_pool2d(self.ebn3(self.encoder3(out)),2,2))
        t3 = out
        
        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)),2,2))
        t4 = out
        
        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)),2,2))
        t5 = out

        if self.bridge: t1, t2, t3, t4, t5 = self.scab(t1, t2, t3, t4, t5)
        
        out = F.gelu(self.encoder6(out))
        
        out5 = F.gelu(self.dbn1(self.decoder1(out)))
        out5 = torch.add(out5, t5)
        
        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)),scale_factor=(2,2),mode ='bilinear',align_corners=True))
        out4 = torch.add(out4, t4)
        
        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)),scale_factor=(2,2),mode ='bilinear',align_corners=True))
        out3 = torch.add(out3, t3)
        
        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)),scale_factor=(2,2),mode ='bilinear',align_corners=True))
        out2 = torch.add(out2, t2) 
        
        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)),scale_factor=(2,2),mode ='bilinear',align_corners=True))
        out1 = torch.add(out1, t1)
        
        out0 = F.interpolate(self.final(out1),scale_factor=(2,2),mode ='bilinear',align_corners=True)
 
        return out0



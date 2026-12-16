import numpy as np
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from Inception import InceptionTimeClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import ModelInfo


def _cfg(configs, name, default):
    value = getattr(configs, name, None)
    return default if value is None else value


def _as_bool(value):
    if isinstance(value, str):
        return value.lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _rearrange_windows(x):
    return x.permute(0, 2, 1, 3).unsqueeze(2).contiguous()


def _center_align_response(p, seq_len, shapelet_len, stride):
    """[B,N,K,C] -> [B,K,C,T]，把窗口响应放回窗口中心。"""
    b, n, k, c = p.shape
    centers = torch.arange(n, device=p.device) * int(stride) + int(shapelet_len) // 2
    centers = centers.clamp(max=int(seq_len) - 1).long()
    src = p.permute(0, 2, 3, 1).contiguous()
    index = centers.view(1, 1, 1, n).expand(b, k, c, n)
    return src.new_zeros(b, k, c, int(seq_len)).scatter(3, index, src)


class Shapelet(nn.Module):
    """原始 SBM：每个 (shapelet, channel) 独立匹配，并在时间维独立取 max。"""
    def __init__(self, dim_data, shapelet_len, num_shapelet=10, stride=1, eps=1.0,
                 distance_func="euclidean", memory_efficient=False):
        super().__init__()
        self.dim = dim_data
        self.length = shapelet_len
        self.n = num_shapelet
        self.stride = stride
        self.eps = eps
        self.distance_func = distance_func
        self.memory_efficient = memory_efficient
        self.weights = nn.Parameter(torch.normal(0, 1, (self.n, self.dim, self.length)))

    def forward(self, x, return_response=False):
        windows = _rearrange_windows(x.unfold(2, self.length, self.stride))  # [B,N,1,C,L]

        if self.distance_func == "cosine":
            d = 1.0 - F.cosine_similarity(windows, self.weights, dim=-1)
        elif self.distance_func == "pearson":
            wx = windows - windows.mean(dim=-1, keepdim=True)
            sw = self.weights - self.weights.mean(dim=-1, keepdim=True)
            num = (wx * sw).sum(dim=-1)
            den = torch.sqrt((wx.pow(2).sum(dim=-1) * sw.pow(2).sum(dim=-1)).clamp_min(1e-12))
            d = 1.0 - num / den
        else:
            d = (windows - self.weights).abs().mean(dim=-1)

        p = torch.exp(-torch.pow(self.eps * d, 2))                          # [B,N,K,C]
        hard = torch.zeros_like(p).scatter_(1, p.argmax(dim=1, keepdim=True), 1.0)
        soft = torch.softmax(p, dim=1)
        onehot_max = hard + soft - soft.detach()
        max_p = torch.sum(onehot_max * p, dim=1)                            # [B,K,C]
        min_dist = d.min(dim=1).values                                      # [B,K,C]

        if return_response:
            return max_p, min_dist, p
        return max_p.flatten(start_dim=1), min_dist.flatten(start_dim=1)

    def derivative(self):
        return torch.diff(self.weights, dim=-1)


def _inception_kernel_sizes(kernel_size):
    kernels = [kernel_size // (2 ** i) for i in range(3)]
    kernels = [k if k % 2 == 1 else k - 1 for k in kernels]
    return [max(1, k) for k in kernels]


class ResponseInceptionModule(nn.Module):
    """ShapeletInception 风格：1x1 bottleneck + 三个时间卷积分支 + max-pool 分支。"""
    def __init__(self, in_channels, branch_channels=8, kernel_size=40, bottleneck=True):
        super().__init__()
        kernels = _inception_kernel_sizes(kernel_size)
        use_bottleneck = bottleneck and in_channels > 1
        reduced_channels = branch_channels if use_bottleneck else in_channels
        self.bottleneck = nn.Conv1d(in_channels, branch_channels, 1, bias=False) if use_bottleneck else nn.Identity()
        self.convs = nn.ModuleList([
            nn.Conv1d(reduced_channels, branch_channels, k, padding=k // 2, bias=False) for k in kernels
        ])
        self.maxpool_branch = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, 1, bias=False),
        )
        self.norm = nn.InstanceNorm1d(branch_channels * 4, affine=True)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        z = self.bottleneck(x)
        h = torch.cat([conv(z) for conv in self.convs] + [self.maxpool_branch(residual)], dim=1)
        return self.act(self.norm(h))


class ResponseInceptionBlock(nn.Module):
    """三层 Response Inception；第一层直接融合 K*C 输入通道。"""
    def __init__(self, in_channels, branch_channels=8, kernel_size=40, depth=3, use_residual=True):
        super().__init__()
        self.use_residual = bool(use_residual)
        self.layers = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        current_channels = int(in_channels)
        out_channels = int(branch_channels) * 4
        for _ in range(int(depth)):
            self.layers.append(ResponseInceptionModule(current_channels, branch_channels, kernel_size, bottleneck=True))
            if self.use_residual:
                self.residual_projections.append(nn.Sequential(
                    nn.Conv1d(current_channels, out_channels, 1, bias=False),
                    nn.BatchNorm1d(out_channels),
                ))
            current_channels = out_channels
        self.out_channels = current_channels
        self.residual_act = nn.GELU()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            residual = x
            x = layer(x)
            if self.use_residual:
                x = self.residual_act(x + self.residual_projections[i](residual))
        return x


class OccurrenceInceptionEncoder(nn.Module):
    """
    V7 Occurrence：
        [B,K,C,T] -> [B,K*C,T] -> 3-layer Inception -> GAP -> [B,D].

    这里不保留显式 K/C token，也不使用 Attention；第一层 1x1 bottleneck
    直接学习不同 shapelet / channel response 的联合组合。
    """
    def __init__(self, in_channels, branch_channels=8, kernel_size=40, depth=3):
        super().__init__()
        self.backbone = ResponseInceptionBlock(
            in_channels=in_channels, branch_channels=branch_channels, kernel_size=kernel_size, depth=depth, use_residual=True
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = self.backbone.out_channels

    def forward(self, response):
        b, k, c, t = response.shape
        x = response.reshape(b, k * c, t)
        feature_map = self.backbone(x)
        feature = self.pool(feature_map).flatten(start_dim=1)
        return feature, feature_map


class ShapeBottleneckModel(nn.Module):
    """
    V7：原始 SBM + 三层 Inception Occurrence 辅助分支；仅使用 Fixed residual 融合。

    SBM:
        R[B,N,K,C] -> max_N -> [B,K,C] -> flatten -> Linear

    Occurrence:
        R[B,K_all,C,T]
        -> R/r + presence gate
        -> reshape [B,K_all*C,T]
        -> 3-layer Response Inception（直接融合 K/C）
        -> Global Average Pool
        -> z_occ

    Fusion:
        fixed_residual: z = z_sbm + alpha * z_occ
    """
    def __init__(self, configs, num_shapelet=None, shapelet_len=None):
        super().__init__()
        shapelet_len = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8] if shapelet_len is None else shapelet_len
        num_shapelet = [10] * len(shapelet_len) if num_shapelet is None else num_shapelet
        num_shapelet = [num_shapelet] * len(shapelet_len) if isinstance(num_shapelet, int) else num_shapelet
        if len(num_shapelet) != len(shapelet_len):
            raise ValueError("num_shapelet and shapelet_len must have the same number of scales")

        self.configs = configs
        self.num_channel = configs.enc_in
        self.num_class = configs.num_class
        self.num_shapelet_per_scale = list(num_shapelet)
        self.num_scales = len(num_shapelet)
        self.shapelet_len = []

        # 1) 原始 SBM：保持 V4 不变。
        self.shapelets = nn.ModuleList()
        for i, ratio in enumerate(shapelet_len):
            length = max(3, int(np.ceil(float(ratio) * configs.seq_len)))
            stride = 1 if configs.seq_len < 3000 else max(1, int(np.log2(length)))
            self.shapelets.append(Shapelet(
                self.num_channel, length, self.num_shapelet_per_scale[i], stride,
                configs.epsilon, configs.distance_func, configs.memory_efficient,
            ))
            self.shapelet_len.append(length)

        self.total_shapelets = int(sum(self.num_shapelet_per_scale) * self.num_channel)
        self.output_layer = nn.Linear(self.total_shapelets, self.num_class, bias=False)
        self.dropout = nn.Dropout(configs.dropout)
        self.distance_metric = nn.PairwiseDistance(p=2)
        self.lambda_reg = configs.lambda_reg
        self.lambda_div = configs.lambda_div

        # 2) Occurrence V7：所有尺度 response 合并后，把 K*C 直接作为 Conv1d 输入通道。
        self.use_occurrence = _as_bool(_cfg(configs, "model_use_occurrence", True))
        self.occ_detach_shapelet = _as_bool(_cfg(configs, "occ_detach_shapelet", True))
        self.occ_normalize_response = _as_bool(_cfg(configs, "occ_normalize_response", True))
        self.occ_presence_gate = _as_bool(_cfg(configs, "occ_presence_gate", True))
        branch_dim = int(_cfg(configs, "occ_branch_channels", 8))
        kernel_size = int(_cfg(configs, "occ_kernel_size", 40))
        self.occ_depth = max(1, int(_cfg(configs, "occ_depth", 3)))
        occ_dropout = float(_cfg(configs, "occ_dropout", 0.0))
        self.occurrence_rho = float(_cfg(configs, "occurrence_rho", 0.5))
        self.occurrence_tau = max(float(_cfg(configs, "occurrence_tau", 0.1)), 1e-6)
        self.occurrence_eps = 1e-6

        self.occ_encoder = OccurrenceInceptionEncoder(
            in_channels=self.total_shapelets, branch_channels=branch_dim, kernel_size=kernel_size, depth=self.occ_depth
        )
        self.occ_dim = self.occ_encoder.out_dim
        self.occ_head = nn.Sequential(nn.Dropout(occ_dropout), nn.Linear(self.occ_dim, self.num_class))

        # 3) V7 只使用 Fixed residual：z_final = z_sbm + alpha * z_occ。
        self.fusion_mode = "fixed_residual"
        self.fusion_detach_sbm = _as_bool(_cfg(configs, "fusion_detach_sbm", True))
        self.occurrence_alpha = float(_cfg(configs, "occurrence_alpha", 0.3))
        self.gini_threshold = None  # 仅保留 Gini 作为诊断量，不参与融合。

        self.last_occurrence_map = None
        self.last_occurrence_repr = None

    def _gini(self, sbm_logits):
        """与 InterpGN 一致的 modified Gini confidence。"""
        p = F.softmax(sbm_logits, dim=-1)
        c = p.shape[-1]
        if c <= 1:
            eta = torch.ones_like(p[..., :1])
        else:
            gini = p.pow(2).sum(dim=-1, keepdim=True)
            eta = ((c * gini - 1.0) / (c - 1.0)).clamp(0.0, 1.0)

        return eta

    def _fuse(self, sbm_logits, occ_logits):
        sbm = sbm_logits.detach() if self.fusion_detach_sbm else sbm_logits
        eta = self._gini(sbm)
        alpha = torch.full_like(eta, self.occurrence_alpha)
        final = sbm + alpha * occ_logits
        return final, eta, alpha

    def _prepare_occurrence(self, response, strength):
        """
        response: [B,K,C,T], strength: [B,K,C]

        默认：detach response -> R/r 去强度 -> presence gate 抑制弱匹配噪声。
        """
        x = response.detach() if self.occ_detach_shapelet else response
        if self.occ_normalize_response:
            x = x / (strength.detach().unsqueeze(-1) + self.occurrence_eps)
        if self.occ_presence_gate:
            gate = torch.sigmoid((strength.detach() - self.occurrence_rho) / self.occurrence_tau)
            x = x * gate.unsqueeze(-1)
        return x

    def forward(self, x, *args, **kwargs):
        del args, kwargs
        x = x.permute(0, 2, 1).contiguous()                                 # [B,C,T]
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-8)

        strengths, dists, scale_responses, scale_strengths = [], [], [], []
        for module in self.shapelets:
            if self.use_occurrence:
                strength, dist, response = module(x, return_response=True)
                strengths.append(strength.flatten(start_dim=1))
                dists.append(dist.flatten(start_dim=1))
                scale_strengths.append(strength)                             # [B,K_s,C]
                scale_responses.append(_center_align_response(
                    response, x.shape[-1], module.length, module.stride
                ))                                                          # [B,K_s,C,T]
            else:
                strength, dist = module(x, return_response=False)
                strengths.append(strength)
                dists.append(dist)

        shapelet_probs = torch.cat(strengths, dim=-1)                       # [B,sum(K_s*C)]
        shapelet_dists = torch.cat(dists, dim=-1)
        sbm_logits = self.output_layer(self.dropout(shapelet_probs))

        if self.use_occurrence:
            # Occurrence V7：忽略尺度身份，所有 response 合并后把 K*C 作为 Inception 输入通道。
            response = torch.cat(scale_responses, dim=1)                    # [B,K_all,C,T]
            strength = torch.cat(scale_strengths, dim=1)                    # [B,K_all,C]
            occ_input = self._prepare_occurrence(response, strength)        # [B,K_all,C,T]
            occ_repr, occ_map = self.occ_encoder(occ_input)                 # [B,D], [B,D,T]
            occ_logits = self.occ_head(occ_repr)                            # [B,Y]
            final_logits, eta, fusion_alpha = self._fuse(sbm_logits, occ_logits)
            self.last_occurrence_map = occ_map.detach()
            self.last_occurrence_repr = occ_repr.detach()
        else:
            occ_map = None
            occ_repr = None
            occ_logits = torch.zeros_like(sbm_logits)
            final_logits = sbm_logits
            eta = self._gini(sbm_logits.detach())
            fusion_alpha = torch.zeros_like(eta)
            self.last_occurrence_map = None
            self.last_occurrence_repr = None

        info = ModelInfo(
            d=shapelet_dists,
            p=shapelet_probs,
            shapelet_preds=sbm_logits,
            preds=final_logits,
            loss=self.loss().unsqueeze(0),
        )
        info.sbm_logits = sbm_logits
        info.occurrence_logits = occ_logits
        info.final_logits = final_logits
        info.gini_eta = eta
        info.fusion_alpha = fusion_alpha
        info.fusion_mode = self.fusion_mode
        info.use_occurrence = self.use_occurrence
        info.occurrence_map = occ_map
        info.occurrence_repr = occ_repr
        return final_logits, info

    def step(self):
        with torch.no_grad():
            self.output_layer.weight.clamp_(0.0)

    def loss(self):
        loss_reg = self.output_layer.weight.abs().mean()
        loss_div = self.diversity() if self.lambda_div > 0 else self.output_layer.weight.new_tensor(0.0)
        return self.lambda_reg * loss_reg + self.lambda_div * loss_div

    def diversity(self):
        loss = 0.0
        for s in self.shapelets:
            sh = s.weights.permute(1, 0, 2)                                 # [C,K,L]
            dist = self.distance_metric(sh.unsqueeze(1), sh.unsqueeze(2))
            mask = torch.ones_like(dist) - torch.eye(sh.shape[1], device=dist.device).unsqueeze(0)
            loss = loss + (torch.exp(-dist) * mask).mean()
        return loss

    def get_shapelets(self):
        shapelets = []
        for s in self.shapelets:
            for k in range(s.weights.shape[0]):
                for c in range(s.weights.shape[1]):
                    shapelets.append((s.weights[k, c].detach().cpu().numpy(), c))
        return shapelets


class TriGiniShapeBottleneckModel(ShapeBottleneckModel):
    """
    V1005：先把 SBM 与 Occurrence 合并，再与 InceptionTime 做 Gini 融合。

    Fusion:
        merged = sbm + alpha * occurrence
        final = eta_merged * merged + (1 - eta_merged) * inception
    """
    def __init__(self, configs, num_shapelet=None, shapelet_len=None):
        super().__init__(configs, num_shapelet, shapelet_len)
        self.use_occurrence = True
        self.use_inception = True
        self.fusion_mode = "tri_gini"
        self.inception = InceptionTimeClassifier(configs)

    def forward(self, x, *args, **kwargs):
        merged_logits, info = super().forward(x, *args, **kwargs)

        inception_logits = self.inception(x)
        merged_for_gini = merged_logits.detach() if self.fusion_detach_sbm else merged_logits
        eta_merged = self._gini(merged_for_gini)
        final_logits = eta_merged * merged_logits + (1.0 - eta_merged) * inception_logits

        info.merged_logits = merged_logits
        info.inception_logits = inception_logits
        info.final_logits = final_logits
        info.preds = final_logits
        info.eta_merged = eta_merged
        info.gini_eta = eta_merged
        info.fusion_alpha = 1.0 - eta_merged
        info.inception_weight_merged = 1.0 - eta_merged
        info.fusion_mode = self.fusion_mode
        info.use_inception = self.use_inception
        return final_logits, info


ShapeBottleneckModelV7 = ShapeBottleneckModel
ShapeBottleneckModelTriGini = TriGiniShapeBottleneckModel
Model = ShapeBottleneckModel

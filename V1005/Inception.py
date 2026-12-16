import torch
import torch.nn as nn


class InceptionModule(nn.Module):
    def __init__(self, in_channels, branch_channels, kernel_size=40, bottleneck=True):
        super().__init__()
        kernel_sizes = [kernel_size // (2 ** i) for i in range(3)]
        kernel_sizes = [k if k % 2 == 1 else k - 1 for k in kernel_sizes]
        kernel_sizes = [max(1, k) for k in kernel_sizes]

        use_bottleneck = bottleneck and in_channels > 1
        reduced_channels = branch_channels if use_bottleneck else in_channels

        self.bottleneck = (
            nn.Conv1d(in_channels, branch_channels, kernel_size=1, bias=False)
            if use_bottleneck
            else nn.Identity()
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    reduced_channels,
                    branch_channels,
                    kernel_size=k,
                    padding=k // 2,
                    bias=False,
                )
                for k in kernel_sizes
            ]
        )
        self.maxpool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1, bias=False),
        )
        self.norm = nn.InstanceNorm1d(branch_channels * 4, affine=True)
        self.act = nn.GELU()

    def forward(self, x):
        residual_input = x
        x = self.bottleneck(x)
        x = torch.cat([conv(x) for conv in self.convs] + [self.maxpool_branch(residual_input)], dim=1)
        return self.act(self.norm(x))


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, branch_channels, kernel_size=40, depth=3, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.layers = nn.ModuleList()
        self.residual_projections = nn.ModuleList()

        current_channels = in_channels
        out_channels = branch_channels * 4
        for _ in range(depth):
            self.layers.append(
                InceptionModule(
                    in_channels=current_channels,
                    branch_channels=branch_channels,
                    kernel_size=kernel_size,
                    bottleneck=True,
                )
            )
            if use_residual:
                self.residual_projections.append(
                    nn.Sequential(
                        nn.Conv1d(current_channels, out_channels, kernel_size=1, bias=False),
                        nn.BatchNorm1d(out_channels),
                    )
                )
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


class InceptionTimeClassifier(nn.Module):
    def __init__(self, configs):
        super().__init__()

        branch_channels = max(8, getattr(configs, "d_model", 128) // 16)
        depth = max(3, getattr(configs, "e_layers", 2) + 1)
        kernel_size = 40 if configs.seq_len > 10 else max(7, configs.seq_len)
        if kernel_size % 2 == 0:
            kernel_size -= 1

        self.backbone = InceptionBlock(
            in_channels=configs.enc_in,
            branch_channels=branch_channels,
            kernel_size=kernel_size,
            depth=depth,
            use_residual=True,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(getattr(configs, "dropout", 0.0))
        self.head = nn.Linear(self.backbone.out_channels, configs.num_class)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x = x.permute(0, 2, 1)
        x = self.backbone(x)
        x = self.pool(x).flatten(start_dim=1)
        x = self.dropout(x)
        return self.head(x)

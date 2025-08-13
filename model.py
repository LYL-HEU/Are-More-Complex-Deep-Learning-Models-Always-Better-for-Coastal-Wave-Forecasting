from torch import nn
import torch
from torch.nn import TransformerEncoder, TransformerEncoderLayer


from functools import partial
from collections import OrderedDict
import torch
import torch.nn as nn


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class PatchEmbed(nn.Module):
    def __init__(self, data_size=(25, 35), patch_size=5, in_c=12, embed_dim=768, norm_layer=None):
        super().__init__()
        # data_size = (data_size, 35)
        patch_size = (patch_size, patch_size)
        self.data_size = data_size
        self.patch_size = patch_size
        self.grid_size = (data_size[0] // patch_size[0], data_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.data_size[0] and W == self.data_size[1], \
            f"Input data size ({H}*{W}) doesn't match model ({self.data_size[0]}*{self.data_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x


class Attention(nn.Module):
    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=False,
                 qk_scale=None,
                 attn_drop_ratio=0.,
                 proj_drop_ratio=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)

    def forward(self, x):
        # [batch_size, num_patches + 1, total_embed_dim]
        B, N, C = x.shape

        # qkv(): -> [batch_size, num_patches + 1, 3 * total_embed_dim]
        # reshape: -> [batch_size, num_patches + 1, 3, num_heads, embed_dim_per_head]
        # permute: -> [3, batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # transpose: -> [batch_size, num_heads, embed_dim_per_head, num_patches + 1]
        # @: multiply -> [batch_size, num_heads, num_patches + 1, num_patches + 1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # @: multiply -> [batch_size, num_heads, num_patches + 1, embed_dim_per_head]
        # transpose: -> [batch_size, num_patches + 1, num_heads, embed_dim_per_head]
        # reshape: -> [batch_size, num_patches + 1, total_embed_dim]
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 drop_ratio=0.,
                 attn_drop_ratio=0.,
                 drop_path_ratio=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super(Block, self).__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop_ratio=attn_drop_ratio, proj_drop_ratio=drop_ratio)
        self.drop_path = DropPath(drop_path_ratio) if drop_path_ratio > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop_ratio)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, data_size=(25, 35), patch_size=8, in_c=12,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 qk_scale=None, drop_ratio=0.,
                 attn_drop_ratio=0., drop_path_ratio=0., embed_layer=PatchEmbed, norm_layer=None, act_layer=None):
        super(VisionTransformer, self).__init__()
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(data_size=data_size, patch_size=patch_size, in_c=in_c, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_ratio)

        dpr = [x.item() for x in torch.linspace(0, drop_path_ratio, depth)]  # stochastic depth decay rule
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                  drop_ratio=drop_ratio, attn_drop_ratio=attn_drop_ratio, drop_path_ratio=dpr[i],
                  norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        # Weight init
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x + self.pos_embed)  # x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        return x


class WaveHeightPredictionModel(nn.Module):
    def __init__(self, H=60, W=60, input_size=24, out_size=24):
        super(WaveHeightPredictionModel, self).__init__()
        # 3D卷积层用于海域数据
        embed_dim = 64
        patch_size = 10
        self.vit = VisionTransformer(data_size=(H, W), in_c=2*3, patch_size=patch_size, embed_dim=embed_dim, num_heads=8)
        self.conv2d_1 = nn.Conv2d(in_channels=3*2, out_channels=64, kernel_size=(3, 3), padding=1)
        self.conv2d_2 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d((2, 2))

        # 线性层用于CNN特征压缩
        self.fc_cnn = nn.Linear(int(128*(H/4)*(W/4)), 32)
        # self.fc_cnn = nn.Linear(int(embed_dim*(H/patch_size)*(W/patch_size)), 128)
        # self.fc_cnn2 = nn.Linear(int(embed_dim * (H / patch_size) * (W / patch_size)), 128)
        # 1D卷积层（TCN）用于浮标点时间序列数据
        self.lstm = nn.LSTM(input_size=2, hidden_size=64, num_layers=2, batch_first=True)

        self.conv1d = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.fc_buoy1 = nn.Linear(input_size, 64)  # 压缩时间特征

        self.fc_buoy2 = nn.Linear(64, 128)  # 压缩时间特征
        self.fc_buoy3 = nn.Linear(128, 128)
        self.fc_buoy4 = nn.Linear(128, 64)


        # 全连接层
        self.fc1 = nn.Linear(128, out_size)  # 输出未来12小时的预测
        self.fc2 = nn.Linear(256, 1)

    def forward(self, buoy_data, sea_data):
        # CNN部分（海域有义波高数据）
        x = self.conv2d_1(sea_data)
        x = self.pool(self.relu(x))
        x = self.conv2d_2(sea_data)
        x = self.pool(self.relu(x))
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_cnn(x)

        # TCN部分（浮标点时间序列数据）
        # buoy_data = buoy_data.unsqueeze(1)  # 增加通道维度
        buoy_out = self.relu(self.fc_buoy1(buoy_data))
        buoy_out = self.relu(self.fc_buoy2(buoy_out))
        buoy_out = self.relu(self.fc_buoy3(buoy_out))
        buoy_out = self.relu(self.fc_buoy4(buoy_out))

        # 拼接CNN和TCN的输出
        combined = torch.cat((x, buoy_out), dim=1)
        # combined = x.unsqueeze(2)
        # combined = buoy_out.unsqueeze(2)
        # h0 = torch.zeros(2, combined.size(0), 64).to(combined.device)
        # c0 = torch.zeros(2, combined.size(0), 64).to(combined.device)
        # out, _ = self.lstm(combined, (h0, c0))

        # 全连接层
        # output = self.fc1(out[:, -1, :])
        output = self.fc1(combined)
        # output = self.relu(output)
        # output = self.fc2(output)
        return output


class TimeSeriesANN(nn.Module):
    def __init__(self, input_size=2, hidden_size=10, output_size=12):
        super(TimeSeriesANN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class Transformer(nn.Module):
    def __init__(self, input_dim, model_dim, n_heads, num_layers, output_dim):
        super(Transformer, self).__init__()
        self.embedding = nn.Linear(input_dim, model_dim)
        self.transformer = nn.Transformer(
            d_model=model_dim,
            nhead=n_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(model_dim, output_dim)

    def forward(self, x):
        x = self.embedding(x)  # (batch_size, seq_length, model_dim)
        output = self.transformer(x, x)  # Self-attention
        output = self.fc(output[:, -1, :])  # Use the last output
        return output



# class Transformer(nn.Module):
#     def __init__(self, input_dim, model_dim, num_heads, num_layers):
#         super(Transformer, self).__init__()
#         self.input_proj = nn.Linear(input_dim, model_dim)
#         self.transformer = nn.Transformer(d_model=model_dim, nhead=num_heads, num_encoder_layers=num_layers)
#         self.output_proj = nn.Linear(model_dim, input_dim)
#
#     def forward(self, x):
#         x = self.input_proj(x)
#         x = self.transformer(x, x)
#         x = self.output_proj(x)
#         return x

class TCN(nn.Module):
    def __init__(self, input_size, output_size, num_channels, kernel_size, dropout=0.2):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=(kernel_size-1) * dilation_size, dilation=dilation_size),
                       ]
        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        x = self.network(x)
        x = x[:, :, -1]
        return self.linear(x)

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        lstm_out, _ = self.lstm(x)  # lstm_out shape: (batch_size, seq_length, hidden_size)
        # 只取最后一个时间步的输出
        output = self.linear(lstm_out[:, -1, :])  # shape: (batch_size, output_size)
        return output


class PatchTST(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, patch_size, forecast_horizon):
        super(PatchTST, self).__init__()
        self.patch_size = patch_size
        self.forecast_horizon = forecast_horizon

        # Linear projection layer to embed the input features
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # Transformer Encoder Layers
        encoder_layers = TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers=num_layers)

        # Output layer to predict the future values
        self.output_layer = nn.Linear(hidden_dim, forecast_horizon)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        # Reshape input to [batch_size, num_patches, patch_size, input_dim]
        x = x.view(batch_size, -1, self.patch_size, x.size(-1))

        # Flatten patches and embed
        x = x.view(batch_size, -1, x.size(-1))
        x = self.embedding(x)

        # Pass through Transformer Encoder
        x = x.permute(1, 0, 2)  # [seq_len, batch_size, hidden_dim]
        x = self.transformer_encoder(x)

        # Output prediction
        x = x[-1, :, :]  # Use the last time step's representation
        x = self.output_layer(x)

        return x


class ARModel(nn.Module):
    def __init__(self, p):
        super(ARModel, self).__init__()
        self.p = p
        self.linear = nn.Linear(p, 24)

    def forward(self, x):
        return self.linear(x)
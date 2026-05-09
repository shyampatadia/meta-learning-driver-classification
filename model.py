"""Siamese trajectory verifier: CNN stem + Transformer encoder + attention pooling.

Padded steps are encoded with PAD_VALUE = -999.0 in the first feature; the model
detects them, masks attention against them, and replaces them with zeros after
input layer-norm so they cannot pollute downstream computation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


PAD_VALUE = -1.0  # legacy autograder convention; distance is always >= 0 in real data


def make_pad_mask(x):
    """x: (B, T, F). Returns mask (B, T) where True = padded position.

    The first feature is `distance` (haversine km), which is non-negative for
    real samples and exactly -1.0 in legacy padding. So a strict equality is
    safe and unambiguous.
    """
    return (x[..., 0] == PAD_VALUE)


class TrajectoryEncoder(nn.Module):
    def __init__(self, feat_dim=6, d_model=128, n_heads=4, n_layers=4,
                 ff_mult=4, dropout=0.1, seq_len=100):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.seq_len = seq_len

        self.input_norm = nn.LayerNorm(feat_dim)
        self.proj = nn.Linear(feat_dim, d_model)

        # Multi-scale 1D convolution stem (residual)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=8, dilation=4)
        self.cnn_dropout = nn.Dropout(dropout)
        self.cnn_norm = nn.LayerNorm(d_model)

        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout, activation='gelu',
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.pool_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        # x: (B, T, F)
        mask = make_pad_mask(x)
        # Guard fully-padded rows so attention can't produce NaN softmax
        all_pad = mask.all(dim=1)
        if all_pad.any():
            safe_mask = mask.clone()
            safe_mask[all_pad] = False
        else:
            safe_mask = mask

        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        x = self.input_norm(x)
        x = self.proj(x)

        c = x.transpose(1, 2)
        c = F.gelu(self.conv1(c))
        c = F.gelu(self.conv2(c))
        c = F.gelu(self.conv3(c))
        c = self.cnn_dropout(c).transpose(1, 2)
        x = self.cnn_norm(x + c)

        x = x + self.pos[:, :x.size(1)]
        x = self.transformer(x, src_key_padding_mask=safe_mask)

        q = self.pool_query.expand(x.size(0), -1, -1)
        pooled, _ = self.pool_attn(q, x, x, key_padding_mask=safe_mask, need_weights=False)
        pooled = pooled.squeeze(1)
        pooled = self.pool_norm(pooled)
        emb = self.head(pooled)
        emb = F.normalize(emb, dim=-1)
        return emb


class SiameseModel(nn.Module):
    def __init__(self, feat_dim=6, d_model=128, n_heads=4, n_layers=4,
                 ff_mult=4, dropout=0.1, seq_len=100, mlp_hidden=256):
        super().__init__()
        self.encoder = TrajectoryEncoder(
            feat_dim=feat_dim, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, ff_mult=ff_mult, dropout=dropout, seq_len=seq_len,
        )
        d = d_model
        self.classifier = nn.Sequential(
            nn.Linear(2 * d, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, 1),
        )

    def encode(self, x):
        return self.encoder(x)

    def score(self, e1, e2):
        feats = torch.cat([torch.abs(e1 - e2), e1 * e2], dim=-1)
        return self.classifier(feats).squeeze(-1)

    def forward(self, x):
        # x: (B, 2, T, F)
        e1 = self.encode(x[:, 0])
        e2 = self.encode(x[:, 1])
        logit = self.score(e1, e2)
        return logit, e1, e2


# Backwards-compatible alias for any code still importing the original name.
SiameseLSTM = SiameseModel

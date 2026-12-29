import torch
import torch.nn as nn


device = 'cuda' if torch.cuda.is_available() else 'cpu'


class TransformerClassifier(nn.Module):
    def __init__(self, num_classes, d_model=256, nhead=8, num_layers=4, max_len=256):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            batch_first=True,
            norm_first=True,        # use norm first to stabilize training on small dataset
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers,
            enable_nested_tensor=False  # disable warning caused by norm_first
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, SL, _ = x.shape     # (batch_size, sequence_length, d_model)

        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding[:, :SL+1]

        x = self.encoder(x)
        return self.norm(x[:, 0])
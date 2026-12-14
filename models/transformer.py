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
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B, SL, _ = x.shape     # (batch_size, sequence_length, d_model)

        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.positional_embedding[:, :SL+1]

        x = self.encoder(x)
        return self.fc(self.norm(x[:, 0]))


class MILAttnTransformer(nn.Module):
    def __init__(self, num_classes, d_model=256, nhead=8, num_layers=4, max_len=256):
        super().__init__()
        self.transformer = TransformerClassifier(
            d_model=d_model,
            nhead=nhead,
            num_classes=num_classes,
            num_layers=num_layers,
            max_len=max_len
        )
        self.qW = nn.Linear(d_model, d_model)
        self.kW = nn.Linear(d_model, d_model)
        self.vW = nn.Linear(d_model, d_model)
        self.attn = nn.MultiheadAttention(d_model, 2, batch_first=True)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        BCH, BAG, *_ = x.shape
        
        Q_tot = torch.empty(0, device=device)
        K_tot = torch.empty(0, device=device)
        V_tot = torch.empty(0, device=device)
        for i in range(BAG):
            instance = x[:, i]
            h_n = self.transformer(instance)
            Q_n = self.qW(h_n)
            K_n = self.kW(h_n)
            V_n = self.vW(h_n)
            Q_tot = torch.cat([Q_tot, Q_n.unsqueeze(1)], dim=1)
            K_tot = torch.cat([K_tot, K_n.unsqueeze(1)], dim=1)
            V_tot = torch.cat([V_tot, V_n.unsqueeze(1)], dim=1)
        
        h_n_attn_out, _ = self.attn(Q_tot.mean(1), K_tot.mean(1), V_tot.mean(1))
        h_final = self.fc(h_n_attn_out[-1])
        return h_final
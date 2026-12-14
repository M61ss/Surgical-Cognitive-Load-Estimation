import torch
import torch.nn as nn


device = 'cuda' if torch.cuda.is_available() else 'cpu'


def average_forward(self, x):
    BCH, BAG, *_ = x.shape

    h_n_tot = torch.empty(0, device=device)
    for i in range(BAG):
        instance = x[:, i]
        h_n = self.encoder(instance)
        h_n_tot = torch.cat([h_n_tot, h_n.unsqueeze(1)], dim=1)
    h_n_tot = torch.sum(h_n_tot, dim=1) / BAG
    h_final = self.fc(h_n_tot)
    return h_final 


def attentive_forward(self, x):
    BCH, BAG, *_ = x.shape
            
    Q_tot = torch.empty(0, device=device)
    K_tot = torch.empty(0, device=device)
    V_tot = torch.empty(0, device=device)
    for i in range(BAG):
        instance = x[:, i]
        h_n = self.encoder(instance)
        Q_n = self.qW(h_n)
        K_n = self.kW(h_n)
        V_n = self.vW(h_n)
        Q_tot = torch.cat([Q_tot, Q_n.unsqueeze(1)], dim=1)
        K_tot = torch.cat([K_tot, K_n.unsqueeze(1)], dim=1)
        V_tot = torch.cat([V_tot, V_n.unsqueeze(1)], dim=1)
    
    h_n_attn_out, _ = self.attn(Q_tot.mean(1), K_tot.mean(1), V_tot.mean(1))
    h_final = self.fc(h_n_attn_out)
    return h_final


forward_functions = {
    'average': average_forward,
    'attentive': attentive_forward,
}


class MIL(nn.Module):
    def __init__(self, encoder: nn.Module, embed_dim=128, out_dim=1, mode='attentive'):
        super().__init__()
        self.encoder = encoder
        self.qW = nn.Linear(embed_dim, embed_dim)
        self.kW = nn.Linear(embed_dim, embed_dim)
        self.vW = nn.Linear(embed_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, 2, batch_first=True)
        self.fc = nn.Linear(embed_dim, out_dim)
        self.mode = mode

    def forward(self, x):
        return forward_functions[self.mode](self, x)
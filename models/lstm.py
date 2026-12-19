import torch
import torch.nn as nn


device = 'cuda' if torch.cuda.is_available() else 'cpu'


class LightLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, out_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        return h_n[-1]

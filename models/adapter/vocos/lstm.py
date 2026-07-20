import torch
import torch.nn as nn



class LSTMBlock(nn.Module):
    def __init__(self, dim, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(dim, dim, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(dim*2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        
        h, _ = self.lstm(x)
        h = self.proj(h)
        h = self.norm(h)
        
        x = x + h
        return x
    

class Transpose(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)

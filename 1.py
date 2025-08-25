import numpy as np 

class Linear:
    def __init__(self, dim1, dim2):
        self.w = np.random.randn(dim1, dim2) * 0.01 
        self.b = np.zeros((1, dim2))

    def fw(self, x):
        self.x = x 
        return x @ self.w + self.b 
    def bw(self, g):
        self.dw = self.x.T @ g / g.shape[0]
        self.db = np.mean(g, axis=0, keepdims=True)
        return g @ self.w.T 
    def update(self, lr):
        self.w -= lr * self.dw 
        self.b -= lr * self.db 
    
class ReLU:
    def fw(self, x):
        self.x = x 
        return np.maximum(0, x)
    def bw(self, g):
        return g * (self.x > 0)
    
class MLP:
    def __init__(self, dim1, hdim, dim2):
        self.fc1 = Linear(dim1, hdim)
        self.relu = ReLU()
        self.fc2 = Linear(hdim, dim2)
    def fw(self, x):
        return self.fc2.fw(self.relu.fw(self.fc1.fw(x)))
    def bw(self, g):
        return self.fc1.bw(self.relu.bw(self.fc2.bw(g)))
    
    def update(self, lr):
        self.fc1.update(lr)
        self.fc2.update(lr)

def mse(pre, gt):
    loss = np.mean((pre - gt) ** 2)
    g = 2 * (pre - gt) / gt.size 
    return loss, g 

x = np.random.randn(32, 10)
gt = x @ np.random.randn(10, 1) + 0.1 * np.random.randn(32, 1)

model = MLP(10, 20, 1)
for i in range(1000):
    pre = model.fw(x)
    loss, g = mse(pre, gt)
    model.bw(g)
    model.update(lr=0.01)
    print(i, loss )


def bce(pre, gt):
    pre = np.clip(pre, -500, 500)
    pre = 1/(1+np.exp(-pre)) 
    pre = np.clip(pre, 1e-7, 1-1e-7)
    loss = -np.mean(gt*np.log(pre) + (1-gt)*np.log(1-pre))
    g = (pre - gt) / gt.shape[0]
    return loss, g

x = np.random.randn(32, 10)
gt = np.random.randint(0, 2, (32, 1))  
model = MLP(10, 20, 1)
for i in range(1000):
    pre = model.fw(x)
    loss, g = bce(pre, gt)
    model.bw(g)
    model.update(lr=0.01)
    print(i, loss)









import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SwiGLU(nn.Module):
    def __init__(self, dim, hdim=None):
        super().__init__()
        if hdim is None:
            hdim = int(dim * 8/3)  # 通常为 4*dim 的 2/3
        self.w = nn.Linear(dim, hdim, bias=False)
        self.v = nn.Linear(dim, hdim, bias=False)
        self.o = nn.Linear(hdim, dim, bias=False)
    
    def forward(self, x):
        gate = F.silu(self.w(x))  # Swish/SiLU activation
        val = self.v(x)
        return self.o(gate * val)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + 1e-8)
        return x / rms * self.scale

# 全局函数版本的rms_norm（如果需要）
def rms_norm(x, eps=1e-8):
    rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + eps)
    return x / rms

class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.mean((x - mean).pow(2), dim=-1, keepdim=True)
        std = torch.sqrt(var + 1e-8)
        return (x - mean) / std * self.scale + self.bias

class MHSA(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = rms_norm(q)  # 使用全局函数
        k = rms_norm(k)  # 使用全局函数

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.out(out)

class FFN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.attn = MHSA(dim, n_heads)
        self.ffn = FFN(dim)
        self.norm1 = RMSNorm(dim)  # 使用类版本
        self.norm2 = RMSNorm(dim)  # 使用类版本
        self.drop = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), mask))  # 使用RMSNorm类
        x = x + self.drop(self.ffn(self.norm2(x)))         # 使用RMSNorm类
        return x

# 测试
b, n, c = 2, 10, 128
x = torch.randn(b, n, c)
model = Block(c, n_heads=8)
output = model(x)
print(output.shape)  # torch.Size([2, 10, 128])





import torch 

def get_1d_freqs_cis(dim, pos, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2) / dim))
    freqs = torch.outer(pos, freqs)
    cos = freqs.cos().repeat(1, 2).float()
    sin = freqs.sin().repeat(1, 2).float()
    return cos, sin 

def get_freqs_cis(axes_dim, pos):
    cos_o, sin_o = zip(*[get_1d_freqs_cis(dim, pos[:, i]) for i, dim in enumerate(axes_dim)])
    cos_o = torch.cat(cos_o, -1)
    sin_o = torch.cat(sin_o, -1)
    return cos_o, sin_o

def apply_rope(x, cos, sin):
    cos = cos[None, None]
    sin = sin[None, None]
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    out = x.float() * cos + x_rotated * sin 
    return out 

bs, seq_len, n_heads  = 2, 8, 8
axes_dim = [16,16,16]
hidden_dim = sum(axes_dim)
pos = torch.arange(0, seq_len).unsqueeze(1).repeat(1, len(axes_dim))
print(pos)
cos, sin = get_freqs_cis(axes_dim, pos)
x = torch.randn(bs, n_heads, seq_len, hidden_dim)
x_out = apply_rope(x, cos, sin)
print(x_out.shape)

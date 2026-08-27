import torch
from torch import nn
from torch.nn import functional as F


class EfficientAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.to_qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.reprojection = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x.shape: (B, N, E)
        y.shape: (B, N, E)
        """
        B, L, E = x.shape
        qkv = self.to_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        k = k.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = v.view(B, L, self.num_heads, self.head_dim).permute(0, 2, 3, 1)

        # Independent softmax along feature/spatial dims
        q = F.softmax(q, dim=-2)  # Softmax over channels (d_k)
        k = F.softmax(k, dim=-1)  # Softmax over spatial positions (L)

        # Compute key-context
        context = k @ v.transpose(-2, -1)  # (B, h, d_k, d_v)
        # Apply query to context
        y = q.transpose(-2, -1) @ context  # (B, h, L, d_v)

        y = y.transpose(1, 2).reshape(
            B, L, E
        )  # (B, h, L, d_v) -> (B, L, h, d_v) -> (B, L, E)
        y = self.reprojection(y)
        y = x + y  # Residual connection like in the paper

        return y

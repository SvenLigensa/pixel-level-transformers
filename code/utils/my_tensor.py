import torch


def bnc2bchw(x: torch.Tensor):
    """Transform shape from (B, N, C) to (B, C, H, W)"""
    assert x.ndim == 3
    B, N, C = x.shape
    H = int(N**0.5)
    assert H**2 == N, f"Not square image. Cannot reshape."
    return x.transpose(1, 2).contiguous().reshape(B, C, H, H)
    # Equivalent to: permute(0, 2, 1).reshape(B, C, H, W)
    # Equivalent to: x.reshape(B, H, W, C).permute(0, 3, 1, 2)


def bnc2bhwc(x: torch.Tensor):
    """Transform shape from (B, N, C) to (B, H, W, C)"""
    assert x.ndim == 3
    B, N, C = x.shape
    H = int(N**0.5)
    assert H**2 == N, f"Not square image. Cannot reshape."
    return x.reshape(B, H, H, C)


def bchw2bnc(x: torch.Tensor):
    """Transform shape from (B, C, H, W) to (B, N, C)"""
    assert x.ndim == 4
    return x.flatten(2).transpose(1, 2)


def bhwc2bnc(x: torch.Tensor):
    """Transform shape from (B, C, H, W) to (B, N, C)"""
    assert x.ndim == 4
    B, H, W, C = x.shape
    return x.reshape(B, H * W, C)


if __name__ == "__main__":
    # Quick unit test
    x = torch.empty(3, 256, 12)
    print(f"Shape: {tuple(x.shape)}")
    x1 = bnc2bchw(x)
    print(f"Shape: {tuple(x1.shape)}")
    x2 = bchw2bnc(x1)
    print(f"Shape: {tuple(x2.shape)}")
    assert x.shape == x2.shape, "Test failed"

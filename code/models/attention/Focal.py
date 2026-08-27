import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_

from code.utils.my_tensor import bhwc2bnc, bnc2bhwc
from code.utils.window import window_partition


def compute_relative_position_index(q_window_size: int, k_window_size: int):
    """
    Compute relative position indices between query and key tokens.

    This creates a mapping that allows the model to learn position-dependent
    attention biases based on the relative distance between tokens.

    Args:
        q_window_size: Size of query window
        k_window_size: Size of key window

    Returns:
        Tensor of shape (q_window_size², k_window_size²) containing relative
        position indices
    """
    # Create coordinate grids for query tokens
    coords_h_q = torch.arange(q_window_size)
    coords_w_q = torch.arange(q_window_size)
    coords_q = torch.stack(torch.meshgrid([coords_h_q, coords_w_q]))

    # Create coordinate grids for key tokens
    coords_h_k = torch.arange(k_window_size)
    coords_w_k = torch.arange(k_window_size)
    coords_k = torch.stack(torch.meshgrid([coords_h_k, coords_w_k]))

    # Flatten spatial dimensions: (2, window_size, window_size) -> (2, window_size²)
    coords_flatten_q = torch.flatten(coords_q, 1)
    coords_flatten_k = torch.flatten(coords_k, 1)

    # Compute relative coordinates between all query-key pairs
    relative_coords = (
        coords_flatten_q[:, :, None] - coords_flatten_k[:, None, :]
    )  # Shape: (2, q_tokens, k_tokens)

    relative_coords = relative_coords.permute(1, 2, 0).contiguous()

    # Shift to start from 0 and convert 2D relative positions to 1D indices
    relative_coords[:, :, 0] += k_window_size - 1
    relative_coords[:, :, 1] += k_window_size - 1
    relative_coords[:, :, 0] *= (q_window_size + k_window_size) - 1

    return relative_coords.sum(-1)


class FocalAttention(nn.Module):
    """
    Focal Self-Attention mechanism that attends to multi-granularity contexts.

    Instead of just attending to tokens within a local window (like standard
    window attention), focal attention creates a pyramid of representations at
    different scales and attends to all of them. This provides both local fine-
    grained details and global coarse-grained context.

    The attention operates at multiple "focal levels":
    - Level 0: Fine-grained - tokens in the current window and immediate surroundings
    - Level 1+: Coarse-grained - pooled representations of increasingly larger regions

    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        window_size: Size of the local attention window
        expand_size: How much to expand beyond window borders at finest level
        focal_window: Size of the region to attend to at coarser levels
        focal_level: Number of hierarchical levels (1 = local only)
        qkv_bias: Whether to add learnable bias to Q, K, V projections
        dropout: Dropout rate for attention weights
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        expand_size: int,
        focal_window: int,
        focal_level: int,
        qkv_bias: bool,
        dropout: float,
    ):
        super().__init__()

        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.expand_size = expand_size
        self.focal_level = focal_level
        self.focal_window = focal_window

        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # Core projection layers
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

        # Initialize position bias components
        self._init_local_position_bias()

        if self.expand_size > 0 and focal_level > 0:
            self._init_expanded_position_bias()

        if focal_level > 1:
            self._init_hierarchical_components()

    def _init_local_position_bias(self):
        """Initialize relative position bias for tokens within the same window."""
        # Learnable bias table for all possible relative positions
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.window_size - 1) ** 2, self.num_heads)
        )

        # Precompute which bias to use for each query-key pair
        coords = torch.stack(
            torch.meshgrid(
                [torch.arange(self.window_size), torch.arange(self.window_size)]
            )
        )
        coords_flatten = coords.flatten(1)

        # Compute relative positions
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()

        # Convert 2D relative positions to 1D indices
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1

        self.register_buffer("relative_position_index", relative_coords.sum(-1))

    def _init_expanded_position_bias(self):
        """
        Initialize position bias for attending to surrounding regions.

        When expand_size > 0, we attend not just to tokens in the current
        window but also to tokens in the immediate surroundings (by rolling
        the feature map in 4 directions).
        """
        # Calculate how many surrounding tokens we'll attend to
        self.window_size_of_key = (
            self.window_size**2
            if self.expand_size == 0
            else (
                4 * self.window_size**2 - 4 * (self.window_size - self.expand_size) ** 2
            )
        )

        # Learnable bias for window-to-surroundings attention
        self.relative_position_bias_table_to_neighbors = nn.Parameter(
            torch.zeros(
                1,
                self.num_heads,
                self.window_size**2,
                self.window_size_of_key,
            )
        )
        trunc_normal_(self.relative_position_bias_table_to_neighbors, std=0.02)

        # Create masks to identify valid surrounding tokens (exclude current window)
        mask_tl = torch.ones(self.window_size, self.window_size)
        mask_tl[: -self.expand_size, : -self.expand_size] = 0

        mask_tr = torch.ones(self.window_size, self.window_size)
        mask_tr[: -self.expand_size, self.expand_size :] = 0

        mask_bl = torch.ones(self.window_size, self.window_size)
        mask_bl[self.expand_size :, : -self.expand_size] = 0

        mask_br = torch.ones(self.window_size, self.window_size)
        mask_br[self.expand_size :, self.expand_size :] = 0

        mask_rolled = torch.stack((mask_tl, mask_tr, mask_bl, mask_br), 0).flatten(0)

        self.register_buffer("valid_ind_rolled", mask_rolled.nonzero().view(-1))

    def _init_hierarchical_components(self):
        """
        Initialize components for multi-scale hierarchical attention.

        For focal_level > 1, we create pooled representations at multiple
        scales and attend to all of them simultaneously.
        """
        self.relative_position_bias_table_to_windows = nn.ParameterList()
        self.unfolds = nn.ModuleList()

        # For each coarser level in the hierarchy
        for level in range(self.focal_level - 1):
            stride = 2**level
            kernel_size = 2 * (self.focal_window // 2) + 2**level + (2**level - 1)

            # Unfold operation extracts patches at this scale
            self.unfolds.append(
                nn.Unfold(
                    kernel_size=(kernel_size, kernel_size),
                    stride=stride,
                    padding=kernel_size // 2,
                )
            )

            # Learnable position bias for this hierarchical level
            bias_table = nn.Parameter(
                torch.zeros(
                    self.num_heads,
                    (self.window_size + self.focal_window + 2**level - 2)
                    * (self.window_size + self.focal_window + 2**level - 2),
                )
            )
            trunc_normal_(bias_table, std=0.02)
            self.relative_position_bias_table_to_windows.append(bias_table)

            # Precompute relative position indices
            rel_pos_idx = compute_relative_position_index(
                self.window_size, self.focal_window + 2**level - 1
            )
            self.register_buffer(f"relative_position_index_{level}", rel_pos_idx)

            # Mask for valid positions in unfolded patches
            if level > 0:
                mask = torch.zeros(kernel_size, kernel_size)
                mask[(2**level) - 1 :, (2**level) - 1 :] = 1
                self.register_buffer(
                    f"valid_ind_unfold_{level}", mask.flatten(0).nonzero().view(-1)
                )

        # Pooling layers to aggregate windows at each scale
        self.pool_layers = nn.ModuleList()
        for level in range(self.focal_level - 1):
            window_size_glo = math.floor(self.window_size / (2**level))
            layer = nn.Linear(window_size_glo**2, 1)
            # Initialize as average pooling
            layer.weight.data.fill_(1.0 / (window_size_glo**2))
            layer.bias.data.zero_()
            self.pool_layers.append(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply focal attention to input features.
        """
        # Convert from sequence format to spatial format
        x = bnc2bhwc(x)
        B, H, W, C = x.shape

        # Pad to ensure dimensions are divisible by window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = x.shape[1], x.shape[2]

        # Build multi-scale feature pyramid
        x_pyramid = self._build_feature_pyramid(x, H_pad, W_pad)

        # Apply focal attention across all scales
        attn_output = self._apply_focal_attention(x_pyramid)

        # Reshape back to spatial format and remove padding
        x = self._reconstruct_spatial(attn_output, B, H_pad, W_pad, H, W, C)

        # Convert back to sequence format
        return bhwc2bnc(x)

    def _build_feature_pyramid(
        self, x: torch.Tensor, H_pad: int, W_pad: int
    ) -> List[torch.Tensor]:
        """Create multi-scale representations by progressively pooling features."""
        pyramid = [x]
        if self.focal_level <= 1:
            return pyramid

        # Create coarser representations for each hierarchical level
        for level in range(self.focal_level - 1):
            pooled_features = self._create_pooled_level(x, level, H_pad, W_pad)
            pyramid.append(pooled_features)
        return pyramid

    def _create_pooled_level(
        self, x: torch.Tensor, level: int, H_pad: int, W_pad: int
    ) -> torch.Tensor:
        """Create pooled representation at a specific hierarchical level."""
        window_size_glo = math.floor(self.window_size / (2**level))
        pooled_h = math.ceil(H_pad / self.window_size) * (2**level)
        pooled_w = math.ceil(W_pad / self.window_size) * (2**level)
        H_pool = pooled_h * window_size_glo
        W_pool = pooled_w * window_size_glo

        # Adjust size to match required pooling dimensions
        x_level = F.pad(x, (0, 0, 0, max(0, W_pool - W_pad), 0, max(0, H_pool - H_pad)))
        x_level = x_level[:, :H_pool, :W_pool, :]

        # Reshape into windows and pool
        B, H, W, C = x_level.shape
        nWh, nWw = H // window_size_glo, W // window_size_glo

        x_windows = (
            x_level.reshape(B, nWh, window_size_glo, nWw, window_size_glo, C)
            .permute(0, 1, 3, 5, 2, 4)
            .reshape(B, nWh, nWw, C, window_size_glo * window_size_glo)
        )
        pooled = self.pool_layers[level](x_windows).flatten(-2)
        return pooled

    def _apply_focal_attention(self, x_pyramid: List[torch.Tensor]) -> torch.Tensor:
        """Apply attention mechanism across all scales in the pyramid."""
        # Prepare queries, keys, and values at finest scale
        q, k, v = self._prepare_qkv(x_pyramid[0])

        # Partition into windows
        q_windows, k_windows, v_windows = self._partition_into_windows(q, k, v)

        # Expand keys and values to include surroundings
        k_expanded, v_expanded = self._expand_kv_with_surroundings(
            k, v, k_windows, v_windows
        )

        # Add keys and values from coarser scales
        k_all, v_all, masks = self._add_hierarchical_kv(
            x_pyramid, k_expanded, v_expanded
        )

        # Compute attention with position biases
        attn_output = self._compute_attention(
            q_windows, k_all, v_all, k_expanded.shape[2], masks
        )

        return attn_output

    def _prepare_qkv(self, x: torch.Tensor):
        """Project input to queries, keys, and values."""
        B, nH, nW, C = x.shape
        qkv = self.qkv(x).reshape(B, nH, nW, 3, C).permute(3, 0, 1, 2, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]
        return q, k, v

    def _partition_into_windows(self, q, k, v):
        """Partition feature maps into non-overlapping windows."""
        result = tuple(
            window_partition(t, self.window_size)
            .view(
                -1,
                self.window_size**2,
                self.num_heads,
                self.dim // self.num_heads,
            )
            .transpose(1, 2)
            for t in (q, k, v)
        )
        return result

    def _expand_kv_with_surroundings(self, k, v, k_windows, v_windows):
        """Expand keys and values to include surrounding regions."""
        if self.expand_size == 0 or self.focal_level == 0:
            return k_windows, v_windows

        # Roll in 4 directions to capture surroundings
        shifts = [
            (-self.expand_size, -self.expand_size),  # top-left
            (-self.expand_size, self.expand_size),  # top-right
            (self.expand_size, -self.expand_size),  # bottom-left
            (self.expand_size, self.expand_size),  # bottom-right
        ]

        rolled_kv_windows = []
        for i, shift in enumerate(shifts):
            k_rolled = torch.roll(k, shifts=shift, dims=(1, 2))
            v_rolled = torch.roll(v, shifts=shift, dims=(1, 2))

            k_rolled_windows = window_partition(k_rolled, self.window_size).view(
                -1,
                self.window_size**2,
                self.num_heads,
                self.dim // self.num_heads,
            )
            v_rolled_windows = window_partition(v_rolled, self.window_size).view(
                -1,
                self.window_size**2,
                self.num_heads,
                self.dim // self.num_heads,
            )

            rolled_kv_windows.append((k_rolled_windows, v_rolled_windows))

        # Concatenate all rolled versions
        k_rolled_all = torch.cat([kv[0] for kv in rolled_kv_windows], dim=1).transpose(
            1, 2
        )
        v_rolled_all = torch.cat([kv[1] for kv in rolled_kv_windows], dim=1).transpose(
            1, 2
        )

        # Mask out tokens that are in the current window
        k_rolled_all = k_rolled_all[:, :, self.valid_ind_rolled]
        v_rolled_all = v_rolled_all[:, :, self.valid_ind_rolled]

        # Combine window tokens with surrounding tokens
        k_expanded = torch.cat((k_windows, k_rolled_all), dim=2)
        v_expanded = torch.cat((v_windows, v_rolled_all), dim=2)

        return k_expanded, v_expanded

    def _add_hierarchical_kv(self, x_pyramid: List[torch.Tensor], k_base, v_base):
        """Add keys and values from coarser hierarchical levels."""
        if self.focal_level <= 1:
            return k_base, v_base, [None] * self.focal_level

        k_pooled_list = []
        v_pooled_list = []
        masks = [None] * len(x_pyramid)

        for level in range(self.focal_level - 1):
            k_pool, v_pool, mask = self._extract_pooled_kv(x_pyramid[level + 1], level)
            k_pooled_list.append(k_pool)
            v_pooled_list.append(v_pool)
            masks[level + 1] = mask

        k_all = torch.cat([k_base] + k_pooled_list, dim=2)
        v_all = torch.cat([v_base] + v_pooled_list, dim=2)

        return k_all, v_all, masks

    def _extract_pooled_kv(self, x_pooled: torch.Tensor, level: int):
        """Extract keys and values from a pooled representation."""
        B, nWh, nWw, C = x_pooled.shape
        # Generate attention mask for valid positions
        mask = self._generate_pooling_mask(nWh, nWw, level)

        # Project to Q, K, V
        qkv_pooled = (
            self.qkv(x_pooled)
            .reshape(B, nWh, nWw, 3, C)
            .permute(3, 0, 4, 1, 2)
            .contiguous()
        )
        k_pooled, v_pooled = qkv_pooled[1], qkv_pooled[2]

        # Unfold to extract patches
        k_pooled = self._unfold_and_reshape(k_pooled, level)
        v_pooled = self._unfold_and_reshape(v_pooled, level)

        # Filter to valid positions
        if level > 0:
            valid_ind = getattr(self, f"valid_ind_unfold_{level}")
            k_pooled = k_pooled[:, :, valid_ind]
            v_pooled = v_pooled[:, :, valid_ind]

        return k_pooled, v_pooled, mask

    def _generate_pooling_mask(self, nWh: int, nWw: int, level: int):
        """
        Generate attention mask for pooled windows.

        The mask prevents attention to invalid (padded) positions.
        """
        mask = torch.ones(nWh, nWw, device=self.qkv.weight.device)

        # Unfold the mask using the same operation as features
        unfolded_mask = (
            self.unfolds[level](mask.unsqueeze(0).unsqueeze(1))
            .view(
                1,
                1,
                self.unfolds[level].kernel_size[0],
                self.unfolds[level].kernel_size[1],
                -1,
            )
            .permute(0, 4, 2, 3, 1)
            .contiguous()
            .view(nWh * nWw // (2**level) // (2**level), -1, 1)
        )

        # Filter to valid positions
        if level > 0:
            valid_ind = getattr(self, f"valid_ind_unfold_{level}")
            unfolded_mask = unfolded_mask[:, valid_ind]

        # Convert to attention mask format (0 or -inf)
        mask_flat = unfolded_mask.flatten(1).unsqueeze(0)
        mask_flat = mask_flat.masked_fill(mask_flat == 0, float(-100.0)).masked_fill(
            mask_flat > 0, float(0.0)
        )

        return mask_flat

    def _unfold_and_reshape(self, x: torch.Tensor, level: int):
        """
        Apply unfold operation and reshape for attention.

        Args:
            x: Input tensor (B, C, nWh, nWw)
            level: Hierarchical level

        Returns:
            Reshaped tensor ready for attention
        """
        B, C = x.shape[:2]

        x_unfolded = self.unfolds[level](x).view(
            B,
            C,
            self.unfolds[level].kernel_size[0],
            self.unfolds[level].kernel_size[1],
            -1,
        )

        x_reshaped = (
            x_unfolded.permute(0, 4, 2, 3, 1)
            .contiguous()
            .view(
                -1,
                self.unfolds[level].kernel_size[0] * self.unfolds[level].kernel_size[1],
                self.num_heads,
                C // self.num_heads,
            )
            .transpose(1, 2)
        )

        return x_reshaped

    def _compute_attention(
        self,
        q_windows: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        num_expanded_keys: int,
        masks: List[Optional[torch.Tensor]],
    ):
        """Compute multi-scale focal attention."""

        # Scale queries
        q_windows = q_windows * self.scale

        # Compute attention scores
        attn = q_windows @ k_all.transpose(-2, -1)

        # Add relative position biases
        attn = self._add_position_biases(attn, num_expanded_keys, masks)

        # Apply softmax and dropout
        attn = self.softmax(attn)
        attn = self.dropout(attn)

        # Compute weighted sum of values
        window_area = self.window_size**2
        output = (attn @ v_all).transpose(1, 2).reshape(-1, window_area, self.dim)

        # Final projection
        output = self.proj(output)

        return output

    def _add_position_biases(
        self,
        attn: torch.Tensor,
        num_expanded_keys: int,
        masks: List[Optional[torch.Tensor]],
    ):
        """Add learned relative position biases to attention scores."""
        window_area = self.window_size**2

        # 1. Within-window bias
        rel_pos_bias = (
            self.relative_position_bias_table[self.relative_position_index.view(-1)]
            .view(window_area, window_area, -1)
            .permute(2, 0, 1)
            .contiguous()
        )

        attn[:, :, :window_area, :window_area] += rel_pos_bias.unsqueeze(0)

        # 2. Surrounding regions bias
        if self.expand_size > 0 and self.focal_level > 0:
            attn[
                :, :, :window_area, window_area:num_expanded_keys
            ] += self.relative_position_bias_table_to_neighbors

        # 3. Hierarchical level biases
        if self.focal_level > 1:
            offset = num_expanded_keys

            for level in range(self.focal_level - 1):
                num_keys_at_level = (self.focal_window + 2**level - 1) ** 2

                rel_pos_idx = getattr(self, f"relative_position_index_{level}")
                rel_pos_bias = (
                    self.relative_position_bias_table_to_windows[level][
                        :, rel_pos_idx.view(-1)
                    ]
                    .view(-1, window_area, num_keys_at_level)
                    .unsqueeze(0)
                )

                attn[
                    :, :, :window_area, offset : offset + num_keys_at_level
                ] += rel_pos_bias

                # Add attention mask if present
                if masks[level + 1] is not None:
                    mask = masks[level + 1]
                    mask_expanded = (
                        mask[:, :, None, None, :]
                        .repeat(attn.shape[0] // mask.shape[1], 1, 1, 1, 1)
                        .view(-1, 1, 1, mask.shape[-1])
                    )

                    attn[
                        :, :, :window_area, offset : offset + num_keys_at_level
                    ] += mask_expanded

                offset += num_keys_at_level

        return attn

    def _reconstruct_spatial(
        self,
        attn_output: torch.Tensor,
        B: int,
        H_pad: int,
        W_pad: int,
        H: int,
        W: int,
        C: int,
    ):
        """Reconstruct spatial feature map from windowed attention output."""
        nWh = H_pad // self.window_size
        nWw = W_pad // self.window_size

        x = attn_output.view(B, nWh, nWw, self.window_size, self.window_size, C)

        x = x.permute(0, 1, 3, 2, 4, 5).reshape(
            B, nWh * self.window_size, nWw * self.window_size, C
        )

        # Remove padding
        x_final = x[:, :H, :W]

        return x_final

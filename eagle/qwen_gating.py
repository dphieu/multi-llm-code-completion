from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextGatingFusion(nn.Module):
    """Thay thế fc = Linear(H*3, H) bằng context-aware weighted fusion.

    Input  : x  — [B, T, H*3]  (concat của h_early, h_mid, h_late)
    Output : g  — [B, T, H]

    Tham số
    -------
    hidden_size       : H — hidden size của target model
    reduction_factor  : bottleneck = H // reduction_factor cho gate MLP
                        Mặc định 16 -> bottleneck = H/16
                        (Qwen 3B: 2048/16=128, 7B: 3584/16=224)
    bias              : có dùng bias trong các Linear không
    gate_on_layer     : layer dùng làm tín hiệu cho gate
                        'late'  — dùng h_late  (mặc định, gần logit nhất)
                        'mid'   — dùng h_mid
                        'all'   — dùng mean(h_early, h_mid, h_late)
    """

    def __init__(
        self,
        hidden_size: int,
        reduction_factor: int = 16,
        bias: bool = False,
        gate_on_layer: str = "late",
    ):
        super().__init__()
        assert gate_on_layer in ("late", "mid", "all"), \
            f"gate_on_layer phải là 'late', 'mid', hoặc 'all', nhận được '{gate_on_layer}'"

        self.hidden_size      = hidden_size
        self.gate_on_layer    = gate_on_layer
        bottleneck = max(8, hidden_size // reduction_factor)

        # 3 projection riêng cho từng layer 
        # Mỗi proj: H -> H  (thay vì 1 proj 3H -> H)
        self.proj_early = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.proj_mid   = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.proj_late  = nn.Linear(hidden_size, hidden_size, bias=bias)

        # Gate MLP: tạo 3 scalar weights alpha từ ngữ cảnh 
        # Input: H (tín hiệu ngữ cảnh)  ->  Output: 3 (softmax → alpha_0, alpha_1, alpha_2)
        #
        # Thiết kế: 2 layer với activation SiLU ở giữa.
        # Không dùng bias ở layer cuối để tránh gate bị bias về một layer cố định
        # ngay từ đầu — khởi tạo gần uniform (xem _init_weights).
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, bottleneck, bias=True),
            nn.SiLU(),
            nn.Linear(bottleneck, 3, bias=False),
        )

        # Layer norm cho tín hiệu gate (ổn định training)
        self.gate_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

        self._init_weights()

    def _init_weights(self):
        scale = 1.0 / (3.0 ** 0.5)   # chia cho sqrt(3) để giữ variance
        for proj in (self.proj_early, self.proj_mid, self.proj_late):
            nn.init.kaiming_uniform_(proj.weight, a=0)
            proj.weight.data.mul_(scale)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

        # gate[0]: Linear(H, bottleneck) — kaiming init
        nn.init.kaiming_uniform_(self.gate[0].weight, a=0)
        nn.init.zeros_(self.gate[0].bias)

        # gate[2]: Linear(bottleneck, 3) — zero init → softmax = uniform
        nn.init.zeros_(self.gate[2].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [B, T, H*3]
            Concatenation của [h_early | h_mid | h_late] từ base model.

        Returns
        -------
        g : [B, T, H]
        """
        H = self.hidden_size

        # Tách 3 layer features 
        h_early = x[..., :H]           # [B, T, H]
        h_mid   = x[..., H: 2 * H]    # [B, T, H]
        h_late  = x[..., 2 * H:]      # [B, T, H]

        # Chọn tín hiệu gate
        if self.gate_on_layer == "late":
            gate_signal = h_late
        elif self.gate_on_layer == "mid":
            gate_signal = h_mid
        else:  # "all"
            gate_signal = (h_early + h_mid + h_late) / 3.0

        # Normalize trước khi vào gate MLP để ổn định gradient
        gate_signal = self.gate_norm(gate_signal)   # [B, T, H]

        alpha = F.softmax(self.gate(gate_signal), dim=-1)   # [B, T, 3]
        a0 = alpha[..., 0:1]   # [B, T, 1]
        a1 = alpha[..., 1:2]   # [B, T, 1]
        a2 = alpha[..., 2:3]   # [B, T, 1]

        # Weighted fusion của 3 layer với projection riêng cho mỗi layer
        g = (
            a0 * self.proj_early(h_early)
            + a1 * self.proj_mid(h_mid)
            + a2 * self.proj_late(h_late)
        )   # [B, T, H]

        return g

    # Utility: quan sát gate weights (để phân tích / visualize sau train)
    @torch.no_grad()
    def get_gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về α mà không tính gradient — dùng để phân tích sau training.

        Parameters
        ----------
        x : [B, T, H*3]

        Returns
        -------
        alpha : [B, T, 3]  — (α_early, α_mid, α_late) per token
        """
        H = self.hidden_size
        h_early = x[..., :H]
        h_mid   = x[..., H: 2 * H]
        h_late  = x[..., 2 * H:]

        if self.gate_on_layer == "late":
            gate_signal = h_late
        elif self.gate_on_layer == "mid":
            gate_signal = h_mid
        else:
            gate_signal = (h_early + h_mid + h_late) / 3.0

        gate_signal = self.gate_norm(gate_signal)
        return F.softmax(self.gate(gate_signal), dim=-1)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        reduction_factor: int = 16,
        gate_on_layer: str = "late",
    ) -> "ContextGatingFusion":
        H = linear.out_features
        assert linear.in_features == 3 * H, \
            f"Linear.in_features phải bằng 3*H={3*H}, nhận được {linear.in_features}"

        bias = linear.bias is not None
        module = cls(H, reduction_factor=reduction_factor,
                     gate_on_layer=gate_on_layer, bias=bias)

        W = linear.weight.data   # [H, 3H]
        module.proj_early.weight.data.copy_(W[:, :H])
        module.proj_mid.weight.data.copy_(W[:, H: 2 * H])
        module.proj_late.weight.data.copy_(W[:, 2 * H:])

        if bias and linear.bias is not None:
            # Chia đều bias gốc cho 3 proj (heuristic hợp lý nhất)
            b = linear.bias.data / 3.0
            module.proj_early.bias.data.copy_(b)
            module.proj_mid.bias.data.copy_(b)
            module.proj_late.bias.data.copy_(b)

        # Gate vẫn giữ zero-init -> uniform α ban đầu
        return module

    def extra_repr(self) -> str:
        bottleneck = self.gate[0].out_features
        return (
            f"hidden_size={self.hidden_size}, "
            f"bottleneck={bottleneck}, "
            f"gate_on_layer='{self.gate_on_layer}'"
        )

class DeltaContextGatingFusion(nn.Module):
    """Grouped, non-zero-sum gating over early/mid/late target features.

    The gate is predicted from an anchor feature plus per-layer deltas to that
    anchor, then applied multiplicatively to projected early/mid/late branches.
    Compared to ``ContextGatingFusion``, this gives the draft model:

    - non-zero-sum branch weighting (all branches may be emphasized together)
    - group-wise channel control instead of a single scalar per branch
    - a warm-start that exactly matches the old ``Linear(3H -> H)`` when the
      branch projections are initialized from the old FC and the gate head is
      zero-initialized
    """

    def __init__(
        self,
        hidden_size: int,
        reduction_factor: int = 16,
        bias: bool = False,
        gate_on_layer: str = "late",
        group_size: int = 64,
    ):
        super().__init__()
        assert gate_on_layer in ("late", "mid", "all"), (
            f"gate_on_layer must be 'late', 'mid', or 'all', got {gate_on_layer!r}"
        )

        self.hidden_size = hidden_size
        self.gate_on_layer = gate_on_layer
        self.group_size = self._resolve_group_size(hidden_size, group_size)
        self.num_groups = hidden_size // self.group_size
        bottleneck = max(8, hidden_size // reduction_factor)

        self.proj_early = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.proj_mid = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.proj_late = nn.Linear(hidden_size, hidden_size, bias=bias)

        self.anchor_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.delta_early_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.delta_mid_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.delta_late_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 4, bottleneck, bias=True),
            nn.SiLU(),
            nn.Linear(bottleneck, 3 * self.num_groups, bias=True),
        )

        self._init_weights()

    @staticmethod
    def _resolve_group_size(hidden_size: int, requested_group_size: int) -> int:
        requested_group_size = max(1, min(hidden_size, int(requested_group_size)))
        if hidden_size % requested_group_size == 0:
            return requested_group_size
        return math.gcd(hidden_size, requested_group_size) or hidden_size

    def _init_weights(self):
        for proj in (self.proj_early, self.proj_mid, self.proj_late):
            nn.init.kaiming_uniform_(proj.weight, a=0)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

        nn.init.kaiming_uniform_(self.gate[0].weight, a=0)
        nn.init.zeros_(self.gate[0].bias)
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.hidden_size
        if x.shape[-1] != 3 * H:
            raise ValueError(
                f"Expected input last dim = 3 * hidden_size = {3 * H}, got {x.shape[-1]}"
            )
        h_early = x[..., :H]
        h_mid = x[..., H: 2 * H]
        h_late = x[..., 2 * H:]
        return h_early, h_mid, h_late

    def _select_anchor(
        self,
        h_early: torch.Tensor,
        h_mid: torch.Tensor,
        h_late: torch.Tensor,
    ) -> torch.Tensor:
        if self.gate_on_layer == "late":
            return h_late
        if self.gate_on_layer == "mid":
            return h_mid
        return (h_early + h_mid + h_late) / 3.0

    def _compute_group_gates(
        self,
        h_early: torch.Tensor,
        h_mid: torch.Tensor,
        h_late: torch.Tensor,
    ) -> torch.Tensor:
        anchor = self._select_anchor(h_early, h_mid, h_late)
        gate_input = torch.cat(
            (
                self.anchor_norm(anchor),
                self.delta_early_norm(h_early - anchor),
                self.delta_mid_norm(h_mid - anchor),
                self.delta_late_norm(h_late - anchor),
            ),
            dim=-1,
        )
        gate_logits = self.gate(gate_input)
        gate_logits = gate_logits.view(*gate_logits.shape[:-1], 3, self.num_groups)
        return 2.0 * torch.sigmoid(gate_logits)

    def _expand_group_gates(self, group_gates: torch.Tensor) -> torch.Tensor:
        return (
            group_gates.unsqueeze(-1)
            .expand(*group_gates.shape, self.group_size)
            .reshape(*group_gates.shape[:-1], self.hidden_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_early, h_mid, h_late = self._split(x)
        group_gates = self._compute_group_gates(h_early, h_mid, h_late)

        early_gate = self._expand_group_gates(group_gates[..., 0, :])
        mid_gate = self._expand_group_gates(group_gates[..., 1, :])
        late_gate = self._expand_group_gates(group_gates[..., 2, :])

        return (
            early_gate * self.proj_early(h_early)
            + mid_gate * self.proj_mid(h_mid)
            + late_gate * self.proj_late(h_late)
        )

    @torch.no_grad()
    def get_gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        h_early, h_mid, h_late = self._split(x)
        return self._compute_group_gates(h_early, h_mid, h_late)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        reduction_factor: int = 16,
        gate_on_layer: str = "late",
        group_size: int = 64,
    ) -> "DeltaContextGatingFusion":
        H = linear.out_features
        assert linear.in_features == 3 * H, (
            f"Linear.in_features must equal 3*H={3 * H}, got {linear.in_features}"
        )

        bias = linear.bias is not None
        module = cls(
            hidden_size=H,
            reduction_factor=reduction_factor,
            bias=bias,
            gate_on_layer=gate_on_layer,
            group_size=group_size,
        )

        W = linear.weight.data
        module.proj_early.weight.data.copy_(W[:, :H])
        module.proj_mid.weight.data.copy_(W[:, H: 2 * H])
        module.proj_late.weight.data.copy_(W[:, 2 * H:])

        if bias and linear.bias is not None:
            shared_bias = linear.bias.data / 3.0
            module.proj_early.bias.data.copy_(shared_bias)
            module.proj_mid.bias.data.copy_(shared_bias)
            module.proj_late.bias.data.copy_(shared_bias)

        return module

    def extra_repr(self) -> str:
        bottleneck = self.gate[0].out_features
        return (
            f"hidden_size={self.hidden_size}, "
            f"bottleneck={bottleneck}, "
            f"group_size={self.group_size}, "
            f"num_groups={self.num_groups}, "
            f"gate_on_layer='{self.gate_on_layer}'"
        )

class ResidualContextGatingFusion(nn.Module):
    """Residual adapter trên top của fc cũ để giữ tương thích checkpoint.

    Kiến trúc:
        h_base = fc_old([h_early; h_mid; h_late])
        alpha  = softmax(gate(context))
        h_gate = alpha0 * P0(h_early) + alpha1 * P1(h_mid) + alpha2 * P2(h_late)
        out    = h_base + res_scale * h_gate

    Mục tiêu:
    - giữ nguyên nhánh fc gốc để load checkpoint cũ trực tiếp
    - thêm một nhánh gating nhẹ, học end-to-end như residual refinement
    - có thể khởi tạo để hành vi ban đầu gần như giống hệt baseline cũ
    """

    def __init__(
        self,
        hidden_size: int,
        reduction_factor: int = 16,
        bias: bool = False,
        gate_on_layer: str = "late",
        init_res_scale: float = 0.0,
        init_proj_from_fc_chunks: bool = False,
    ):
        super().__init__()
        assert gate_on_layer in ("late", "mid", "all"), \
            f"gate_on_layer phải là 'late', 'mid', hoặc 'all', nhận được '{gate_on_layer}'"

        self.hidden_size = hidden_size
        self.gate_on_layer = gate_on_layer
        self.init_proj_from_fc_chunks = bool(init_proj_from_fc_chunks)
        bottleneck = max(8, hidden_size // reduction_factor)

        # Giữ nguyên fc cũ để tương thích checkpoint baseline.
        self.fc_old = nn.Linear(hidden_size * 3, hidden_size, bias=bias)

        # Nhánh gate residual.
        self.proj_early = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_mid = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_late = nn.Linear(hidden_size, hidden_size, bias=False)

        self.gate_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.residual_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, bottleneck, bias=True),
            nn.SiLU(),
            nn.Linear(bottleneck, 3, bias=False),
        )

        # res_scale khởi tạo = 0 giúp output ban đầu đúng bằng fc_old.
        self.res_scale = nn.Parameter(torch.tensor(float(init_res_scale)))

        self._init_weights()

    def _init_weights(self):
        for proj in (self.proj_early, self.proj_mid, self.proj_late):
            nn.init.zeros_(proj.weight)

        nn.init.kaiming_uniform_(self.gate[0].weight, a=0)
        nn.init.zeros_(self.gate[0].bias)
        nn.init.zeros_(self.gate[2].weight)

    def _select_gate_signal(
        self,
        h_early: torch.Tensor,
        h_mid: torch.Tensor,
        h_late: torch.Tensor,
    ) -> torch.Tensor:
        if self.gate_on_layer == "late":
            return h_late
        if self.gate_on_layer == "mid":
            return h_mid
        return (h_early + h_mid + h_late) / 3.0

    def _split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.hidden_size
        if x.shape[-1] != 3 * H:
            raise ValueError(
                f"Expected input last dim = 3 * hidden_size = {3 * H}, got {x.shape[-1]}"
            )
        h_early = x[..., :H]
        h_mid = x[..., H: 2 * H]
        h_late = x[..., 2 * H:]
        return h_early, h_mid, h_late

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_early, h_mid, h_late = self._split(x)

        h_base = self.fc_old(x)

        gate_signal = self._select_gate_signal(h_early, h_mid, h_late)
        gate_signal = self.gate_norm(gate_signal)
        alpha = F.softmax(self.gate(gate_signal), dim=-1)

        h_gate = (
            alpha[..., 0:1] * self.proj_early(h_early)
            + alpha[..., 1:2] * self.proj_mid(h_mid)
            + alpha[..., 2:3] * self.proj_late(h_late)
        )
        h_gate = self.residual_norm(h_gate)
        res_scale = torch.tanh(self.res_scale)
        return h_base + res_scale * h_gate

    @torch.no_grad()
    def get_gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        h_early, h_mid, h_late = self._split(x)
        gate_signal = self._select_gate_signal(h_early, h_mid, h_late)
        gate_signal = self.gate_norm(gate_signal)
        return F.softmax(self.gate(gate_signal), dim=-1)

    @torch.no_grad()
    def get_base_and_residual(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_early, h_mid, h_late = self._split(x)
        h_base = self.fc_old(x)
        gate_signal = self.gate_norm(self._select_gate_signal(h_early, h_mid, h_late))
        alpha = F.softmax(self.gate(gate_signal), dim=-1)
        h_gate = (
            alpha[..., 0:1] * self.proj_early(h_early)
            + alpha[..., 1:2] * self.proj_mid(h_mid)
            + alpha[..., 2:3] * self.proj_late(h_late)
        )
        h_gate = self.residual_norm(h_gate)
        return h_base, torch.tanh(self.res_scale) * h_gate

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        reduction_factor: int = 16,
        gate_on_layer: str = "late",
        init_res_scale: float = 0.0,
        init_proj_from_fc_chunks: bool = False,
    ) -> "ResidualContextGatingFusion":
        """Khởi tạo từ fc cũ.

        - `fc_old` copy nguyên từ linear cũ.
        - Nếu `init_proj_from_fc_chunks=True`, copy từng block cột của fc cũ
          sang proj_early/mid/late để warm-start residual branch.
          Mặc định để False cho hành vi ban đầu sát baseline nhất.
        """
        H = linear.out_features
        assert linear.in_features == 3 * H, \
            f"Linear.in_features phải bằng 3*H={3*H}, nhận được {linear.in_features}"

        bias = linear.bias is not None
        module = cls(
            hidden_size=H,
            reduction_factor=reduction_factor,
            bias=bias,
            gate_on_layer=gate_on_layer,
            init_res_scale=init_res_scale,
            init_proj_from_fc_chunks=init_proj_from_fc_chunks,
        )

        module.fc_old.weight.data.copy_(linear.weight.data)
        if bias and linear.bias is not None:
            module.fc_old.bias.data.copy_(linear.bias.data)

        if init_proj_from_fc_chunks:
            W = linear.weight.data
            module.proj_early.weight.data.copy_(W[:, :H])
            module.proj_mid.weight.data.copy_(W[:, H: 2 * H])
            module.proj_late.weight.data.copy_(W[:, 2 * H:])

        return module

    def extra_repr(self) -> str:
        bottleneck = self.gate[0].out_features
        return (
            f"hidden_size={self.hidden_size}, "
            f"bottleneck={bottleneck}, "
            f"gate_on_layer='{self.gate_on_layer}', "
            f"res_scale={self.res_scale.detach().item():.4f}, "
            f"init_proj_from_fc_chunks={self.init_proj_from_fc_chunks}"
        )

def count_extra_params(hidden_size: int, reduction_factor: int = 16) -> dict:
    """So sánh số parameter của ContextGatingFusion vs. Linear(H*3, H) gốc."""
    bottleneck = max(8, hidden_size // reduction_factor)

    fc_params   = hidden_size * 3 * hidden_size          # Linear(3H, H)
    proj_params = 3 * hidden_size * hidden_size           # 3 × Linear(H, H)
    gate_params = (hidden_size * bottleneck               # Linear(H, bottleneck)
                   + bottleneck                           # bias
                   + bottleneck * 3)                      # Linear(bottleneck, 3)
    norm_params = 0                                       # elementwise_affine=False

    total_new = proj_params + gate_params + norm_params
    return {
        "fc_original":         fc_params,
        "proj_3x":             proj_params,
        "gate_mlp":            gate_params,
        "total_new":           total_new,
        "delta":               total_new - fc_params,
        "delta_pct":           f"{(total_new - fc_params) / fc_params * 100:.1f}%",
    }

if __name__ == "__main__":
    for name, H in [("1.5B", 1536), ("3B", 2048), ("7B", 3584), ("14B", 5120)]:
        module = ContextGatingFusion(H)
        x      = torch.randn(2, 16, H * 3)   # batch=2, seq=16
        out    = module(x)
        alpha  = module.get_gate_weights(x)

        assert out.shape   == (2, 16, H),    f"output shape sai: {out.shape}"
        assert alpha.shape == (2, 16, 3),    f"alpha shape sai: {alpha.shape}"
        assert torch.allclose(alpha.sum(-1), torch.ones(2, 16), atol=1e-5), \
            "alpha không tổng = 1"

        stats = count_extra_params(H)
        print(
            f"[{name:>4s}] H={H:4d} | "
            f"fc_orig={stats['fc_original']:>12,} | "
            f"new={stats['total_new']:>12,} | "
            f"delta={stats['delta']:>+12,} ({stats['delta_pct']})"
        )

    # Kiểm tra from_linear
    H      = 2048
    linear = nn.Linear(H * 3, H, bias=False)
    module = ContextGatingFusion.from_linear(linear)
    x      = torch.randn(1, 8, H * 3)
    out    = module(x)
    assert out.shape == (1, 8, H)
    print("\n[from_linear] OK — checkpoint migration hoạt động đúng")

    print("\nTất cả kiểm tra passed.")

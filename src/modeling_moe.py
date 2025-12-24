from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def mean_pool(hidden: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    # hidden: [B, L, H]; spans: [B, 2]
    B, L, H = hidden.size()
    starts = spans[:, 0].clamp(min=0, max=L - 1)
    ends = spans[:, 1].clamp(min=0, max=L - 1)
    reps = []
    for i in range(B):
        s = int(starts[i].item())
        e = int(ends[i].item())
        if e < s:
            reps.append(hidden[i, 0:1, :].mean(dim=0))
        else:
            reps.append(hidden[i, s : e + 1, :].mean(dim=0))
    return torch.stack(reps, dim=0)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        if hidden is None:
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(dropout))
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim), nn.GELU(), nn.Dropout(dropout)
            )

    def forward(self, x):
        return self.net(x)


class ExpertFFN(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.1):
        super().__init__()
        self.wi = nn.Linear(hidden_size, intermediate_size)
        self.wo = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.wo(self.dropout(F.gelu(self.wi(x))))


class TwoStageMoEFFN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        pair_top_m: int = 4,
        d_pair: Optional[int] = None,
        routing_mode: str = "hard_topm",  # hard_topm | soft_mask | gumbel_topm | soft_in_S
        router_use_token_only: bool = False,
        router_temperature: float = 1.0,
        pair_temperature: float = 1.0,
        gate_dropout: float = 0.0,
        use_directional_router: bool = False,
        ):
        super().__init__()
        self.H = hidden_size
        self.M = intermediate_size
        self.E = num_experts
        self.top_k = top_k
        self.pair_top_m = pair_top_m
        self.router_temperature = router_temperature
        self.pair_temperature = pair_temperature
        self.routing_mode = routing_mode
        self.router_use_token_only = router_use_token_only
        self.use_directional_router = use_directional_router
        self.d_pair = d_pair if d_pair is not None else hidden_size
        # Experts
        self.experts = nn.ModuleList([ExpertFFN(hidden_size, intermediate_size) for _ in range(num_experts)])
        # Pair embedding MLP and router(s)
        self.pair_mlp = MLP(in_dim=4 * hidden_size, out_dim=self.d_pair)
        self.pair_router = nn.Linear(self.d_pair + (1 if use_directional_router else 0), num_experts)
        # Token router sees token + pair (unless ablation)
        token_in = hidden_size if router_use_token_only else (hidden_size + self.d_pair)
        self.token_router = nn.Linear(token_in, num_experts)
        self.gate_dropout = nn.Dropout(gate_dropout) if gate_dropout > 0 else nn.Identity()
        # Warm-start preference knobs (can be set externally)
        self.prefer_expert_id: Optional[int] = 0
        self.prefer_expert_bias: float = 0.0  # >0 to favor prefer_expert_id at init

    def compute_pair_gates(self, p: torch.Tensor, direction_flag: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # p: [B, d_pair]; optional direction flag in {0,1}
        if direction_flag is not None and self.use_directional_router:
            p_in = torch.cat([p, direction_flag.unsqueeze(-1).float()], dim=-1)
        else:
            p_in = p
        logits = self.pair_router(p_in)
        # Optional bias towards a preferred expert for warm-start
        if self.prefer_expert_id is not None and self.prefer_expert_bias != 0.0:
            logits = logits.clone()
            logits[:, int(self.prefer_expert_id)] = logits[:, int(self.prefer_expert_id)] + self.prefer_expert_bias
        if self.routing_mode == "gumbel_topm" and self.training:
            gumbel = -torch.empty_like(logits).exponential_().log()
            logits = logits + gumbel
        g_pair = F.softmax(logits / self.pair_temperature, dim=-1)
        topm = torch.topk(g_pair, k=min(self.pair_top_m, self.E), dim=-1)
        return g_pair, topm.indices  # [B,E], [B,m]

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B,L,H]
        e1_spans: torch.Tensor,       # [B,2]
        e2_spans: torch.Tensor,       # [B,2]
        direction_flag: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        B, L, H = hidden_states.size()
        # Compute entity pair embeddings from current hidden states
        e1 = mean_pool(hidden_states, e1_spans)
        e2 = mean_pool(hidden_states, e2_spans)
        p_raw = torch.cat([e1, e2, e1 * e2, e1 - e2], dim=-1)  # [B,4H]
        p = self.pair_mlp(p_raw)  # [B,d_pair]

        # Stage-1: Pair routing
        g_pair, S_idx = self.compute_pair_gates(p, direction_flag)

        # For logging active experts (Stage-1)
        with torch.no_grad():
            active_experts = torch.unique(S_idx.reshape(-1)).numel() if self.routing_mode != "soft_mask" else self.E

        # Stage-2: Token routing within S
        outputs = []
        token_assign_counts = torch.zeros(B, self.E, device=hidden_states.device)
        for b in range(B):
            hs = hidden_states[b]  # [L,H]
            if self.router_use_token_only:
                router_in = hs
            else:
                router_in = torch.cat([hs, p[b].unsqueeze(0).expand(L, -1)], dim=-1)
            token_logits = self.token_router(router_in)  # [L,E]
            # Optional warm-start bias towards the preferred expert
            if self.prefer_expert_id is not None and self.prefer_expert_bias != 0.0:
                token_logits = token_logits.clone()
                token_logits[:, int(self.prefer_expert_id)] = token_logits[:, int(self.prefer_expert_id)] + self.prefer_expert_bias
            if self.routing_mode == "gumbel_topm" and self.training:
                gumbel = -torch.empty_like(token_logits).exponential_().log()
                token_logits = token_logits + gumbel

            if self.routing_mode == "soft_mask":
                # All experts, but scaled by g_pair[b]
                gates = F.softmax(token_logits / self.router_temperature, dim=-1) * g_pair[b].unsqueeze(0)
                gates = self.gate_dropout(gates)
                # Compute all experts then weighted sum
                expert_outs = [self.experts[e](hs) for e in range(self.E)]  # list of [L,H]
                expert_outs = torch.stack(expert_outs, dim=1)  # [L,E,H]
                moe_out = torch.einsum("le,leh->lh", gates, expert_outs)
                top1 = gates.argmax(dim=-1)
                token_assign_counts[b].scatter_add_(0, top1, torch.ones_like(top1, dtype=torch.float))
                outputs.append(moe_out)
            elif self.routing_mode == "soft_in_S":
                # Soft mixture but only within the selected set S; weights modulated by pair gates
                S = S_idx[b]  # [m]
                mask = torch.full((self.E,), float("-inf"), device=hidden_states.device)
                mask[S] = 0.0
                masked_logits = token_logits + mask
                gates = F.softmax(masked_logits / self.router_temperature, dim=-1)
                if S.numel() > 0:
                    g_pair_S = g_pair[b, S].unsqueeze(0)  # [1,m]
                    gates_S = gates[:, S] * g_pair_S  # [L,m]
                    # Renormalize over S
                    denom = gates_S.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    gates_S = gates_S / denom
                    # Compute only experts in S
                    expert_outs_S = {int(e.item()): self.experts[int(e.item())](hs) for e in S}
                    moe_out = torch.zeros_like(hs)
                    # Weighted sum over all S
                    for i in range(L):
                        for j in range(S.size(0)):
                            e_global = int(S[j].item())
                            moe_out[i] += gates_S[i, j] * expert_outs_S[e_global][i]
                    top1_global = S[gates_S.argmax(dim=-1)]
                    token_assign_counts[b].scatter_add_(0, top1_global, torch.ones_like(top1_global, dtype=torch.float))
                else:
                    moe_out = hs
                outputs.append(moe_out)
            else:
                # Hard top-m: only experts in S_idx[b]
                S = S_idx[b]  # [m]
                mask = torch.full((self.E,), float("-inf"), device=hidden_states.device)
                mask[S] = 0.0
                masked_logits = token_logits + mask
                gates = F.softmax(masked_logits / self.router_temperature, dim=-1)
                # Select top-k inside S
                topk_vals, topk_idx = torch.topk(gates[:, S], k=min(self.top_k, S.numel()), dim=-1)
                # Compute expert outputs only for S experts
                expert_outs_S = {int(e.item()): self.experts[int(e.item())](hs) for e in S}
                # Weighted sum over selected experts per token
                moe_out = torch.zeros_like(hs)
                for i in range(L):
                    for j in range(topk_idx.size(1)):
                        e_local = topk_idx[i, j]
                        e_global = int(S[e_local].item())
                        moe_out[i] += topk_vals[i, j] * expert_outs_S[e_global][i]
                top1_global = S[topk_idx.argmax(dim=-1)] if topk_idx.numel() > 0 else S
                token_assign_counts[b].scatter_add_(0, top1_global, torch.ones_like(top1_global, dtype=torch.float))
                outputs.append(moe_out)

        moe_out = torch.stack(outputs, dim=0)  # [B,L,H]

        # Aux losses
        info: Dict[str, torch.Tensor] = {}
        # Pair-load balance: encourage uniform expert selection across batch
        if self.routing_mode == "soft_mask":
            usage_pair = g_pair.mean(dim=0)  # [E]
        else:
            sel_mask = torch.zeros_like(g_pair)
            sel_mask.scatter_(1, S_idx, 1.0)
            usage_pair = sel_mask.mean(dim=0)  # [E]
        target = torch.full_like(usage_pair, 1.0 / self.E)
        aux_pair = F.mse_loss(usage_pair, target)
        info["aux_pair"] = aux_pair

        # Token-load balance: based on token top-1 assignment distribution
        total_tokens = token_assign_counts.sum(dim=1).clamp(min=1.0)  # [B]
        token_usage = (token_assign_counts / total_tokens.unsqueeze(-1)).mean(dim=0)  # [E]
        aux_token = F.mse_loss(token_usage, target)
        info["aux_token"] = aux_token
        info["active_experts"] = torch.tensor(float(active_experts), device=hidden_states.device)
        info["g_pair"] = g_pair.detach()
        info["S_idx"] = S_idx.detach()
        info["token_usage"] = token_usage.detach()

        return moe_out, info

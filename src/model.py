from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel, AutoConfig, AutoModel

from .modeling_moe import TwoStageMoEFFN, mean_pool, MLP


class BertLayerWithMoE(nn.Module):
    def __init__(self, base_layer: nn.Module, moe_ffn: TwoStageMoEFFN):
        super().__init__()
        self.attention = base_layer.attention
        # Reuse dropout and LayerNorm from original FFN output module
        self.dropout = base_layer.output.dropout
        self.layernorm = base_layer.output.LayerNorm
        self.moe_ffn = moe_ffn

    def forward(self, hidden_states, attention_mask=None, head_mask=None, output_attentions=False, e1_spans=None, e2_spans=None, direction_flag=None, return_trace=False):
        self_outputs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
        )
        attention_output = self_outputs[0]
        moe_out, info = self.moe_ffn(attention_output, e1_spans, e2_spans, direction_flag=direction_flag, return_trace=return_trace)
        layer_output = self.layernorm(attention_output + self.dropout(moe_out))
        if output_attentions:
            return (layer_output, self_outputs[1]), info
        else:
            return (layer_output,), info


class EntityPairMoEForRE(nn.Module):
    def __init__(
        self,
        model_name_or_path: str = "allenai/scibert_scivocab_uncased",
        num_labels: int = 2,
        disable_moe: bool = False,
        moe_layers: int = 2,
        num_experts: int = 8,
        top_k: int = 2,
        pair_top_m: int = 4,
        d_pair: Optional[int] = None,
        routing_mode: str = "hard_topm",
        router_use_token_only: bool = False,
        router_temperature: float = 1.0,
        pair_temperature: float = 1.0,
        gate_dropout: float = 0.0,
        use_directional_router: bool = False,
        use_pair_in_classifier: bool = True,
        random_init_encoder: bool = False,
        moe_warm_start: bool = False,
        moe_warm_start_bias: float = 0.0,
    ):
        super().__init__()
        self.disable_moe = disable_moe
        self.use_pair_in_classifier = use_pair_in_classifier
        self.use_directional_router = use_directional_router
        self.moe_layers = moe_layers

        if random_init_encoder:
            cfg = BertConfig(hidden_size=128, num_hidden_layers=4, intermediate_size=512, num_attention_heads=4)
            self.encoder = BertModel(cfg)
        else:
            try:
                self.encoder = AutoModel.from_pretrained(model_name_or_path)
            except Exception:
                # Fallback to random init if pretrained cannot be loaded
                cfg = BertConfig(hidden_size=128, num_hidden_layers=4, intermediate_size=512, num_attention_heads=4)
                self.encoder = BertModel(cfg)

        self.config = self.encoder.config
        H = self.config.hidden_size
        self.cls_dropout = nn.Dropout(0.1)

        # Build MoE layers wrappers if enabled
        self.moe_wrappers = nn.ModuleList()
        if not self.disable_moe and self.moe_layers > 0:
            assert hasattr(self.encoder, "encoder"), "Only BERT-like encoders supported."
            layers = self.encoder.encoder.layer
            total_layers = len(layers)
            selected = list(range(max(0, total_layers - moe_layers), total_layers))
            for li in selected:
                base = layers[li]
                moe = TwoStageMoEFFN(
                    hidden_size=H,
                    intermediate_size=self.config.intermediate_size,
                    num_experts=num_experts,
                    top_k=top_k,
                    pair_top_m=pair_top_m,
                    d_pair=d_pair,
                    routing_mode=routing_mode,
                    router_use_token_only=router_use_token_only,
                    router_temperature=router_temperature,
                    pair_temperature=pair_temperature,
                    gate_dropout=gate_dropout,
                    use_directional_router=use_directional_router,
                )
                # Warm-start: copy base FFN into expert 0 and bias routers to favor it initially
                if moe_warm_start:
                    try:
                        wi = base.intermediate.dense
                        wo = base.output.dense
                        with torch.no_grad():
                            moe.experts[0].wi.weight.copy_(wi.weight)
                            moe.experts[0].wi.bias.copy_(wi.bias)
                            moe.experts[0].wo.weight.copy_(wo.weight)
                            moe.experts[0].wo.bias.copy_(wo.bias)
                    except Exception:
                        pass
                if moe_warm_start_bias != 0.0:
                    moe.prefer_expert_id = 0
                    moe.prefer_expert_bias = float(moe_warm_start_bias)
                self.moe_wrappers.append(BertLayerWithMoE(base, moe))
            self.prefix_layers = nn.ModuleList([layers[i] for i in range(0, max(0, total_layers - moe_layers))])
        else:
            # No MoE path: use full encoder directly
            self.prefix_layers = None

        # Pair projection for classifier
        self.pair_mlp_for_cls = MLP(in_dim=4 * H, out_dim=H)
        clf_in = H + (H if use_pair_in_classifier else 0)
        self.classifier = nn.Sequential(nn.Linear(clf_in, H), nn.GELU(), nn.Dropout(0.1), nn.Linear(H, num_labels))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        e1_spans: torch.Tensor,
        e2_spans: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        direction_flag: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Dict:
        # Embedding resize should be handled outside when tokenizer is extended
        if self.disable_moe or self.moe_layers == 0:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            sequence_output = outputs.last_hidden_state
        else:
            # Manual forward to inject MoE in last N layers
            embedding_output = self.encoder.embeddings(input_ids=input_ids)
            hidden_states = embedding_output
            head_mask = [None] * self.encoder.config.num_hidden_layers
            # Build extended attention mask as in HF BERT
            extended_attention_mask = self.encoder.get_extended_attention_mask(attention_mask, input_ids.shape, input_ids.device)
            # Run prefix layers
            for layer_module, mask in zip(self.prefix_layers, head_mask[: len(self.prefix_layers)]):
                layer_outputs = layer_module(hidden_states, extended_attention_mask, mask)
                hidden_states = layer_outputs[0]
            # Run MoE layers with entity spans
            aux_pair_total = 0.0
            aux_token_total = 0.0
            active_experts_log = []
            g_pair_cache = None
            token_usage_cache = None
            for moe_layer, mask in zip(self.moe_wrappers, head_mask[len(self.prefix_layers) :]):
                layer_outputs, info = moe_layer(
                    hidden_states,
                    attention_mask=extended_attention_mask,
                    head_mask=mask,
                    output_attentions=False,
                    e1_spans=e1_spans,
                    e2_spans=e2_spans,
                    direction_flag=direction_flag,
                    return_trace=return_trace,
                )
                hidden_states = layer_outputs[0]
                aux_pair_total = aux_pair_total + info["aux_pair"]
                aux_token_total = aux_token_total + info["aux_token"]
                active_experts_log.append(info["active_experts"]) 
                if return_trace and g_pair_cache is None:
                    g_pair_cache = info.get("g_pair")
                    token_usage_cache = info.get("token_usage")
            sequence_output = hidden_states

        # Classification
        cls = sequence_output[:, 0]
        # Build pair rep for classifier from final hidden
        e1 = mean_pool(sequence_output, e1_spans)
        e2 = mean_pool(sequence_output, e2_spans)
        p_raw = torch.cat([e1, e2, e1 * e2, e1 - e2], dim=-1)
        p = self.pair_mlp_for_cls(p_raw)
        if self.use_pair_in_classifier:
            logits = self.classifier(torch.cat([cls, p], dim=-1))
        else:
            logits = self.classifier(cls)

        loss = None
        extras: Dict[str, torch.Tensor] = {}
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            if not self.disable_moe and self.moe_layers > 0:
                extras["aux_pair"] = aux_pair_total
                extras["aux_token"] = aux_token_total
                extras["active_experts"] = torch.stack(active_experts_log).mean() if len(active_experts_log) > 0 else torch.tensor(0.0)

        out = {"logits": logits, "loss": loss}
        out.update(extras)
        if return_trace:
            out["trace"] = {
                "g_pair": g_pair_cache,
                "token_usage": token_usage_cache,
            }
        return out

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import dgl
import dgl.function as fn
from dgl.ops import edge_softmax
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEncoder(nn.Module):
    """Relative sinusoidal time encoding for temporal awareness."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        # learnable scaling to adapt to dataset specific time ranges
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        device = delta_t.device
        freq = torch.exp(
            torch.arange(half_dim, device=device, dtype=torch.float32)
            * -(math.log(10000.0) / max(1, half_dim - 1))
        )
        angles = delta_t.unsqueeze(-1) * freq * self.scale
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        enc = torch.cat([sin, cos], dim=-1)
        if self.dim % 2 == 1:
            pad = torch.zeros(enc.size(0), 1, device=device)
            enc = torch.cat([enc, pad], dim=-1)
        return enc


class FuzzyRelationAwareGAT(nn.Module):
    """Fuzzy relation-aware attention used in the local encoder (Sec. 4.2.1)."""

    def __init__(self, hidden_dim: int, rel_dim: int, dropout: float = 0.1, residual: bool = True):
        super().__init__()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rel_proj = nn.Linear(rel_dim, hidden_dim)
        self.msg_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.residual = residual

    def forward(
        self,
        g: dgl.DGLGraph,
        entity_emb: torch.Tensor,
        rel_emb: torch.Tensor,
    ) -> torch.Tensor:
        with g.local_scope():
            g.ndata["h"] = entity_emb
            # relation embedding for each edge type (already duplicated for inverse edges)
            edge_rel = g.edata["type"].long()
            rel_feat = self.rel_proj(rel_emb[edge_rel])
            g.edata["rel_feat"] = rel_feat

            src_h = g.srcdata["h"]
            dst_h = g.dstdata["h"]

            q = self.query_proj(dst_h)
            k = self.key_proj(src_h) + rel_feat
            attn_logits = self.leaky_relu(torch.sum(q * k, dim=-1, keepdim=True))

            # fuzzy modulation with membership degree
            if "membership" in g.edata:
                membership = g.edata["membership"].unsqueeze(-1)
                attn_logits = attn_logits + torch.log(membership + 1e-8)

            attn = edge_softmax(g, attn_logits)
            attn = self.dropout(attn)
            g.edata["attn"] = attn

            msg = self.msg_proj(torch.cat([src_h, rel_feat], dim=-1))
            g.edata["msg"] = msg
            g.update_all(fn.u_mul_e("msg", "attn", "m"), fn.sum("m", "agg"))

            agg = g.ndata["agg"]
            out = self.out_proj(torch.cat([agg, entity_emb], dim=-1))
            if self.residual:
                out = out + entity_emb
            return F.rrelu(out)


class FuzzyRelationInteraction(nn.Module):
    """Fuzzy relation structure modeling (Sec. 4.2.2)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.interaction_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        g: dgl.DGLGraph,
        entity_emb: torch.Tensor,
        rel_emb: torch.Tensor,
        queries: torch.Tensor,
    ) -> torch.Tensor:
        if g is None:
            return torch.zeros((queries.size(0), entity_emb.size(1)), device=entity_emb.device)
        # queries: [B, 4] (h, r, t, time)
        device = entity_emb.device
        results = []
        edge_rel = g.edata["type"].long()
        membership = g.edata.get("membership", None)
        for h, r, _, _ in queries.tolist():
            # gather edges touching the target entity
            in_eid = g.in_edges(h, form="eid")
            out_eid = g.out_edges(h, form="eid")
            eids = torch.cat([in_eid, out_eid], dim=0)
            if eids.numel() == 0:
                results.append(torch.zeros(entity_emb.size(1), device=device))
                continue
            src, dst = g.find_edges(eids)
            rel_idx = edge_rel[eids] % rel_emb.size(0)
            rel_feat = rel_emb[rel_idx]
            # interaction uses src-rel-dst order
            interaction = self.interaction_mlp(
                torch.cat([entity_emb[src], rel_feat, entity_emb[dst]], dim=-1)
            )
            if membership is not None:
                mu = membership[eids].unsqueeze(-1)
                interaction = interaction * mu
            q_rel = rel_emb[r]
            attn_logits = torch.sum(interaction * q_rel, dim=-1)
            attn = torch.softmax(attn_logits, dim=0)
            rel_repr = torch.sum(interaction * attn.unsqueeze(-1), dim=0)
            results.append(rel_repr)
        return torch.stack(results, dim=0)


class LocalFuzzyInformationEncoder(nn.Module):
    """Implements Sec. 4.2 local fuzzy encoder with temporal smoothing."""

    def __init__(self, hidden_dim: int, num_rels: int, dropout: float = 0.1, layer_norm: bool = False):
        super().__init__()
        self.entity_encoder = FuzzyRelationAwareGAT(hidden_dim, hidden_dim, dropout=dropout)
        self.relation_encoder = FuzzyRelationInteraction(hidden_dim, dropout=dropout)
        self.temporal_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.rel_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if layer_norm else None

    def forward(
        self,
        history_graphs: List[dgl.DGLGraph],
        entity_emb: torch.Tensor,
        rel_emb: torch.Tensor,
        queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # run entity encoder across history
        h_state = None
        for g in history_graphs:
            local_h = self.entity_encoder(g, entity_emb, rel_emb)
            h_state = local_h if h_state is None else self.temporal_gru(local_h, h_state)
        if h_state is None:
            # no history, return zeros
            h_state = torch.zeros_like(entity_emb)
        entity_repr = h_state[queries[:, 0]]
        rel_repr = self.relation_encoder(history_graphs[-1] if history_graphs else None, entity_emb, rel_emb, queries) if history_graphs else torch.zeros_like(entity_repr)
        fused_local = self.rel_proj(torch.cat([entity_repr, rel_repr], dim=-1))
        if self.layer_norm is not None:
            fused_local = self.layer_norm(fused_local)
        return fused_local, rel_repr


class DualFuzzyAttention(nn.Module):
    """Dual fuzzy modulation attention (Sec. 4.3.2)."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.temporal_sigma = nn.Parameter(torch.ones(1))
        self.fact_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        query: torch.Tensor,
        tokens: torch.Tensor,
        rel_time: torch.Tensor,
        fact_mu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # query: [dim], tokens: [N, dim], rel_time/fact_mu: [N]
        if tokens.numel() == 0:
            return torch.zeros_like(query), torch.zeros(1, device=query.device)
        q = self.q_proj(query).view(1, self.num_heads, self.head_dim)
        k = self.k_proj(tokens).view(-1, self.num_heads, self.head_dim)
        v = self.v_proj(tokens).view(-1, self.num_heads, self.head_dim)

        attn_logits = torch.einsum("bhd,nhd->bhn", q, k) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn_logits, dim=-1)
        # temporal fuzzy membership (Gaussian)
        temp_mu = torch.exp(-((rel_time / (self.temporal_sigma.abs() + 1e-6)) ** 2)).unsqueeze(0).unsqueeze(0)
        fact_mu = fact_mu.unsqueeze(0).unsqueeze(0)
        mod = attn * temp_mu * fact_mu
        mod = mod / (mod.sum(dim=-1, keepdim=True) + 1e-9)
        mod = self.dropout(mod)
        context = torch.einsum("bhn,nhd->bhd", mod, v).reshape(1, -1)
        out = self.out_proj(context.squeeze(0))
        return out, mod.mean(dim=1).squeeze(0)


class GlobalFuzzyInformationEncoder(nn.Module):
    """Global encoder with temporal positional encoding and dual fuzzy modulation (Sec. 4.3)."""

    def __init__(self, hidden_dim: int, time_interval: int, layer_norm: bool = False, dropout: float = 0.1):
        super().__init__()
        self.token_proj = nn.Linear(hidden_dim * 3, hidden_dim)
        self.time_encoder = SinusoidalTimeEncoder(hidden_dim)
        self.attn = DualFuzzyAttention(hidden_dim, dropout=dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim) if layer_norm else None
        self.time_interval = time_interval

    def build_tokens(
        self,
        history_triples: List[torch.Tensor],
        entity_emb: torch.Tensor,
        rel_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if history_triples is None or len(history_triples) == 0:
            return (
                torch.zeros(0, entity_emb.size(1), device=entity_emb.device),
                torch.zeros(0, device=entity_emb.device),
                torch.zeros(0, device=entity_emb.device),
            )
        device = entity_emb.device
        triples = torch.cat(history_triples, dim=0).to(device)
        h = triples[:, 0].long()
        r = triples[:, 1].long()
        o = triples[:, 2].long()
        t = triples[:, 3].float()
        mu = triples[:, 4] if triples.size(1) > 4 else torch.ones_like(t)
        tok = self.token_proj(torch.cat([entity_emb[h], rel_emb[r], entity_emb[o]], dim=-1))
        return tok, t, mu

    def forward(
        self,
        history_triples: List[torch.Tensor],
        entity_emb: torch.Tensor,
        rel_emb: torch.Tensor,
        queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens, times, mu = self.build_tokens(history_triples, entity_emb, rel_emb)
        if tokens.numel() == 0:
            zeros = torch.zeros((queries.size(0), entity_emb.size(1)), device=entity_emb.device)
            return zeros, mu
        results = []
        for idx in range(queries.size(0)):
            q_time = queries[idx, 3].float()
            rel_time = (q_time - times) / max(1.0, self.time_interval)
            rel_time = rel_time.clamp(min=0.0)
            q_rel = rel_emb[queries[idx, 1].long()]
            time_enc = self.time_encoder(rel_time)
            token_with_time = tokens + time_enc  # temporal positional encoding
            global_vec, _ = self.attn(q_rel, token_with_time, rel_time, mu)
            if self.layer_norm is not None:
                global_vec = self.layer_norm(global_vec)
            results.append(global_vec)
        return torch.stack(results, dim=0), mu


class DualGateInference(nn.Module):
    """Inference fusion module (Sec. 4.4)."""

    def __init__(self, hidden_dim: int, layer_norm: bool = False):
        super().__init__()
        self.local_gate = nn.Linear(hidden_dim * 3, hidden_dim)
        self.global_gate = nn.Linear(hidden_dim * 3, hidden_dim)
        self.residual = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if layer_norm else None

    def forward(
        self,
        local_repr: torch.Tensor,
        global_repr: torch.Tensor,
        query_rel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        concat = torch.cat([local_repr, global_repr, query_rel], dim=-1)
        gate_l = torch.sigmoid(self.local_gate(concat))
        gate_g = torch.sigmoid(self.global_gate(concat))
        fused = gate_l * local_repr + gate_g * global_repr
        fused = fused + self.residual(query_rel)
        if self.layer_norm is not None:
            fused = self.layer_norm(fused)
        return fused, gate_l, gate_g


def build_history_index(history_triples: List[torch.Tensor]) -> Dict[Tuple[int, int], List[Tuple[int, float, float]]]:
    """Index (subject, relation) -> list of (object, time, membership)."""
    index: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = defaultdict(list)
    for snap in history_triples:
        for h, r, o, t, *rest in snap.tolist():
            mu = rest[0] if len(rest) else 1.0
            index[(int(h), int(r))].append((int(o), float(t), float(mu)))
    return index


def candidate_fuzzy_credibility(
    index: Dict[Tuple[int, int], List[Tuple[int, float, float]]],
    subject: int,
    relation: int,
    query_time: float,
    num_entities: int,
    decay: float = 5.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute candidate-specific fuzzy credibility scores for (s,r,?)."""
    scores = torch.zeros(num_entities, device=device)
    counts = torch.zeros(num_entities, device=device)
    entries = index.get((subject, relation), [])
    for obj, t, mu in entries:
        if t > query_time:
            continue
        delta = max(0.0, query_time - t)
        decay_w = math.exp(-delta / max(decay, 1e-4))
        scores[obj] += mu * decay_w
        counts[obj] += 1.0
    denom = counts + 1e-8
    return scores / denom

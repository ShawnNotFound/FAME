"""Question-driven soft-MoE router.

FAME's router takes only the question text as input. A frozen Llama-3.2-3B-Instruct encodes it,
the last non-pad token is pooled, and a trainable head maps that to five expert weights, with a
learned per-question concentration acting as an inverse temperature.

The same class also carries the routing rules of the MoE baselines reproduced in the paper.
Every baseline changes exactly one of two things and leaves the rest of the pipeline fixed:

  signal  what the router reads
    text        FAME: the question
    audio       MoWE audio gate: the time-mean of the base audio encoder output
    constant    MoWE constant gate: a learned vector, no input at all

  mix     how the router's scores become expert weights
    conc        FAME: softmax(c(x) * logits/||logits||), c(x) learned per question
    plain       U-SAM TAPM gate: plain softmax over all five experts
    top1_shared PaM: straight-through Top-1 plus an always-on shared component
    token_topk  MoE-Adapter: a Top-2 gate per audio token instead of per question
    most        MoST MAMoE: masked-softmax Top-2 plus an ADDITIVE shared expert
    topp        UniMoE: Top-P (p=0.7) over the experts and a null expert, plus an additive
                shared expert

Two notes on the last two rules:

  * MoST's modality mask is all-ones over an expert bank whose five streams are all audio, so the
    gate reduces to its masked-softmax Top-k with the additive shared path, at alpha = 0.001.
  * MoST and UniMoE add the shared expert (y_routed + E_shared(h)) rather than blending it in
    convexly as `top1_shared` does, so their weights sum to about two. Stage 2 trains the
    projector, which adapts to that scale.

UniMoE's null expert is a sixth gate column, but the head still emits five logits -- the null
logit is a separate scalar head -- so the five-way routing cross-entropy keeps its five classes.
Selecting the null expert spends its share of the mass on a zero tensor, which is the adaptive
computation skipping the method describes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

SIGNALS = ("text", "audio", "constant")
MIXES = ("conc", "plain", "top1_shared", "token_topk", "most", "topp")
TOPK = 2                    # k for the sparse-gate rules
SHARED_W = 0.5              # weight of the always-on shared component in top1_shared
TOPP_P = 0.7                # UniMoE's nucleus threshold
EXPERT_FEATURE_DIM = 1024   # width of one expert token, = projector input_size
DEFAULT_ROUTER_LM = "meta-llama/Llama-3.2-3B-Instruct"


@dataclass
class RouterInputConfig:
    """Which fields of a manifest row are concatenated into the router's input text."""

    include_question: bool = True
    include_options: bool = True

    @classmethod
    def from_dict(cls, config: dict[str, Any] | None) -> "RouterInputConfig":
        config = config or {}
        return cls(
            include_question=bool(config.get("include_question", True)),
            include_options=bool(config.get("include_options", True)),
        )


def build_router_texts(batch: dict[str, Any], input_cfg: RouterInputConfig) -> list[str]:
    texts: list[str] = []
    for idx, question in enumerate(batch["questions"]):
        pieces: list[str] = []
        if input_cfg.include_question:
            pieces.append(f"Question: {question}")
        if input_cfg.include_options:
            options = batch.get("options", [None] * len(batch["questions"]))[idx] or []
            if options:
                lines = "\n".join(f"{chr(ord('A') + j)}. {option}" for j, option in enumerate(options))
                pieces.append(f"Options:\n{lines}")
        texts.append("\n".join(pieces) if pieces else "")
    return texts


def _sparse_renorm(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k, softmax renormalised inside the surviving set, zero elsewhere.

    Gradients reach the k kept logits only, which is what a sparse MoE gate does.
    """
    kept = logits.topk(k, dim=-1).indices
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, kept, True)
    return torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def _nucleus(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Smallest set of experts whose cumulative probability passes p, renormalised inside it.

    The comparison is against the mass strictly *before* each expert, so the largest expert is
    always kept and the selected set is never empty.
    """
    srt, idx = probs.sort(dim=-1, descending=True)
    cum = srt.cumsum(-1) - srt
    keep = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, idx, cum < p)
    sel = probs * keep
    return sel / sel.sum(-1, keepdim=True).clamp_min(1e-9)


class _HeadWithTokenGate(nn.Module):
    """Head for `token_topk`.

    The per-token gate lives inside `head` because every stage saves and reloads the router as
    exactly two blobs (`router_head`, `router_conc`); a third top-level module would train in
    Stage 2 and then silently vanish at the correctness stage and at evaluation.
    """

    def __init__(self, mlp: nn.Module, tok: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp
        self.tok = tok

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _HeadWithNull(nn.Module):
    """Head for `topp`; `null` is the gate column of the parameter-free null expert.

    It is kept out of `mlp` so the five-way taxonomy cross-entropy applied to `mlp`'s output
    keeps five classes. Same packaging reason as `_HeadWithTokenGate`.
    """

    def __init__(self, mlp: nn.Module, null: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp
        self.null = null

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class QuestionRouter(nn.Module):
    def __init__(
        self,
        model_path: str = DEFAULT_ROUTER_LM,
        n_experts: int = 5,
        head_hidden: int = 512,
        signal: str = "text",
        mix: str = "conc",
        audio_dim: int = 4096,
    ) -> None:
        super().__init__()
        if signal not in SIGNALS:
            raise ValueError(f"route signal must be one of {SIGNALS}, got {signal!r}")
        if mix not in MIXES:
            raise ValueError(f"route mix must be one of {MIXES}, got {mix!r}")
        if mix in ("token_topk", "topp") and signal == "constant":
            raise ValueError(f"route mix {mix} needs an encoder-backed signal (text or audio)")
        self.signal, self.mix, self.n_experts = signal, mix, n_experts
        self.tok = None
        self.lm = None
        rep_dim: int | None = None
        if signal == "text":
            from transformers import AutoModel, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model_path)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.lm = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).eval()
            for p in self.lm.parameters():
                p.requires_grad_(False)
            rep_dim = int(self.lm.config.hidden_size)
        elif signal == "audio":
            rep_dim = int(audio_dim)

        if rep_dim is not None:
            mlp = nn.Sequential(nn.LayerNorm(rep_dim), nn.Linear(rep_dim, head_hidden), nn.GELU(),
                                nn.Dropout(0.1), nn.Linear(head_hidden, n_experts))
            if mix == "token_topk":
                self.head = _HeadWithTokenGate(
                    mlp, nn.Sequential(nn.LayerNorm(EXPERT_FEATURE_DIM),
                                       nn.Linear(EXPERT_FEATURE_DIM, n_experts)))
            elif mix == "topp":
                self.head = _HeadWithNull(mlp, nn.Linear(rep_dim, 1))
            else:
                self.head = mlp
            self.conc = nn.Sequential(nn.LayerNorm(rep_dim), nn.Linear(rep_dim, head_hidden // 2),
                                      nn.GELU(), nn.Linear(head_hidden // 2, 1))
        else:
            # the data-independent gate reads nothing, so it is a 5-vector and a temperature
            self.head = nn.ParameterDict({"w": nn.Parameter(torch.zeros(n_experts))})
            self.conc = nn.ParameterDict({"c": nn.Parameter(torch.zeros(1))})

    @torch.no_grad()
    def encode(self, texts: list[str], device: torch.device) -> torch.Tensor:
        reps = []
        for i in range(0, len(texts), 16):
            enc = self.tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                           max_length=128).to(device)
            out = self.lm(**enc).last_hidden_state
            idx = enc["attention_mask"].sum(1) - 1
            reps.append(out[torch.arange(out.size(0)), idx].float())
        return torch.cat(reps, 0)

    def _logits_conc(self, texts, device, audio_summary):
        if self.signal == "text":
            rep = self.encode(texts, device)
        elif self.signal == "audio":
            if audio_summary is None:
                raise ValueError("route signal 'audio' needs the time-mean audio feature; the caller "
                                 "must run the native audio path first and pass audio_summary=")
            rep = audio_summary.to(device).float()
            rep = rep.view(1, -1) if rep.dim() == 1 else rep
        else:
            conc = (F.softplus(self.conc["c"].to(device)) + 0.5).expand(len(texts))
            return self.head["w"].to(device)[None].expand(len(texts), -1), conc, None
        null = self.head.null(rep).squeeze(-1) if self.mix == "topp" else None
        return self.head(rep), F.softplus(self.conc(rep).squeeze(-1)) + 0.5, null

    def _mix_probs(self, logits, conc, null=None):
        if self.mix in ("plain", "token_topk"):
            # for token_topk this per-sample view is used for logging and the aux CE only; the
            # weights that mix the experts come from token_weights()
            return torch.softmax(logits, dim=-1)
        if self.mix == "top1_shared":
            soft = torch.softmax(logits, dim=-1)
            hard = torch.zeros_like(soft).scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
            probs = hard + soft - soft.detach()                        # straight-through Top-1
            return (1 - SHARED_W) * probs + SHARED_W / self.n_experts  # always-on shared
        if self.mix == "most":
            return _sparse_renorm(logits, min(TOPK, self.n_experts)) + 1.0 / self.n_experts
        if self.mix == "topp":
            if null is None:
                raise ValueError("route mix 'topp' needs the null-expert logit")
            allp = torch.softmax(torch.cat([logits, null[:, None]], dim=-1), dim=-1)
            kept = _nucleus(allp, TOPP_P)
            # dropping the null column is what spends its mass: the null expert outputs zeros
            return kept[:, :self.n_experts] + 1.0 / self.n_experts
        direction = logits / (logits.norm(dim=-1, keepdim=True) + 1e-6)
        return torch.softmax(conc[:, None] * direction, dim=-1)

    def token_weights(self, stacked: torch.Tensor, sample_logits: torch.Tensor) -> torch.Tensor:
        """Per-token gate for `token_topk`.

        `stacked` is (B, E, T, D) in encoder expert order; `sample_logits` must be permuted to
        that same order. Returns (B, E, T).
        """
        if self.mix != "token_topk":
            raise ValueError(f"token_weights() is only defined for mix=token_topk, not {self.mix!r}")
        content = stacked.mean(dim=1).float()                              # expert-agnostic
        logits = self.head.tok(content) + sample_logits.float()[:, None, :]  # prompt-aware bias
        return _sparse_renorm(logits, min(TOPK, self.n_experts)).permute(0, 2, 1)

    def forward(self, texts, device, audio_summary=None):
        logits, conc, null = self._logits_conc(texts, device, audio_summary)
        return logits, self._mix_probs(logits, conc, null), conc


def describe(signal: str, mix: str) -> str:
    tag = {"text": "FAME question router",
           "audio": "MoWE audio gate",
           "constant": "MoWE constant gate"}[signal]
    mtag = {"conc": "FAME learned-concentration softmax",
            "plain": "U-SAM soft mixture over all experts",
            "top1_shared": "PaM Top-1 + always-on shared expert",
            "token_topk": f"MoE-Adapter per-token Top-{TOPK} gate",
            "most": f"MoST MAMoE Top-{TOPK} + additive shared expert",
            "topp": f"UniMoE Top-P p={TOPP_P} + null expert + additive shared"}[mix]
    return f"signal={signal} ({tag}) | mix={mix} ({mtag})"

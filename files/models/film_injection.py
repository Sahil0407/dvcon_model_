"""
FiLM Injection Module for YOLOv8n (Nano)
──────────────────────────────────────────
Feature-wise Linear Modulation (FiLM) layers injected into YOLOv8n neck via
PyTorch forward hooks — no ultralytics internals modified.

YOLOv8n Nano channel sizes (width_multiple = 0.25):
    P3 neck output  → model.model[15] → 64  channels
    P4 neck output  → model.model[18] → 128 channels
    P5 neck output  → model.model[21] → 256 channels

Reference:
    FiLM: Visual Reasoning with a General Conditioning Layer
    Perez et al., 2018  https://arxiv.org/abs/1709.07871
"""

import torch
import torch.nn as nn

from configs.task_config import FILM_CONFIG


class FiLMLayer(nn.Module):
    """
    Applies feature-wise affine transform conditioned on task embedding.

        output = gamma(e) * x + beta(e)

    where gamma and beta are MLP projections of the task embedding e.
    """

    def __init__(
        self,
        embed_dim:   int   = 384,
        feature_dim: int   = 64,
        hidden_dim:  int   = 128,
        dropout:     float = 0.1,
    ):
        super().__init__()

        self.gamma_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )
        self._init_weights()

    def _init_weights(self):
        """Init gamma→1, beta→0 so FiLM starts as identity."""
        for layer in [self.gamma_net, self.beta_net]:
            for m in layer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        nn.init.ones_(self.gamma_net[-1].bias)
        nn.init.zeros_(self.gamma_net[-1].weight)
        nn.init.zeros_(self.beta_net[-1].weight)

    def forward(self, x: torch.Tensor, task_emb: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_net(task_emb).unsqueeze(-1).unsqueeze(-1)  # [B,C,1,1]
        beta  = self.beta_net(task_emb).unsqueeze(-1).unsqueeze(-1)   # [B,C,1,1]
        return gamma * x + beta


class FiLMHookManager:
    """
    Registers forward hooks on YOLOv8n neck layers and applies FiLM in-place
    during the forward pass.

    Usage
    -----
        manager = FiLMHookManager(yolo_model)
        manager.register_hooks()
        manager.set_task_embedding(task_emb_batch)  # before each forward
        output = yolo_model(images)
        manager.remove_hooks()
    """

    LAYER_CHANNELS = {int(name.rsplit(".", 1)[-1]): channels
                      for name, channels in FILM_CONFIG["injection_layers"].items()}

    def __init__(self, yolo_model: nn.Module):
        self.yolo_model  = yolo_model
        self._task_emb   = None
        self._hooks      = []
        self.film_layers = nn.ModuleDict()
        self._build_film_layers()

    def _build_film_layers(self):
        hidden_dims = FILM_CONFIG.get("film_hidden_dims", {})
        for layer_idx, ch in self.LAYER_CHANNELS.items():
            self.film_layers[f"layer_{layer_idx}"] = FiLMLayer(
                embed_dim   = FILM_CONFIG["embed_dim"],
                feature_dim = ch,
                hidden_dim  = hidden_dims.get(layer_idx, 128),
                dropout     = FILM_CONFIG.get("dropout", 0.1),
            )

    def film_parameters(self):
        return self.film_layers.parameters()

    def set_task_embedding(self, task_emb: torch.Tensor):
        """Call before each forward. task_emb : [B, embed_dim]."""
        self._task_emb = task_emb

    def _make_hook(self, layer_idx: int):
        film = self.film_layers[f"layer_{layer_idx}"]

        def hook_fn(module, input, output):
            if self._task_emb is None:
                return output
            emb = self._task_emb.to(device=output.device, dtype=output.dtype)
            if emb.shape[0] not in (1, output.shape[0]):
                raise ValueError("Task embedding batch does not match image batch")
            return film(output, emb)

        return hook_fn

    def register_hooks(self):
        if self._hooks:
            raise RuntimeError("FiLM hooks are already registered")
        model_seq = self.yolo_model.model.model
        for layer_idx in self.LAYER_CHANNELS:
            h = model_seq[layer_idx].register_forward_hook(
                self._make_hook(layer_idx))
            self._hooks.append(h)
        print(f"✅ FiLM hooks registered on layers {list(self.LAYER_CHANNELS.keys())}")

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        print("🔴 FiLM hooks removed.")

    def to(self, device):
        self.film_layers = self.film_layers.to(device)
        return self

    def train(self):
        self.film_layers.train()

    def eval(self):
        self.film_layers.eval()

    def state_dict(self):
        return self.film_layers.state_dict()

    def load_state_dict(self, sd):
        self.film_layers.load_state_dict(sd)

    @torch.no_grad()
    def describe(self, embedding):
        """Modulation magnitude per scale; this is not attention or causal importance."""
        result = {}
        for name, layer in self.film_layers.items():
            result[name] = {
                "mean_abs_gamma_minus_one": (layer.gamma_net(embedding) - 1).abs().mean().item(),
                "mean_abs_beta": layer.beta_net(embedding).abs().mean().item(),
            }
        return result

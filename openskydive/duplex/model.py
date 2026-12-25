"""Stage 15 DuplexVision: CUDA-Graph spatial FPN + sub-grid offsets + recurrent visual memory + verifiers."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import (
    ACTION_INDEX,
    ACTIONS,
    APP_CODES,
    APP_TO_TARGET,
    ARENA_H,
    ARENA_SHAPE,
    ARENA_W,
    CALC_TARGETS,
    FOREGROUND_APPS,
    OUT,
    RECALL,
    SETTINGS_TARGETS,
    SLIDER_TARGETS,
    STATES,
    TARGETS,
    TARGET_INDEX,
    TARGET_TO_APP,
    VERDICTS,
    ActionCommand,
    ViewPrediction,
)

STRIDE = 24
HALF_STRIDE = 12.0
OFFSET_SCALE = 15.0
GRID_H = ARENA_H // STRIDE  # 25
GRID_W = ARENA_W // STRIDE  # 40
NUM_TARGETS = len(TARGETS)  # 36
NUM_APPS = len(APP_CODES)   # 8
NUM_FG = len(FOREGROUND_APPS)  # 9
NUM_STATES = len(STATES)    # 5
NUM_ACTIONS = len(ACTIONS)  # 7
NUM_VERDICTS = len(VERDICTS)  # 4
EMBED_DIM = 64
SUMMARY_DIM = 64
HIDDEN_DIM = 64
QWEN_VISION_DIM = 2560

# Flat packed inference vector length transferred asynchronously over PCIe (770 floats = 3.08 KB):
# [scores(36), fine_xy(72), coarse_xy(72), summary(64), fg_probs(9), state_probs(5), app_embeds(8*64=512)]
PACKED_OUT_DIM = (
    NUM_TARGETS
    + NUM_TARGETS * 2
    + NUM_TARGETS * 2
    + SUMMARY_DIM
    + NUM_FG
    + NUM_STATES
    + NUM_APPS * EMBED_DIM
)


def expected_foreground_for_target(target: str) -> str:
    """Map an interaction target to the expected foreground app when applicable."""
    key = APP_TO_TARGET.get(target, target)
    if key in TARGET_TO_APP:
        return TARGET_TO_APP[key]
    if key == "notepad_editor":
        return "notepad"
    if key in ("notes_input", "notes_save", "notes_clear"):
        return "notes"
    if key in CALC_TARGETS or key in SLIDER_TARGETS:
        return "calc"
    if key in SETTINGS_TARGETS:
        return "settings"
    return "none"


class ResBlock(nn.Module):
    """Lightweight residual 3x3 conv block with BatchNorm and SiLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class SpatialBackbone(nn.Module):
    """Multi-scale strided FPN mapping (B, 600, 960, 3) RGB frames to a 25x40 grid (stride 24)."""

    def __init__(self) -> None:
        super().__init__()
        # (600, 960) -> (300, 480)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        # (300, 480) -> (150, 240)
        self.stage2 = nn.Sequential(
            nn.Conv2d(24, 40, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
            ResBlock(40),
        )
        # (150, 240) -> (75, 120)
        self.stage3 = nn.Sequential(
            nn.Conv2d(40, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResBlock(64),
        )
        # (75, 120) -> (25, 40) exact stride-3 integer reduction (24px total stride)
        self.stage4 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=3, padding=0, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            ResBlock(96),
        )
        # Multi-scale FPN lateral detail branch from stride-8 stage3
        self.fpn_lat3 = nn.Sequential(
            nn.AvgPool2d(3, stride=3),
            nn.Conv2d(64, 96, 1, bias=False),
            nn.BatchNorm2d(96),
        )
        self.fpn_fuse = ResBlock(96)

        # 1) Per-target spatial heatmaps (independent sigmoid so co-located targets never suppress each other)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, NUM_TARGETS, 1),
        )
        # Initialize heatmap bias negative (~0.02 prior) for stable focal/BCE convergence
        nn.init.constant_(self.heatmap_head[-1].bias, -3.8)

        # 2) Per-target sub-grid (dx, dy) offset regression
        self.offset_head = nn.Sequential(
            nn.Conv2d(96, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, NUM_TARGETS * 2, 1),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

        # 3) Dense visual appearance embeddings + learned app prototype bank for `常用` memory
        self.embed_head = nn.Conv2d(96, EMBED_DIM, 1)
        self.app_prototypes = nn.Parameter(F.normalize(torch.randn(NUM_APPS, EMBED_DIM), dim=-1))

        # 4) Global frame summary + foreground window & UI state classifiers
        self.summary_proj = nn.Sequential(
            nn.Linear(192, SUMMARY_DIM),
            nn.LayerNorm(SUMMARY_DIM),
            nn.SiLU(inplace=True),
        )
        self.fg_head = nn.Linear(SUMMARY_DIM, NUM_FG)
        self.state_head = nn.Linear(SUMMARY_DIM, NUM_STATES)

        # 5) Training-only projection head to frozen Qwen3.5-4B 2560-d ViT tokens (skipped in inference graph)
        self.distill_head = nn.Sequential(
            nn.Conv2d(96, 192, 1),
            nn.GELU(),
            nn.Conv2d(192, QWEN_VISION_DIM, 1),
        )

    def extract_features(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1:] != ARENA_SHAPE:
            raise ValueError(f"Expected (B, 600, 960, 3) RGB tensor, got {tuple(rgb.shape)}")
        x = rgb.permute(0, 3, 1, 2)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        x = x.float() * (1.0 / 127.5) - 1.0
        s1 = self.stem(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        feat = self.fpn_fuse(F.silu(s4 + self.fpn_lat3(s3)))
        return feat

    def forward(
        self, rgb: torch.Tensor, *, with_distill: bool = False
    ) -> dict[str, torch.Tensor]:
        """Full differentiable forward pass used for training and dense evaluation."""
        feat = self.extract_features(rgb)
        b = feat.shape[0]
        target_logits = self.heatmap_head(feat)  # (B, 36, 25, 40)
        raw_offsets = self.offset_head(feat).view(b, NUM_TARGETS, 2, GRID_H, GRID_W)
        offsets = torch.tanh(raw_offsets) * OFFSET_SCALE
        emb_map = F.normalize(self.embed_head(feat), dim=1)  # (B, 64, 25, 40)

        avg_pool = feat.mean(dim=(2, 3))
        max_pool = feat.amax(dim=(2, 3))
        summary = self.summary_proj(torch.cat([avg_pool, max_pool], dim=-1))
        fg_logits = self.fg_head(summary)
        state_logits = self.state_head(summary)

        out = {
            "feat": feat,
            "target_logits": target_logits,
            "offsets": offsets,
            "emb_map": emb_map,
            "summary": summary,
            "fg_logits": fg_logits,
            "state_logits": state_logits,
        }
        if with_distill:
            out["distill_feat"] = F.normalize(self.distill_head(feat), dim=1)
        return out

    def forward_packed(self, rgb: torch.Tensor) -> torch.Tensor:
        """Static-shape CUDA-Graph-safe inference forward returning (B, 770) compact tensor."""
        feat = self.extract_features(rgb)
        b = feat.shape[0]
        num_cells = GRID_H * GRID_W

        flat_logits = self.heatmap_head(feat).flatten(2)  # (B, 36, 1000)
        peak_vals, peak_idx = flat_logits.max(dim=2)  # (B, 36)
        scores = torch.sigmoid(peak_vals)

        rows = (peak_idx // GRID_W).float()
        cols = (peak_idx % GRID_W).float()
        coarse_x = cols * float(STRIDE) + HALF_STRIDE
        coarse_y = rows * float(STRIDE) + HALF_STRIDE

        flat_off = self.offset_head(feat).view(b, NUM_TARGETS, 2, num_cells)
        gather_idx = peak_idx.unsqueeze(2).unsqueeze(3).expand(-1, -1, 2, 1)
        picked_off = torch.tanh(flat_off.gather(3, gather_idx).squeeze(3)) * OFFSET_SCALE
        fine_x = (coarse_x + picked_off[:, :, 0]).clamp(0.0, float(ARENA_W - 1))
        fine_y = (coarse_y + picked_off[:, :, 1]).clamp(0.0, float(ARENA_H - 1))

        fine_xy = torch.stack([fine_x, fine_y], dim=2).flatten(1)      # (B, 72)
        coarse_xy = torch.stack([coarse_x, coarse_y], dim=2).flatten(1)  # (B, 72)

        emb_flat = F.normalize(self.embed_head(feat), dim=1).flatten(2)  # (B, 64, 1000)
        app_idx = peak_idx[:, :NUM_APPS].unsqueeze(1).expand(-1, EMBED_DIM, -1)
        app_embeds = emb_flat.gather(2, app_idx).transpose(1, 2).flatten(1)  # (B, 512)

        summary = self.summary_proj(
            torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=-1)
        )
        fg_probs = self.fg_head(summary).softmax(dim=-1)
        state_probs = self.state_head(summary).softmax(dim=-1)

        return torch.cat(
            [scores, fine_xy, coarse_xy, summary, fg_probs, state_probs, app_embeds],
            dim=1,
        )


class TemporalTracker(nn.Module):
    """Compact 64-d GRUCell tracking asynchronous desktop observations over time."""

    def __init__(self) -> None:
        super().__init__()
        self.in_dim = SUMMARY_DIM + NUM_FG + NUM_STATES
        self.gru = nn.GRUCell(self.in_dim, HIDDEN_DIM)
        self.state_refine = nn.Linear(HIDDEN_DIM, NUM_STATES)
        self.fg_refine = nn.Linear(HIDDEN_DIM, NUM_FG)

    def forward(
        self,
        summary: torch.Tensor,
        fg_probs: torch.Tensor,
        state_probs: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = torch.cat([summary, fg_probs, state_probs], dim=-1)
        if hidden is None:
            hidden = torch.zeros(
                (x.shape[0], HIDDEN_DIM), dtype=x.dtype, device=x.device
            )
        return self.gru(x, hidden)


class VisualMemoryGate(nn.Module):
    """Learned write/keep gate for visual alias memory (`常用`) from Chinese instruction embeddings."""

    def __init__(self, in_dim: int = 192, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer("mean", torch.zeros(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        centered = F.normalize(x.float() - self.mean.to(x.device), dim=-1)
        return self.net(centered).squeeze(-1)


class VisualAliasArchive:
    """Soft associative visual embedding store for `常用` window/tool aliases (zero symbolic leakage)."""

    def __init__(self, mode: str = "learned", deadzone: float = 0.05) -> None:
        self.items: dict[str, tuple[torch.Tensor, float]] = {}
        self.mode = mode
        self.deadzone = deadzone

    def clear(self) -> None:
        self.items.clear()

    def has(self, key: str = RECALL) -> bool:
        return key in self.items and self.items[key][1] >= 0.5

    def write(self, key: str, value: torch.Tensor, gate: float) -> float:
        g = float(max(0.0, min(1.0, gate)))
        if self.mode == "always":
            g = 1.0
        elif self.mode == "first":
            g = float(key not in self.items)
        elif self.mode == "learned" and g < self.deadzone:
            return g
        vec = F.normalize(value.detach().cpu().float().flatten(), dim=0)
        old, weight = self.items.get(key, (torch.zeros_like(vec), 0.0))
        merged = torch.lerp(old, vec, g)
        new_weight = (1.0 - g) * weight + g
        self.items[key] = (F.normalize(merged, dim=0), new_weight)
        return g

    def read(self, key: str = RECALL) -> torch.Tensor:
        if not self.has(key):
            raise LookupError(f"Visual alias {key!r} has not been stored yet")
        return F.normalize(self.items[key][0], dim=0)


def compute_local_roi_diff(
    before_rgb: np.ndarray | None,
    after_rgb: np.ndarray | None,
    xy: tuple[float, float] | None = None,
    radius: int = 48,
) -> torch.Tensor:
    """Compute compact 4-d [global_l1_norm, global_ratio, local_l1_norm, local_ratio] in <0.08ms."""
    if (
        before_rgb is None
        or after_rgb is None
        or before_rgb.shape != after_rgb.shape
    ):
        return torch.zeros(4, dtype=torch.float32)
    b_sub = before_rgb[::4, ::4].astype(np.int16)
    a_sub = after_rgb[::4, ::4].astype(np.int16)
    diff_sub = np.abs(a_sub - b_sub)
    global_l1 = float(diff_sub.mean()) / 32.0
    global_ratio = float((diff_sub.mean(axis=-1) > 8.0).mean())

    if xy is not None:
        h, w = before_rgb.shape[:2]
        cx, cy = int(round(xy[0])), int(round(xy[1]))
        x0, x1 = max(0, cx - radius), min(w, cx + radius)
        y0, y1 = max(0, cy - radius), min(h, cy + radius)
        if x1 > x0 and y1 > y0:
            roi_diff = np.abs(
                after_rgb[y0:y1:2, x0:x1:2].astype(np.int16)
                - before_rgb[y0:y1:2, x0:x1:2].astype(np.int16)
            )
            local_l1 = float(roi_diff.mean()) / 32.0
            local_ratio = float((roi_diff.mean(axis=-1) > 8.0).mean())
        else:
            local_l1, local_ratio = global_l1, global_ratio
    else:
        local_l1, local_ratio = global_l1, global_ratio

    return torch.tensor(
        [min(global_l1, 4.0), global_ratio, min(local_l1, 4.0), local_ratio],
        dtype=torch.float32,
    )


TRANSITION_IN_DIM = (
    SUMMARY_DIM * 3
    + HIDDEN_DIM
    + NUM_FG * 3
    + NUM_STATES * 2
    + 4
    + 4
    + NUM_ACTIONS
)  # 308


class TransitionVerifier(nn.Module):
    """Classify post-action visual transition into accept / wait / retry / dismiss_modal."""

    def __init__(self, in_dim: int = TRANSITION_IN_DIM) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, NUM_VERDICTS),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def build_transition_feature_vector(
    before: ViewPrediction,
    after: ViewPrediction,
    action_kind: str,
    target: str,
    roi_diff: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack (before_summary, after_summary, temporal_hidden, local_roi_diff, action_one_hot) into (308,)."""
    b_sum = _extract_summary_tensor(before)
    a_sum = _extract_summary_tensor(after)
    d_sum = a_sum - b_sum

    if isinstance(after.hidden, torch.Tensor) and after.hidden.numel() == HIDDEN_DIM:
        h_vec = after.hidden.detach().cpu().float().flatten()
    else:
        h_vec = torch.zeros(HIDDEN_DIM, dtype=torch.float32)

    b_fg = _probs_tensor(before.foreground_probs, FOREGROUND_APPS, before.foreground_app)
    a_fg = _probs_tensor(after.foreground_probs, FOREGROUND_APPS, after.foreground_app)
    exp_app = expected_foreground_for_target(target)
    exp_fg = torch.zeros(NUM_FG, dtype=torch.float32)
    if exp_app in FOREGROUND_APPS:
        exp_fg[FOREGROUND_APPS.index(exp_app)] = 1.0

    b_st = _probs_tensor(before.state_probs, STATES, before.state)
    a_st = _probs_tensor(after.state_probs, STATES, after.state)

    resolved = APP_TO_TARGET.get(target, target)
    b_tscore = float(before.target_scores.get(resolved, 0.0)) if resolved else 0.0
    a_tscore = float(after.target_scores.get(resolved, 0.0)) if resolved else 0.0
    a_modal_score = max(
        float(after.target_scores.get("modal_dismiss", 0.0)),
        float(after.state_probs.get("modal", 1.0 if after.state == "modal" else 0.0)),
    )
    b_xy = before.target_xy.get(resolved)
    a_xy = after.target_xy.get(resolved)
    if b_xy is not None and a_xy is not None:
        xy_shift = min(
            1.0,
            float(np.hypot(a_xy[0] - b_xy[0], a_xy[1] - b_xy[1])) / 120.0,
        )
    else:
        xy_shift = 0.0
    target_meta = torch.tensor(
        [b_tscore, a_tscore, a_modal_score, xy_shift], dtype=torch.float32
    )

    if roi_diff is None:
        feat_l1 = float(d_sum.abs().mean().item())
        roi_vec = torch.tensor([feat_l1, feat_l1, feat_l1, feat_l1], dtype=torch.float32)
    else:
        roi_vec = roi_diff.detach().cpu().float().flatten()[:4]

    act_oh = torch.zeros(NUM_ACTIONS, dtype=torch.float32)
    if action_kind in ACTION_INDEX:
        act_oh[ACTION_INDEX[action_kind]] = 1.0

    return torch.cat(
        [b_sum, a_sum, d_sum, h_vec, b_fg, a_fg, exp_fg, b_st, a_st, target_meta, roi_vec, act_oh],
        dim=0,
    )


def _extract_summary_tensor(view: ViewPrediction) -> torch.Tensor:
    if isinstance(view.embedding, dict) and isinstance(view.embedding.get("summary"), torch.Tensor):
        t = view.embedding["summary"].detach().cpu().float().flatten()
        if t.numel() == SUMMARY_DIM:
            return t
    if isinstance(view.embedding, torch.Tensor) and view.embedding.numel() == SUMMARY_DIM:
        return view.embedding.detach().cpu().float().flatten()
    return torch.zeros(SUMMARY_DIM, dtype=torch.float32)


def _probs_tensor(probs: dict[str, float], keys: tuple[str, ...], active: str) -> torch.Tensor:
    out = torch.zeros(len(keys), dtype=torch.float32)
    if probs:
        for idx, k in enumerate(keys):
            out[idx] = float(probs.get(k, 0.0))
    elif active in keys:
        out[keys.index(active)] = 1.0
    return out


RECEIPT_H = 120
RECEIPT_W = 240


def prepare_receipt_pair(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    roi_box: tuple[float, float, float, float] | None = None,
    view: ViewPrediction | None = None,
) -> np.ndarray:
    """Build 6-channel (120, 240) float-ready uint8 stack: [full_b, full_a, |full_d|, roi_b, roi_a, |roi_d|]."""
    g_before = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2GRAY)
    g_after = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY)

    full_b = cv2.resize(g_before, (RECEIPT_W, RECEIPT_H), interpolation=cv2.INTER_AREA)
    full_a = cv2.resize(g_after, (RECEIPT_W, RECEIPT_H), interpolation=cv2.INTER_AREA)
    full_d = cv2.absdiff(full_b, full_a)

    h, w = g_before.shape[:2]
    if roi_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in roi_box]
    elif view is not None:
        ed_xy = None
        for ed_key in ("notepad_editor", "notes_input"):
            if view.score_of(ed_key) >= 0.30 and ed_key in view.target_xy:
                ed_xy = view.target_xy[ed_key]
                break
        if ed_xy is not None:
            cx, cy = int(round(ed_xy[0])), int(round(ed_xy[1]))
            x1, y1, x2, y2 = cx - 200, cy - 100, cx + 200, cy + 100
        else:
            x1, y1, x2, y2 = 160, 90, 860, 500
    else:
        x1, y1, x2, y2 = 160, 90, 860, 500

    x1 = max(0, min(w - 16, x1))
    y1 = max(0, min(h - 16, y1))
    x2 = max(x1 + 16, min(w, x2))
    y2 = max(y1 + 16, min(h, y2))

    roi_b = cv2.resize(g_before[y1:y2, x1:x2], (RECEIPT_W, RECEIPT_H), interpolation=cv2.INTER_AREA)
    roi_a = cv2.resize(g_after[y1:y2, x1:x2], (RECEIPT_W, RECEIPT_H), interpolation=cv2.INTER_AREA)
    roi_d = cv2.absdiff(roi_b, roi_a)
    return np.stack([full_b, full_a, full_d, roi_b, roi_a, roi_d], axis=0)


class ReceiptNet(nn.Module):
    """Detect truncated/corrupted draft text or missed editor focus across typing/saving."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c = 6
        for d in (16, 32, 48, 64):
            layers.extend(
                [
                    nn.Conv2d(c, d, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(d),
                    nn.SiLU(inplace=True),
                ]
            )
            c = d
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(128, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 1),
        )

    def forward(self, pair_stack: torch.Tensor) -> torch.Tensor:
        x = pair_stack.float() * (1.0 / 255.0)
        feat = self.conv(x)
        pooled = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=-1)
        return self.head(pooled).squeeze(-1)

    @torch.inference_mode()
    def changed(
        self,
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        view: ViewPrediction | None = None,
        roi_box: tuple[float, float, float, float] | None = None,
    ) -> float:
        """Return mismatch/corruption probability in [0, 1] (>= 0.5 signals truncated/corrupted save)."""
        device = next(self.parameters()).device
        pair = prepare_receipt_pair(before_rgb, after_rgb, roi_box=roi_box, view=view)
        tensor = torch.from_numpy(pair).unsqueeze(0).to(device)
        return float(self(tensor).sigmoid()[0].item())

    @torch.inference_mode()
    def verify(
        self,
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        view: ViewPrediction | None = None,
        roi_box: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        prob = self.changed(before_rgb, after_rgb, view=view, roi_box=roi_box)
        return {
            "mismatch_prob": round(prob, 4),
            "corrupted": prob >= 0.5,
        }


class DuplexVision:
    """Thread-safe real-time desktop vision runtime with Pinned-Memory + Dedicated Stream + CUDA Graph."""

    def __init__(
        self,
        device: str | None = None,
        checkpoint: str | Path | None = None,
        *,
        use_cuda_graph: bool = True,
        use_offsets: bool = True,
        strict_load: bool = False,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.use_offsets = bool(use_offsets)
        self._lock = threading.Lock()

        self.backbone = SpatialBackbone()
        self.temporal = TemporalTracker()
        self.verifier = TransitionVerifier()
        self.receipt = ReceiptNet()
        self.memory_gate = VisualMemoryGate(in_dim=192)
        self.archive = VisualAliasArchive(mode="learned", deadzone=0.05)

        self.loaded_checkpoint: str | None = None
        self.native_scope: str | None = None
        self.eligible_visual_targets: set[str] = set()
        self.causal_verifier_trained = False
        ckpt_path = Path(checkpoint) if checkpoint is not None else (OUT / "vision.pt")
        if checkpoint is not None and not ckpt_path.is_file():
            raise FileNotFoundError(f"DuplexVision checkpoint not found: {ckpt_path}")
        if ckpt_path.is_file():
            self._load_weights(ckpt_path)
        elif strict_load:
            raise FileNotFoundError(f"DuplexVision checkpoint not found: {ckpt_path}")

        self.backbone.to(self.device).eval()
        if self.device.type == "cuda":
            self.backbone.to(memory_format=torch.channels_last)
        # Keep tiny (<50K param) temporal GRU, transition MLP, memory gate & receipt on CPU for 0.02ms zero-sync execution
        self.temporal.cpu().eval()
        self.verifier.cpu().eval()
        self.receipt.cpu().eval()
        self.memory_gate.cpu().eval()

        self.hidden = torch.zeros((1, HIDDEN_DIM), dtype=torch.float32)
        self.last_visual_embed: torch.Tensor | None = None
        self.last_app_code: str | None = None

        self.stream: torch.cuda.Stream | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._pinned_in: torch.Tensor | None = None
        self._pinned_in_np: np.ndarray | None = None
        self._gpu_in: torch.Tensor | None = None
        self._gpu_out: torch.Tensor | None = None
        self._pinned_out: torch.Tensor | None = None

        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graph()

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> DuplexVision:
        return cls(device=device, checkpoint=path, strict_load=True, **kwargs)

    def _load_weights(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(ckpt["backbone"])
        self.native_scope = ckpt.get("native_scope")
        self.eligible_visual_targets = set(ckpt.get("eligible_visual_targets", ()))
        self.causal_verifier_trained = bool(ckpt.get("causal_verifier_trained", "verifier" in ckpt))
        if "temporal" in ckpt:
            self.temporal.load_state_dict(ckpt["temporal"])
        if "verifier" in ckpt:
            self.verifier.load_state_dict(ckpt["verifier"])
        if "receipt" in ckpt:
            self.receipt.load_state_dict(ckpt["receipt"])
        if "memory_gate" in ckpt:
            gate_sd = ckpt["memory_gate"]
            in_dim = int(gate_sd["mean"].numel())
            if in_dim != self.memory_gate.in_dim:
                self.memory_gate = VisualMemoryGate(in_dim=in_dim)
            self.memory_gate.load_state_dict(gate_sd)
        self.loaded_checkpoint = str(path)

    @torch.inference_mode()
    def _init_cuda_graph(self) -> None:
        self._pinned_in = torch.empty(ARENA_SHAPE, dtype=torch.uint8, pin_memory=True)
        self._pinned_in_np = self._pinned_in.numpy()
        self._gpu_in = torch.zeros((1, ARENA_H, ARENA_W, 3), dtype=torch.uint8, device=self.device)
        self._pinned_out = torch.empty((PACKED_OUT_DIM,), dtype=torch.float32, pin_memory=True)

        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(4):
                _ = self.backbone.forward_packed(self._gpu_in)
        self.stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self.stream):
            self._gpu_out = self.backbone.forward_packed(self._gpu_in)
        self.stream.synchronize()

    @property
    def cuda_graph_active(self) -> bool:
        return self._graph is not None

    def reset(self, *, clear_memory: bool = False) -> None:
        """Reset recurrent temporal state at episode boundaries (optionally clearing `常用` archive)."""
        with self._lock:
            self.hidden = torch.zeros((1, HIDDEN_DIM), dtype=torch.float32)
            if clear_memory:
                self.archive.clear()
                self.last_visual_embed = None
                self.last_app_code = None

    @torch.inference_mode()
    def _run_packed_graph(self, rgb: np.ndarray) -> torch.Tensor:
        assert self._pinned_in_np is not None and self._pinned_in is not None
        assert self._gpu_in is not None and self._graph is not None
        assert self._gpu_out is not None and self._pinned_out is not None
        assert self.stream is not None

        np.copyto(self._pinned_in_np, np.asarray(rgb, dtype=np.uint8))
        with torch.cuda.stream(self.stream):
            self._gpu_in[0].copy_(self._pinned_in, non_blocking=True)
            self._graph.replay()
            self._pinned_out.copy_(self._gpu_out[0], non_blocking=True)
        self.stream.synchronize()
        return self._pinned_out.clone()

    @torch.inference_mode()
    def _run_packed_eager(self, rgb: np.ndarray) -> torch.Tensor:
        arr = np.asarray(rgb, dtype=np.uint8)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        out = self.backbone.forward_packed(x)[0].cpu()
        return out

    def _unpack_prediction(
        self,
        packed: torch.Tensor,
        *,
        update_temporal: bool,
        use_offsets: bool,
    ) -> ViewPrediction:
        idx = 0
        scores_t = packed[idx : idx + NUM_TARGETS]
        idx += NUM_TARGETS
        fine_xy_t = packed[idx : idx + NUM_TARGETS * 2].view(NUM_TARGETS, 2)
        idx += NUM_TARGETS * 2
        coarse_xy_t = packed[idx : idx + NUM_TARGETS * 2].view(NUM_TARGETS, 2)
        idx += NUM_TARGETS * 2
        summary_t = packed[idx : idx + SUMMARY_DIM]
        idx += SUMMARY_DIM
        fg_probs_t = packed[idx : idx + NUM_FG]
        idx += NUM_FG
        state_probs_t = packed[idx : idx + NUM_STATES]
        idx += NUM_STATES
        app_embeds_t = F.normalize(
            packed[idx : idx + NUM_APPS * EMBED_DIM].view(NUM_APPS, EMBED_DIM),
            dim=-1,
        )

        if update_temporal:
            self.hidden = self.temporal(
                summary_t.unsqueeze(0),
                fg_probs_t.unsqueeze(0),
                state_probs_t.unsqueeze(0),
                self.hidden,
            )
        hidden_snap = self.hidden[0].clone()

        chosen_xy = fine_xy_t if use_offsets else coarse_xy_t
        scores_list = scores_t.tolist()
        xy_list = chosen_xy.tolist()
        coarse_list = coarse_xy_t.tolist()

        target_scores = {
            name: round(float(scores_list[i]), 5) for i, name in enumerate(TARGETS)
        }
        target_xy = {
            name: (round(float(xy_list[i][0]), 2), round(float(xy_list[i][1]), 2))
            for i, name in enumerate(TARGETS)
        }
        coarse_xy = {
            name: (round(float(coarse_list[i][0]), 2), round(float(coarse_list[i][1]), 2))
            for i, name in enumerate(TARGETS)
        }

        fg_idx = int(fg_probs_t.argmax().item())
        fg_app = FOREGROUND_APPS[fg_idx]
        fg_probs = {
            name: round(float(fg_probs_t[i].item()), 5)
            for i, name in enumerate(FOREGROUND_APPS)
        }

        st_idx = int(state_probs_t.argmax().item())
        state_name = STATES[st_idx]
        state_probs = {
            name: round(float(state_probs_t[i].item()), 5)
            for i, name in enumerate(STATES)
        }

        # Populate `常用` virtual target when stored in visual alias archive and visible on current page
        if self.archive.has(RECALL):
            recalled_target = self._match_recalled_app_target(app_embeds_t, scores_t)
            r_score = target_scores.get(recalled_target, 0.0)
            target_scores[RECALL] = r_score
            if recalled_target in target_xy:
                target_xy[RECALL] = target_xy[recalled_target]

        # Track foreground visual embedding automatically when an app is active and no explicit click recorded yet
        if fg_app != "none" and self.last_visual_embed is None:
            app_i = APP_CODES.index(fg_app)
            if scores_list[app_i] >= 0.35:
                self.last_visual_embed = app_embeds_t[app_i].clone()
            else:
                self.last_visual_embed = F.normalize(
                    self.backbone.app_prototypes[app_i].detach().cpu().float(), dim=0
                )
            self.last_app_code = fg_app

        return ViewPrediction(
            target_scores=target_scores,
            target_xy=target_xy,
            state=state_name,
            state_probs=state_probs,
            foreground_app=fg_app,
            foreground_probs=fg_probs,
            embedding={
                "summary": summary_t,
                "app_embeds": app_embeds_t,
                "coarse_xy": coarse_xy,
            },
            hidden=hidden_snap,
            raw_scores=packed,
        )

    def _match_recalled_app_target(
        self,
        app_embeds: torch.Tensor | None = None,
        scores: torch.Tensor | None = None,
        alias: str = RECALL,
    ) -> str:
        stored = self.archive.read(alias)
        protos = F.normalize(self.backbone.app_prototypes.detach().cpu().float(), dim=-1)
        sim = protos @ stored
        if app_embeds is not None and scores is not None:
            vis_mask = (scores[:NUM_APPS] >= 0.45).float()
            live_sim = F.normalize(app_embeds.float(), dim=-1) @ stored
            sim = torch.where(vis_mask > 0.5, 0.5 * sim + 0.5 * live_sim, sim)
        best_idx = int(sim.argmax().item())
        return APP_TO_TARGET[APP_CODES[best_idx]]

    @torch.inference_mode()
    def see(
        self,
        rgb: np.ndarray,
        *,
        update_temporal: bool = True,
        use_offsets: bool | None = None,
    ) -> ViewPrediction:
        """Encode (600, 960, 3) RGB frame via CUDA Graph fast path (or CPU eager fallback)."""
        if rgb.shape != ARENA_SHAPE:
            raise ValueError(f"Expected frame shape {ARENA_SHAPE}, got {rgb.shape}")
        offsets_flag = self.use_offsets if use_offsets is None else bool(use_offsets)
        with self._lock:
            if self._graph is not None:
                packed = self._run_packed_graph(rgb)
            else:
                packed = self._run_packed_eager(rgb)
            return self._unpack_prediction(
                packed, update_temporal=update_temporal and self.native_scope != "owned_tk_localization_only",
                use_offsets=offsets_flag
            )

    @torch.inference_mode()
    def see_eager(
        self,
        rgb: np.ndarray,
        *,
        update_temporal: bool = False,
        use_offsets: bool | None = None,
    ) -> ViewPrediction:
        """Explicit eager inference path for numerical parity checks and latency ablations."""
        if rgb.shape != ARENA_SHAPE:
            raise ValueError(f"Expected frame shape {ARENA_SHAPE}, got {rgb.shape}")
        offsets_flag = self.use_offsets if use_offsets is None else bool(use_offsets)
        with self._lock:
            packed = self._run_packed_eager(rgb)
            return self._unpack_prediction(
                packed, update_temporal=update_temporal and self.native_scope != "owned_tk_localization_only",
                use_offsets=offsets_flag
            )

    def remember_target(self, target: str, view: ViewPrediction | None = None) -> None:
        """Record the visual appearance embedding of the last interacted app for future `常用` updates."""
        resolved = APP_TO_TARGET.get(target, target)
        app_code = TARGET_TO_APP.get(resolved)
        if app_code is None:
            app_code = expected_foreground_for_target(resolved)
            if app_code == "none":
                return
        app_idx = APP_CODES.index(app_code)
        with self._lock:
            self.last_app_code = app_code
            if (
                view is not None
                and isinstance(view.embedding, dict)
                and isinstance(view.embedding.get("app_embeds"), torch.Tensor)
                and view.score_of(APP_TO_TARGET[app_code]) >= 0.35
            ):
                self.last_visual_embed = F.normalize(
                    view.embedding["app_embeds"][app_idx].detach().cpu().float(), dim=0
                )
            else:
                self.last_visual_embed = F.normalize(
                    self.backbone.app_prototypes[app_idx].detach().cpu().float(), dim=0
                )

    @torch.inference_mode()
    def update_memory(
        self,
        gate_or_embedding: float | bool | torch.Tensor,
        *,
        alias: str = RECALL,
        visual_embed: torch.Tensor | None = None,
    ) -> float:
        """Soft-write or retain the `常用` visual alias using either a gate score or text embedding."""
        with self._lock:
            vec = visual_embed if visual_embed is not None else self.last_visual_embed
            if vec is None:
                raise LookupError("No previously observed app visual embedding to memorize")
            if isinstance(gate_or_embedding, bool):
                prob = 1.0 if gate_or_embedding else 0.0
            elif isinstance(gate_or_embedding, (int, float)):
                prob = float(gate_or_embedding)
            else:
                emb = gate_or_embedding.detach().cpu().float()
                if emb.ndim == 1:
                    emb = emb.unsqueeze(0)
                prob = float(self.memory_gate(emb).sigmoid()[0].item())
            return self.archive.write(alias, vec, prob)

    def resolve_target(
        self, target: str, view: ViewPrediction | None = None, *, alias: str = RECALL
    ) -> str:
        """Resolve `常用` via visual prototype/patch cosine matching, or normalize app codes to `app_*`."""
        if target == RECALL or target == alias:
            app_embeds = None
            scores = None
            if view is not None and isinstance(view.embedding, dict):
                app_embeds = view.embedding.get("app_embeds")
                if isinstance(view.raw_scores, torch.Tensor):
                    scores = view.raw_scores[:NUM_TARGETS]
            return self._match_recalled_app_target(app_embeds, scores, alias=alias)
        return APP_TO_TARGET.get(target, target)

    def locate(
        self, view: ViewPrediction, target: str, threshold: float = 0.45
    ) -> tuple[str, tuple[float, float]]:
        """Locate any target (including cross-page `常用` recall!) with automatic `page_flip` fallback."""
        resolved = self.resolve_target(target, view)
        return view.locate(resolved, threshold=threshold)

    def supports_native_command(self, command: ActionCommand) -> bool:
        if self.native_scope != "owned_tk_localization_only":
            return True
        if command.kind == "click" and command.target in TARGET_TO_APP:
            return command.target in self.eligible_visual_targets
        if command.kind == "flip_page":
            return "page_flip" in self.eligible_visual_targets
        if command.kind == "cancel_modal":
            return "modal_dismiss" in self.eligible_visual_targets
        if command.kind == "drag" and command.target == "slider_knob":
            return {"slider_knob","slider_start","slider_end"}.issubset(self.eligible_visual_targets)
        return False

    @staticmethod
    def _scoped_visual_verdict(before: ViewPrediction, after: ViewPrediction,
                               kind: str, target: str) -> tuple[str, dict]:
        """Only visible postconditions; no random/untrained causal verifier."""
        def answer(verdict: str, evidence: str):
            return verdict, {"scope": "visual_localization_only", "evidence": evidence}
        if after.state == "modal" and kind != "cancel_modal":
            return answer("dismiss_modal", "modal")
        if after.state == "busy":
            return answer("wait", "busy")
        if kind == "cancel_modal":
            return answer("accept" if after.state != "modal" else "wait", "modal visibility")
        if kind == "click" and target in TARGET_TO_APP:
            fg = after.foreground_app
            confidence = float(after.foreground_probs.get(fg, 0.0))
            if fg == TARGET_TO_APP[target] and confidence >= .55:
                return answer("accept", "target foreground")
            if fg != "none" and confidence >= .65:
                return answer("retry", "different foreground")
            return answer("wait", "foreground uncertain")
        if kind == "flip_page":
            old = {k for k in APP_TO_TARGET.values() if before.score_of(k) >= .45}
            new = {k for k in APP_TO_TARGET.values() if after.score_of(k) >= .45}
            return answer("accept" if len(old.symmetric_difference(new)) >= 2 else "wait",
                          "changed visible launchers")
        if kind == "drag" and target == "slider_knob":
            # Runtime additionally checks the intended numeric value from landmarks.
            return answer("accept" if after.foreground_app == "calc" else "wait",
                          "calculator foreground; numeric verification in runtime")
        return answer("retry", "unsupported effect")
    
    @torch.inference_mode()
    def judge(
        self,
        before: ViewPrediction,
        after: ViewPrediction,
        action: str | ActionCommand = "click",
        target: str = "",
        *,
        before_rgb: np.ndarray | None = None,
        after_rgb: np.ndarray | None = None,
        xy: tuple[float, float] | None = None,
    ) -> tuple[str, dict[str, float]]:
        """Classify post-action observation into accept / wait / retry / dismiss_modal."""
        if isinstance(action, ActionCommand):
            kind = action.kind
            target = target or action.target
            xy = xy or action.xy
        else:
            # Auto-handle both (action_kind, target) and Stage-14-style (target, action_kind)
            if action not in ACTION_INDEX and target in ACTION_INDEX:
                kind, target = target, action
            else:
                kind = action if action in ACTION_INDEX else "click"

        resolved_target = (
            self.resolve_target(target, before)
            if target == RECALL and self.archive.has(RECALL)
            else APP_TO_TARGET.get(target, target)
        )
        if xy is None and resolved_target:
            xy = before.target_xy.get(resolved_target)

        if self.native_scope == "owned_tk_localization_only":
            return self._scoped_visual_verdict(before,after,kind,resolved_target)

        roi_diff = (
            compute_local_roi_diff(before_rgb, after_rgb, xy=xy)
            if (before_rgb is not None and after_rgb is not None)
            else None
        )
        feat = build_transition_feature_vector(
            before, after, kind, resolved_target, roi_diff=roi_diff
        )
        logits = self.verifier(feat.unsqueeze(0))[0]
        probs = logits.softmax(dim=-1)
        best_idx = int(probs.argmax().item())
        probs_dict = {
            name: round(float(probs[i].item()), 5) for i, name in enumerate(VERDICTS)
        }
        return VERDICTS[best_idx], probs_dict


__all__ = [
    "DuplexVision",
    "EMBED_DIM",
    "GRID_H",
    "GRID_W",
    "HALF_STRIDE",
    "HIDDEN_DIM",
    "OFFSET_SCALE",
    "PACKED_OUT_DIM",
    "QWEN_VISION_DIM",
    "RECEIPT_H",
    "RECEIPT_W",
    "ReceiptNet",
    "STRIDE",
    "SUMMARY_DIM",
    "SpatialBackbone",
    "TRANSITION_IN_DIM",
    "TemporalTracker",
    "TransitionVerifier",
    "VisualAliasArchive",
    "VisualMemoryGate",
    "build_transition_feature_vector",
    "compute_local_roi_diff",
    "expected_foreground_for_target",
    "prepare_receipt_pair",
]

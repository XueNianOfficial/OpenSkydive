"""Training-only supervision. No label is supplied to policy.forward()."""
import torch
import torch.nn.functional as F

from .model import COLS, ROWS


def change_target(rgb, next_rgb):
    """Mean absolute RGB difference in non-overlapping 16 px tiles."""
    # Sum integer-valued pixels exactly in FP32 before dividing. This avoids
    # introducing false rank differences among tied, nearly static cells.
    diff = (next_rgb.float() - rgb.float()).abs()
    total = diff.reshape(len(rgb), 14, 16, 24, 16, 3).sum((2, 4, 5))
    return total / (16 * 16 * 3 * 255.)


def masked_mean(values, valid):
    return torch.where(valid, values, 0.).sum() / valid.sum().clamp_min(1)


def class_weights(counts):
    """Moderate inverse-frequency weighting from the training partition only."""
    freq = counts.float().clamp_min(1)
    return (freq.max() / freq).pow(.25).clamp(max=4.)


def forecast_loss(out, truth, valid):
    logits = out["change_logits"]
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none").mean((1, 2))
    flat = truth.flatten(1)
    mass = flat.sum(1)
    dist = flat / mass[:, None].clamp_min(1e-8)
    rank = -(dist * logits.flatten(1).log_softmax(-1)).sum(1)
    return (4 * masked_mean(bce, valid)
            + .25 * masked_mean(rank, valid & (flat.mean(1) >= 2./255.)))


def objective(out, rgb, labels, weights):
    actions, point = labels["action"], labels["point"].bool()
    labeled = actions >= 0
    eligible = point & labeled
    action = F.cross_entropy(out["action"], actions, weight=weights,
                             reduction="none", ignore_index=-100)
    # Unknown and non-location labels cannot contribute coordinates, even
    # indirectly through a normalization denominator.
    xy = torch.where(eligible[:, None], labels["xy"], 0.)
    scale = xy.new_tensor((COLS, ROWS))
    location = xy * scale
    column = location[:, 0].long().clamp(0, COLS-1)
    row = location[:, 1].long().clamp(0, ROWS-1)
    target = column + COLS * row
    score = out["heatmap"].flatten(1)
    cell = F.cross_entropy(score, target, reduction="none")
    subpixel = location - torch.stack((column, row), -1) - .5
    gather = target[:, None, None].expand(-1, 2, 1)
    estimate = out["offsets"].flatten(2).gather(2, gather).squeeze(-1)
    offset = F.smooth_l1_loss(estimate, subpixel, beta=.2, reduction="none").sum(1)
    true_change = change_target(rgb, labels["next_rgb"])
    next_valid = labels["next_valid"].bool()
    # Keep the exact same supervised objective and weighting when adding
    # unlabeled video examples. The separate video forecast term carries no
    # action, pointer or textual supervision.
    terms = dict(action=masked_mean(action, labeled), cell=masked_mean(cell, eligible),
                 offset=masked_mean(offset, eligible),
                 agent_change=forecast_loss(out, true_change, next_valid & labeled),
                 video_change=forecast_loss(out, true_change, next_valid & ~labeled))
    total = (terms["action"] + .65 * terms["cell"] + .25 * terms["offset"]
             + .2 * terms["agent_change"] + .35 * terms["video_change"])
    with torch.no_grad():
        hit = (out["xy"]-xy).norm(dim=1) <= .05
        terms.update(accuracy=masked_mean((out["action"].argmax(1) == actions).float(), labeled),
                     hit05=masked_mean(hit.float(), eligible),
                     change_mae=masked_mean((out["change"]-true_change).abs().mean((1, 2)),
                                            next_valid))
    return total, {k: v.detach() for k, v in terms.items()}

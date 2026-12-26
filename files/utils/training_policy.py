"""Training schedule and checkpoint selection, separate from the execution loop."""
import math
import torch

RECIPE_VERSION = 3
NECK_START = 21
FULL_START = 51
MIN_FULL_EPOCHS = 20  # Default patience=20 permits the earliest stop at epoch 71.


def phase_rates(epoch, total_epochs=100):
    if epoch < 1:
        raise ValueError('Epoch must be positive')
    if epoch < NECK_START:
        # The user's first 20 epochs train FiLM ONLY, including a frozen head.
        warm = min(1., epoch / 3)
        return 1, {'film': 1e-4 * warm, 'head': 0., 'neck': 0., 'backbone': 0.}
    if epoch < FULL_START:
        warm = min(1., (epoch - NECK_START + 1) / 3)
        return 2, {'film': 1e-4, 'head': 0., 'neck': 5e-5 * warm, 'backbone': 0.}
    progress = min(1., (epoch - FULL_START) / max(1, total_epochs - FULL_START))
    decay = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    warm = min(1., (epoch - FULL_START + 1) / 3)
    return 3, {name: lr * decay * warm for name, lr in
               {'film': 5e-5, 'head': 2e-5, 'neck': 2e-5, 'backbone': 1e-5}.items()}


def build_optimizer(yolo, film):
    buckets = {}
    items = [('film', n, p) for n, p in film.film_layers.named_parameters()]
    for i, layer in enumerate(yolo.model.model):
        stage = 'backbone' if i < 10 else ('neck' if i <= 21 else 'head')
        items.extend((stage, n, p) for n, p in layer.named_parameters())
    for stage, name, p in items:
        decay = p.ndim > 1 and not name.endswith('bias')
        buckets.setdefault((stage, decay), []).append(p)
    return torch.optim.AdamW([{'params': ps, 'stage': stage, 'weight_decay': 1e-4 if decay else 0.}
                             for (stage, decay), ps in buckets.items()], lr=1e-4)


def configure_phase(yolo, optimizer, epoch, total_epochs=100):
    phase, rates = phase_rates(epoch, total_epochs)
    yolo.model.train()
    for i, layer in enumerate(yolo.model.model):
        frozen = ((i < 10 and phase < 3) or (10 <= i <= 21 and phase < 2)
                  or (i >= 22 and phase < 3))
        for name, p in layer.named_parameters():
            p.requires_grad_(not frozen and 'dfl.conv.weight' not in name)
        if frozen:
            layer.eval()
    # Keep pretrained running statistics stable across task-conditioned batches.
    # Affine BN weights still receive gradients in stages that are unfrozen.
    for module in yolo.model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    for group in optimizer.param_groups:
        group['lr'] = rates[group['stage']]
    return phase


def new_selection_state():
    return {'best_loss': float('inf'), 'best_loss_epoch': 0, 'best_map': -1., 'best_map_epoch': 0,
            'best_confidence_f1': -1., 'best_confidence_epoch': 0, 'best_full_map': -1., 'best_full_epoch': 0, 'full_epochs_completed': 0, 'patience': 0}


def update_selection(state, metrics, epoch, phase):
    loss_improved = metrics['val_loss'] < state['best_loss']
    map_improved = metrics['map'] > state['best_map']
    full_improved = phase == 3 and metrics['map'] > state['best_full_map']
    if loss_improved:
        state.update(best_loss=metrics['val_loss'], best_loss_epoch=epoch)
    if map_improved:
        state.update(best_map=metrics['map'], best_map_epoch=epoch)
    if phase == 3:
        state['full_epochs_completed'] += 1
        if full_improved:
            state.update(best_full_map=metrics['map'], best_full_epoch=epoch, patience=0)
        else:
            state['patience'] += 1
    confidence_f1 = metrics.get('confidence_sweep', {}).get('0.5', {}).get('f1')
    if confidence_f1 is not None and confidence_f1 > state['best_confidence_f1']:
        state.update(best_confidence_f1=confidence_f1, best_confidence_epoch=epoch)
    # Count only completed full-fine-tuning epochs toward optional early stopping.
    return loss_improved, map_improved, full_improved


def should_stop(state, settings):
    return (settings['early_stopping'] and state['full_epochs_completed'] >= MIN_FULL_EPOCHS
            and state['patience'] >= settings['patience'])

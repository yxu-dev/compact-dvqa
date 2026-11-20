"""Response-space training objectives and global-batch optimization."""
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image


def seed_execution(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_inputs(target, item, config):
    """Yield the noisy input and the positions contributing direct supervision."""
    mask = torch.as_tensor(item['mask'], dtype=torch.bool, device=target.device)
    if config['objective'] == 'masked_cross_entropy':
        yield target.masked_fill(mask, config['mask_id']), mask
        return

    start = item['block_index'] * config['cfd']['block_size']
    end = start + mask.numel()
    complement = torch.as_tensor(item['complementary_mask'], dtype=torch.bool, device=target.device)
    for block_mask in (mask, complement):
        selected = torch.zeros_like(target, dtype=torch.bool)
        selected[start:end] = block_mask
        noisy = target.masked_fill(selected, config['mask_id'])
        noisy[end:] = config['mask_id']
        yield noisy, selected


def masked_loss(logits, target, selected, item, config):
    logits = logits[selected].float()
    labels = target[selected]
    if not labels.numel():
        return logits.sum()
    if config['objective'] == 'masked_cross_entropy':
        return F.cross_entropy(logits, labels, reduction='sum') / (item['rho'] * target.numel())
    loss = F.cross_entropy(logits, labels)
    correct = logits.detach().argmax(-1) == labels
    if correct.any():
        settings = config['cfd']
        log_probs = (logits[correct] / settings['entropy_temperature']).log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
        loss = loss + settings['entropy_weight'] * entropy
    return loss


def accumulate_exposure(backbone, example, image_path, config):
    item = example['schedule']
    seed_execution(item['execution_seed'])
    model = backbone.model
    with torch.no_grad(), Image.open(image_path) as image:
        ids, pixels, sizes = backbone.prepare_inputs(image.convert('RGB'), example['prompt'])
        prefix = model.prepare_inputs_labels_for_multimodal(
            ids, None, None, None, None, pixels, ['image'], sizes)[4]
    if item['view'] == 'full' and prefix.shape[1] != example['record']['full_prefix_length']:
        raise ValueError('Full-response prompt length differs from the saved training example')
    target = torch.tensor(example['token_ids'], device=backbone.device)
    total = 0.
    for noisy, selected in training_inputs(target, item, config):
        if not selected.any():
            continue
        with torch.no_grad():
            inputs = torch.cat((prefix, model.model.embed_tokens(noisy)[None]), dim=1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = model.model(inputs_embeds=inputs, use_cache=False, return_dict=True).last_hidden_state
            logits = model.lm_head(hidden)[0, prefix.size(1):]
        loss = masked_loss(logits, target, selected, item, config)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at exposure {item['exposure']}")
        (loss / config['global_batch_size']).backward()
        total += loss.detach().item()
        del loss, logits, hidden, inputs
    return total


def finish_batch(parameters, optimizer, scheduler, world_size, clip):
    # Each rank has already divided its losses by the global batch size.
    flat = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                      for p in parameters])
    if world_size > 1:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for p in parameters:
        p.grad = flat[offset:offset + p.numel()].view_as(p)
        offset += p.numel()
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True).item()
    if norm > 0:
        optimizer.step()
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return norm

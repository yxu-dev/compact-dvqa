"""Fixed-count and Frechet-profile commitment on a shared Elastic backend."""
import torch
from .elastic import ElasticCache

MASK_ID = 126336
SUPPRESSED_IDS = (126081, 126080, 126346, 126347)


def selected_probabilities(logits, tokens):
    probabilities = torch.empty(tokens.shape, dtype=torch.float64, device=logits.device)
    for start in range(0, logits.shape[1], 32):
        part = logits[:, start:start + 32].double().softmax(-1)
        probabilities[:, start:start + 32] = part.gather(
            -1, tokens[:, start:start + 32, None]).squeeze(-1)
    return probabilities


def frechet_positions(confidence, legal, delta):
    values, order = confidence[legal].sort(descending=True)
    counts = torch.arange(1, len(values) + 1, device=values.device)
    lower = (values.cumsum(0) - (counts - 1)).clamp_min(0)
    accepted = counts[lower - (1 - values) > delta]
    count = int(accepted[-1]) if len(accepted) else 1
    return legal[order[:count]]


@torch.inference_mode()
def generate(model, prefix, length, policy, delta=0.15, gamma=0.9, track_num=1):
    cache = ElasticCache(gamma, track_num)
    start = prefix.shape[1]
    total = start + length
    tokens = torch.full((1, total), MASK_ID, dtype=torch.long, device=prefix.device)
    embeds = torch.cat((prefix, model.model.embed_tokens(tokens[:, start:])), dim=1)
    remaining = torch.zeros((1, total), dtype=torch.bool, device=prefix.device)
    remaining[:, start:] = True
    newly = torch.empty(0, dtype=torch.long, device=prefix.device)
    commits = []
    with torch.autocast('cuda', dtype=prefix.dtype):
        while remaining.any():
            legal = remaining[0].nonzero().flatten()
            cache.begin(total, legal, newly)
            logits = cache.forward(model, embeds)
            for token in SUPPRESSED_IDS:
                logits[:, :, token].masked_fill_(remaining, -float('inf'))
            predicted = logits.argmax(-1)
            probabilities = selected_probabilities(logits, predicted)
            confidence = torch.where(remaining, probabilities, -torch.inf)[0]
            if policy == 'fpd':
                selected = frechet_positions(confidence, legal, delta)
            elif policy == 'p4':
                selected = legal[confidence[legal].topk(min(4, len(legal))).indices]
            elif policy == 'p16':
                selected = confidence.topk(min(16, len(legal))).indices
            else:
                raise ValueError(f'Unknown commit policy: {policy}')
            values = predicted[0, selected]
            if (values == MASK_ID).any():
                raise RuntimeError('The model selected MASK as a committed token')
            tokens[0, selected] = values
            embeds[0, selected] = model.model.embed_tokens(values)
            remaining[0, selected] = False
            newly = selected.sort().values
            commits.append({'positions': (newly - start).tolist(),
                            'token_ids': tokens[0, newly].tolist()})
    return {'token_ids': tokens[0, start:].tolist(), 'nfe': len(commits),
            'commit_trace': commits, 'cache_trace': cache.trace,
            'transformer_query_rows': cache.query_rows, 'lm_head_projection_rows': cache.projection_rows}

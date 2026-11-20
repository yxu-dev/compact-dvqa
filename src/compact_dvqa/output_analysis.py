"""CPU-only response-canvas diagnostics for the LLaDA-V evaluation presets."""

EOS_ID = 126348
RAINBOW_PADDING_IDS = frozenset(range(126084, 126091))


def response_diagnostics(token_ids, text):
    """Count canvas tokens and visible-output failures independently of scoring.

    Visible length ends before the first response EOS, or at the canvas boundary
    if EOS is absent. Padding occurrences are counted across the whole canvas,
    including any before EOS. Empty output means the saved visible text is blank;
    it is independent of whether the canvas contains EOS.
    """
    first_eos = next((i for i, token in enumerate(token_ids) if token == EOS_ID), None)
    return {
        'visible_token_length': len(token_ids) if first_eos is None else first_eos,
        'eos_tokens': token_ids.count(EOS_ID),
        'rainbow_padding_tokens': sum(token in RAINBOW_PADDING_IDS for token in token_ids),
        'empty_visible_answer': not text.strip(),
        'no_eos': first_eos is None,
    }

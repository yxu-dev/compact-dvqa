"""Unmerged language-transformer LoRA adapters from the asset bundle."""
import re

from .data import read_json


def remove_adapter(model):
    from peft.tuners.lora.layer import LoraLayer

    for name, module in list(model.named_modules()):
        if isinstance(module, LoraLayer):
            parent, attribute = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), attribute, module.get_base_layer())
    if hasattr(model, 'peft_config'):
        del model.peft_config


def initialize_adapter(model, settings):
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    remove_adapter(model)
    model.requires_grad_(False)
    names = '|'.join(re.escape(name) for name in settings['targets'])
    pattern = rf'model\.layers\.\d+\.(self_attn|mlp)\.({names})'
    targets = [name for name, module in model.named_modules()
               if re.fullmatch(pattern, name) and isinstance(module, torch.nn.Linear)]
    if len(targets) != settings['layer_count'] * len(settings['targets']):
        raise ValueError('Adapter projection layout differs from the model')
    inject_adapter_in_model(LoraConfig(
        r=settings['rank'], lora_alpha=settings['alpha'],
        lora_dropout=settings['dropout'], target_modules=targets, bias=settings['bias']), model)
    for name, parameter in model.named_parameters():
        if '.lora_' in name:
            parameter.data = parameter.data.float()


def load_adapter(model, directory):
    import torch
    from peft import set_peft_model_state_dict

    config = read_json(directory / 'adapter_config.json')
    initialize_adapter(model, config['lora'])
    state = torch.load(directory / config['weights'], map_location='cpu', weights_only=True)
    expected = {name.replace('.default.', '.') for name, _ in model.named_parameters()
                if '.lora_' in name}
    if set(state) != expected:
        raise ValueError('Adapter weight names do not match the configured projections')
    set_peft_model_state_dict(model, state)
    model.requires_grad_(False)
    model.eval()
    return config

"""LLaDA-V loading and single-image input preparation."""
from pathlib import Path
import sys

from .data import ROOT


class LLaDAV:
    def __init__(self, model_path, vision_model_path, device="cuda:0"):
        import torch
        from transformers import AutoTokenizer

        sys.path.insert(0, str(ROOT / "third_party/llada-v/train"))
        from llava.model.language_model.llava_llada import LlavaLLaDAConfig, LlavaLLaDAModelLM
        from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower
        from llava.model import llava_arch

        config = LlavaLLaDAConfig.from_pretrained(model_path, local_files_only=True)
        config._attn_implementation = "eager"
        # Select the supported vision architecture independently of the local folder name.
        original_builder = llava_arch.build_vision_tower

        def build_vision(config, **kwargs):
            return SigLipVisionTower(str(vision_model_path), config, **kwargs)

        llava_arch.build_vision_tower = build_vision
        try:
            self.model = LlavaLLaDAModelLM.from_pretrained(
                model_path, config=config, torch_dtype=torch.bfloat16,
                device_map=device, low_cpu_mem_usage=True,
                attn_implementation="eager", local_files_only=True,
            ).eval()
        finally:
            llava_arch.build_vision_tower = original_builder
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
        self.image_processor = self.model.get_vision_tower().image_processor
        self.device = device
        if any(layer.self_attn.__class__.__name__ != "LLaDAAttention"
               for layer in self.model.model.layers):
            raise RuntimeError("Requested eager attention was not applied to the decoder")

    def prepare_inputs(self, image, prompt):
        import torch
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        conversation = conv_templates["llava_llada"].copy()
        conversation.tokenizer = self.tokenizer
        conversation.append_message(conversation.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{prompt}")
        conversation.append_message(conversation.roles[1], None)
        ids = tokenizer_image_token(conversation.get_prompt(), self.tokenizer,
                                    IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)
        pixels = process_images([image], self.image_processor, self.model.config)
        if isinstance(pixels, list):
            pixels = [p.to(device=self.device, dtype=torch.bfloat16) for p in pixels]
        else:
            pixels = pixels.to(device=self.device, dtype=torch.bfloat16)
        return ids, pixels, [image.size]

    def generate(self, image, prompt, config):
        """Prepare the visual prefix once, then fill the response canvas."""
        import torch
        from .decoding import generate

        ids, pixels, sizes = self.prepare_inputs(image, prompt)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = self.model.prepare_inputs_labels_for_multimodal(
                ids, None, None, None, None, pixels, image_sizes=sizes)[4]
            result = generate(self.model, prefix, **config)
        tokens = result["token_ids"]
        end_ids = set(self.tokenizer.encode("<|eot_id|>", add_special_tokens=False))
        if self.tokenizer.eos_token_id is not None:
            end_ids.add(self.tokenizer.eos_token_id)
        end = next((i for i, token in enumerate(tokens) if token in end_ids), len(tokens))
        result["text"] = self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
        result["raw_text"] = self.tokenizer.decode(tokens, skip_special_tokens=False)
        result["prefix_tokens"] = prefix.shape[1]
        return result

    def generate_native(self, image, prompt, length=32, steps=8):
        """Call the upstream sampler for model-loading diagnostics, without Elastic."""
        import torch

        ids, pixels, sizes = self.prepare_inputs(image, prompt)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.model.generate(inputs=ids, images=pixels, image_sizes=sizes,
                                         gen_length=length, block_length=length, steps=steps,
                                         temperature=0.0, cfg_scale=0.0,
                                         remasking="low_confidence", stopping_criteria=None)
        tokens = output[0].tolist()
        return {"token_ids": tokens, "text": self.tokenizer.decode(tokens, skip_special_tokens=True)}

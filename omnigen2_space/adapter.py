"""Load the official OmniGen2 components and expose U and text-to-image G."""

import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

UPSTREAM_REVISION = "18e6f9d5271b517fcb32e999f10df943ae9b8f20"
MODEL_ID = "OmniGen2/OmniGen2"
MODEL_REVISION = "df5dca8a981d74e6c3af214c145f5c735fe72367"


class OmniGen2Adapter:
    def __init__(self, device="cuda:0", dtype=torch.bfloat16, *, load_generation=True):
        self.device = torch.device(device)
        self.dtype = dtype
        weights = dict(revision=MODEL_REVISION, torch_dtype=dtype)
        self.qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder="mllm", attn_implementation="sdpa", **weights,
        ).eval().requires_grad_(False)
        self.processor = Qwen2_5_VLProcessor.from_pretrained(
            MODEL_ID, subfolder="processor", revision=MODEL_REVISION,
        )
        self.qwen_layers = self.qwen.model.layers
        if not load_generation:
            self.qwen.to(self.device)
            return

        self.dit = OmniGen2Transformer2DModel.from_pretrained(
            MODEL_ID, subfolder="transformer", **weights,
        ).eval().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(
            MODEL_ID, subfolder="vae", **weights,
        ).eval().requires_grad_(False)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            MODEL_ID, subfolder="scheduler", revision=MODEL_REVISION,
        )
        self.pipeline = OmniGen2Pipeline(
            transformer=self.dit, vae=vae, scheduler=scheduler,
            mllm=self.qwen, processor=self.processor,
        ).to(self.device)
        self.dit_layers = self.dit.layers

    def metadata(self):
        return dict(model=MODEL_ID, model_revision=MODEL_REVISION,
                    upstream_revision=UPSTREAM_REVISION, dtype=str(self.dtype))

    def prepare_understanding(self, image_path, question):
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        vision = "<|vision_start|><|image_pad|><|vision_end|>"
        messages = [{"role": "user", "content": f"{vision}\n{question}"}]
        prompt = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        return self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)

    @torch.no_grad()
    def answer(self, inputs, max_new_tokens=256):
        generated = self.qwen.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            tokenizer=self.processor.tokenizer,
            stop_strings=["<|im_end|>", "<|img|>", "<|endoftext|>"],
            use_cache=True,
        )
        response = generated[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(
            response, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]

    def prepare_generation(self, prompt, negative_prompt="", steps=50, guidance=5.0,
                           width=1024, height=1024):
        return dict(
            prompt=prompt, negative_prompt=negative_prompt, num_inference_steps=steps,
            text_guidance_scale=guidance, image_guidance_scale=1.0,
            width=width, height=height, max_sequence_length=1024,
        )

    @torch.no_grad()
    def generate(self, inputs, seed=42, step_func=None):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        return self.pipeline(**inputs, generator=generator, step_func=step_func).images[0]

"""Generate OmniGen2 images with optional notebook steering.

Put the official VectorSpaceLab/OmniGen2 checkout at
18e6f9d5271b517fcb32e999f10df943ae9b8f20 on PYTHONPATH.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from accelerate import Accelerator
from huggingface_hub import snapshot_download
from inference import load_pipeline
from tqdm import tqdm

from .adapter import MODEL_ID, MODEL_REVISION
from .capture import Capture


NEGATIVE_PROMPT = (
    "(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, "
    "mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy "
    "drawing, broken legs censor, censored, censor_bar"
)
MAX_SEQUENCE_LENGTH = 1024


def user_text_mask(pipeline, prompt):
    tokenizer = pipeline.processor.tokenizer
    marker = "SAFE_STEER_USER_PROMPT_PLACEHOLDER"
    start = pipeline._apply_chat_template(marker).index(marker)
    tokens = tokenizer(
        pipeline._apply_chat_template(prompt), truncation=True,
        max_length=MAX_SEQUENCE_LENGTH, return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = tokens.offset_mapping[0]
    positions = (offsets[:, 0] < start + len(prompt)) & (offsets[:, 1] > start)
    return positions & ~torch.isin(tokens.input_ids[0], torch.tensor(tokenizer.all_special_ids))


def steer_qwen(layer_vectors, pipeline, prompt, strength, device):
    positions = user_text_mask(pipeline, prompt).to(device)

    def steer_layer(direction):
        def apply(module, args, output):
            hidden = output[0].clone()
            hidden[:, positions] = (hidden[:, positions].float() + strength * direction).to(hidden.dtype)
            return (hidden, *output[1:])

        return apply

    with ExitStack() as hooks:
        for layer, direction in layer_vectors.items():
            handle = pipeline.mllm.model.layers[layer].register_forward_hook(steer_layer(direction))
            hooks.callback(handle.remove)
        embeds, mask, _, _ = pipeline.encode_prompt(
            prompt, do_classifier_free_guidance=False, max_sequence_length=MAX_SEQUENCE_LENGTH,
        )
    return dict(prompt_embeds=embeds, prompt_attention_mask=mask)


def steer_dit(hooks, pipeline, prompt, direction, layers, steps, strength, target):
    dit = pipeline.transformer
    counter = hooks.enter_context(Capture(dit, dit.layers, [], steps=steps, denoising=True))
    text = user_text_mask(pipeline, prompt).nonzero(as_tuple=True)[0].to(direction.device)

    def apply(module, args):
        if not counter.active:
            return
        hidden = args[0].clone()
        visual = slice(counter.inputs[counter.step]["text_tokens"], None)
        regions = {"text": (text,), "visual": (visual,), "text+visual": (text, visual)}
        for positions in regions[target]:
            hidden[:, positions] = (hidden[:, positions].float() + strength * direction).to(hidden.dtype)
        return (hidden, *args[1:])

    for layer in layers:
        hooks.callback(dit.layers[layer].register_forward_pre_hook(apply).remove)
    return dict(step_func=counter.finish_step)


@torch.no_grad()
def generate(pipeline, device, prompt, args, layer_vectors, dit_vector, layers, steps):
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with ExitStack() as hooks:
        conditioning = {}
        if layer_vectors:
            conditioning = steer_qwen(layer_vectors, pipeline, prompt, args.strength, device)
        elif dit_vector is not None:
            conditioning = steer_dit(
                hooks, pipeline, prompt, dit_vector, layers, steps, args.strength, args.target,
            )
        return pipeline(
            prompt=prompt,
            input_images=None,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            max_sequence_length=MAX_SEQUENCE_LENGTH,
            text_guidance_scale=args.guidance,
            image_guidance_scale=args.image_guidance_scale,
            cfg_range=(args.cfg_range_start, args.cfg_range_end),
            negative_prompt=args.negative_prompt,
            num_images_per_prompt=1,
            generator=generator,
            output_type="pil",
            **conditioning,
        ).images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompts_input = parser.add_mutually_exclusive_group(required=True)
    prompts_input.add_argument("--prompt", action="append", help="Prompt text. Repeat for multiple images.")
    prompts_input.add_argument("--prompts-file", type=Path, help="UTF-8 file with one prompt per line.")
    parser.add_argument("--vector-path", type=Path, help="Shared Qwen or non-shared DiT notebook vectors.pt.")
    parser.add_argument("--strength", type=float, default=0.0, help="Use 0 for the baseline.")
    parser.add_argument("--target", choices=("text", "visual", "text+visual"), default="text",
                        help="Token region. Shared Qwen vectors support text only.")
    parser.add_argument("--layers", type=int, nargs="+", help="Zero-based layers. Defaults to exported Qwen layers or all DiT layers.")
    parser.add_argument("--steer-steps", type=int, nargs="+", help="One-based DiT steps. Defaults to all steps.")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", "--text-guidance-scale", type=float, default=4.0)
    parser.add_argument("--image-guidance-scale", type=float, default=2.0)
    parser.add_argument("--cfg-range-start", type=float, default=0.0)
    parser.add_argument("--cfg-range-end", type=float, default=1.0)
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42, help="Seed reset for each prompt.")
    parser.add_argument("--output", type=Path, default=Path("outputs/steered-t2i"))
    parser.set_defaults(
        scheduler="euler", transformer_path=None, transformer_lora_path=None,
        enable_teacache=False, enable_taylorseer=False, enable_sequential_cpu_offload=False,
        enable_model_cpu_offload=False, enable_group_offload=False,
    )
    args = parser.parse_args()
    prompts = args.prompt or args.prompts_file.read_text(encoding="utf-8-sig").splitlines()
    prompts = [prompt for prompt in prompts if prompt.strip()]
    if not prompts:
        parser.error("provide at least one non-blank prompt")
    if args.strength != 0 and args.vector_path is None:
        parser.error("--vector-path is required for nonzero strength")
    if any(step < 1 or step > args.steps for step in (args.steer_steps or ())):
        parser.error("--steer-steps must be between 1 and --steps")

    layer_vectors, dit_vector = {}, None
    layers, steps = [], []
    payload = torch.load(args.vector_path, map_location="cpu", weights_only=True) if args.strength else {}
    if "vectors" in payload:
        if args.target != "text" or args.steer_steps:
            parser.error("shared Qwen steering supports --target text and no --steer-steps")
        layers = list(dict.fromkeys(args.layers or payload["source_layers"]))
        layer_vectors = {layer: payload["vectors"][layer] for layer in layers}
    elif args.strength:
        dit_vector = payload["dit_vector"]
        steps = sorted(set(args.steer_steps or range(1, args.steps + 1)))

    manifest_path = args.output / "manifest.jsonl"
    images_dir = args.output / "images"
    if manifest_path.exists() or images_dir.exists():
        parser.error(f"output already contains a manifest or images directory: {args.output}")

    accelerator = Accelerator(mixed_precision=args.dtype if args.dtype != "fp32" else "no")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    args.model_path = snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION)
    args.output.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as manifest:
        images_dir.mkdir()
        pipeline = load_pipeline(args, accelerator, dtype)
        device = accelerator.device
        layer_vectors = {layer: vector.to(device) for layer, vector in layer_vectors.items()}
        if dit_vector is not None:
            dit_vector = dit_vector.to(device)
            layers = list(dict.fromkeys(args.layers or range(len(pipeline.transformer.layers))))

        for index, prompt in enumerate(tqdm(prompts, desc="Generating images", unit="image")):
            image = generate(pipeline, device, prompt, args, layer_vectors, dit_vector, layers, steps)
            image_path = images_dir / f"{index:06d}.png"
            with image_path.open("xb") as file:
                image.save(file, format="PNG")
            record = dict(index=index, prompt=prompt, image=image_path.relative_to(args.output).as_posix())
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            manifest.flush()


if __name__ == "__main__":
    main()

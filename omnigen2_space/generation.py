"""Run text-to-image generation and capture Qwen conditioning and DiT blocks."""

import argparse
import json
from pathlib import Path

from .adapter import OmniGen2Adapter
from .capture import Capture


def save_generation(output, adapter, qwen, dit, settings, seed, image):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    qwen.save(output / "qwen_hidden_states.pt")
    dit.save(output / "dit_hidden_states.pt")
    image.save(output / "image.png")
    metadata = dict(
        adapter.metadata(), task="text_to_image", settings=settings, seed=seed,
        qwen_layers=qwen.indices, dit_layers=dit.indices, dit_steps=dit.steps,
        capture="positive prompt encoding and conditional DiT pass per selected step",
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--qwen-layers", type=int, nargs="+", default=[0, 17, 35])
    parser.add_argument("--dit-layers", type=int, nargs="+", default=[0, 15, 31])
    parser.add_argument("--capture-step", type=int, nargs="+", default=[1])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/generation"))
    args = parser.parse_args()

    adapter = OmniGen2Adapter()
    settings = adapter.prepare_generation(args.prompt, steps=args.steps, guidance=args.guidance,
                                          width=args.width, height=args.height)
    with Capture(adapter.qwen, adapter.qwen_layers, args.qwen_layers, final=True) as qwen, \
            Capture(adapter.dit, adapter.dit_layers, args.dit_layers,
                    steps=args.capture_step, denoising=True) as dit:
        image = adapter.generate(settings, seed=args.seed, step_func=dit.finish_step)
    save_generation(args.output, adapter, qwen, dit, settings, args.seed, image)
    print(args.output / "image.png")


if __name__ == "__main__":
    main()

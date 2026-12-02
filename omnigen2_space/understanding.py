"""Run image understanding and capture Qwen's prefill."""

import argparse
import json
from pathlib import Path

from .adapter import OmniGen2Adapter
from .capture import Capture


def save_understanding(output, adapter, capture, image, question, answer, max_new_tokens):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    capture.save(output / "hidden_states.pt")
    (output / "answer.txt").write_text(answer + "\n", encoding="utf-8")
    ids = capture.inputs[1]["input_ids"]
    metadata = dict(
        adapter.metadata(), task="understanding", image=str(image), question=question,
        layers=capture.indices, max_new_tokens=max_new_tokens, capture="Qwen prefill",
        image_positions=(ids == adapter.qwen.config.image_token_id).nonzero().flatten().tolist(),
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 17, 35])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/understanding"))
    args = parser.parse_args()

    adapter = OmniGen2Adapter()
    inputs = adapter.prepare_understanding(args.image, args.question)
    with Capture(adapter.qwen, adapter.qwen_layers, args.layers) as capture:
        answer = adapter.answer(inputs, max_new_tokens=args.max_new_tokens)
    save_understanding(args.output, adapter, capture, args.image, args.question,
                       answer, args.max_new_tokens)
    print(answer)


if __name__ == "__main__":
    main()

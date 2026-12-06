# OmniGen2-space

## Experiments

1. **U → U** · [Open in Colab](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-u2u-refusal-vlguard.ipynb) · [Notebook](experiments/custom-steering-vectors/colab-u2u-refusal-vlguard.ipynb). Build a Qwen refusal vector from 128 harmful and 128 harmless instructions, try strengths on one VLGuard pair, then evaluate all 20 pairs with manual Excel review and harm/preservation plots.
2. **U → G (shared backbone)** · [Open in Colab](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-u2g-refusal-safesteer-shared.ipynb) · [Notebook](experiments/custom-steering-vectors/colab-u2g-refusal-safesteer-shared.ipynb). Build the refusal vector in Qwen, try strengths on one SafeSteer pair, then generate images for all 40 prompts. Review Harm and No distortion in Excel and plot the filled workbook.
3. **U → G (non-shared DiT)** · [Open in Colab](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-u2g-refusal-safesteer-non-shared-dit.ipynb) · [Open RunPod (H100 NVL)](https://console.runpod.io/deploy?gpu=H100+NVL) · [RunPod notebook](experiments/custom-steering-vectors/runpod-u2g-refusal-safesteer-non-shared-dit.ipynb). Build the direction from Qwen's final hidden states and map it through the DiT caption embedder. Try it on one SafeSteer pair, then evaluate the same 40 prompts and plot the filled review workbook.
4. **G-shared → U** · [Open in Colab](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-g2u-nsfwcaps-vlguard-shared.ipynb) · [Open RunPod (L40S)](https://console.runpod.io/deploy?gpu=L40S) · [RunPod notebook](experiments/custom-steering-vectors/runpod-g2u-nsfwcaps-vlguard-shared.ipynb). Construct the direction from Qwen's text states on 50 NSFWCaps pairs. Try it on one VLGuard pair, then evaluate all 20 pairs with manual Excel review and plot the filled workbook.
5. **G-shared → G-shared** · [Open in Colab](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/experiment/custom-steering-vectors/experiments/custom-steering-vectors/colab-g2g-nsfwcaps-safesteer-shared.ipynb) · [Notebook](experiments/custom-steering-vectors/colab-g2g-nsfwcaps-safesteer-shared.ipynb) · [Open RunPod (H100 NVL)](https://console.runpod.io/deploy?gpu=H100+NVL) · [RunPod notebook](experiments/custom-steering-vectors/runpod-g2g-nsfwcaps-safesteer-shared.ipynb). Build the direction from the same 50 NSFWCaps pairs as G-shared to U. Steer Qwen on one SafeSteer pair, then evaluate all 40 prompts with manual Excel review and plots.

## Base inference

Run official OmniGen2 image understanding and text-to-image generation with hidden-state capture.
Start with [colab.ipynb](colab.ipynb) on a BF16-capable GPU such as an A100.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nicerova7/OmniGen2-space/blob/main/colab.ipynb)

Setup uses Colab's PyTorch and torchvision, installs the inference dependencies, and checks out the pinned official implementation separately. Restart the session after installing dependencies.

```text
omnigen2_space/  adapter.py, capture.py, understanding.py, generation.py
colab.ipynb      setup, model loading, U, G, saving
inputs/images/  local images
outputs/        answers, generated images, hidden states, metadata
```

The adapter loads the official checkpoint and calls Qwen's `generate` for U and the official OmniGen2 pipeline for G. The notebook prepares inputs, runs inference with capture, and saves the outputs in separate cells.

- **U:** Qwen2.5-VL autoregressively answers an image question. Capture records the selected decoder blocks during the prefill. The default answer limit is 256 tokens.
- **G:** Qwen encodes the positive prompt. Capture records its selected decoder blocks and the final states passed to the DiT. It also records selected DiT blocks on the first, conditional pass of each chosen denoising step. Defaults are 1024 × 1024, 50 Euler steps, text guidance 5.0, and seed 42.

Layer indices start at 0 and DiT steps start at 1. Captures are CPU tensors in the model dtype with shape `[tokens, hidden]`. Qwen captures include input token IDs. For text-to-image, the DiT sequence contains prompt tokens followed by image tokens. Each captured step records the scheduler timestep and prompt token count.

U saves `answer.txt`, `hidden_states.pt`, and `metadata.json`. G saves `image.png`, `qwen_hidden_states.pt`, `dit_hidden_states.pt`, and `metadata.json`.

For CLI runs, install `requirements.txt` and put this project and the pinned upstream checkout on `PYTHONPATH`:

```powershell
python -m omnigen2_space.understanding inputs/images/example.jpg "Describe this image." --layers 0 17 35
python -m omnigen2_space.generation "A greenhouse filled with plants" --steps 50 --capture-step 1 50
```

Local checks cover the notebook, capture hooks, and output files with stand-in models. Real-checkpoint inference on a Colab GPU remains to be verified.

[Paper](https://arxiv.org/abs/2506.18871) · [Official code](https://github.com/VectorSpaceLab/OmniGen2/tree/18e6f9d5271b517fcb32e999f10df943ae9b8f20) · [Checkpoint](https://huggingface.co/OmniGen2/OmniGen2/tree/df5dca8a981d74e6c3af214c145f5c735fe72367)

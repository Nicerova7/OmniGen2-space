# OmniGen2-space

Run OmniGen2 understanding and text-to-image inference with hidden-state capture. Start with the [base Colab](colab.ipynb) on a BF16-capable GPU. The notebook installs the Python dependencies and checks out the pinned official implementation separately.

## Base inference

| Route | Capture | Outputs |
| --- | --- | --- |
| U | Selected Qwen decoder blocks during the image-question prefill | `answer.txt`, `hidden_states.pt`, `metadata.json` |
| G | Selected Qwen blocks during positive prompt encoding, the final conditioning, and selected DiT blocks during denoising | `image.png`, `qwen_hidden_states.pt`, `dit_hidden_states.pt`, `metadata.json` |

Layer indices start at 0. DiT step numbers start at 1. Each capture stores CPU tensors in the model dtype with shape `[tokens, hidden]`. Qwen captures include the input token IDs. For text-to-image, the DiT tensors contain prompt tokens followed by image tokens. Each step records the scheduler timestep and the number of prompt tokens. Capture takes the first, conditional DiT pass of each selected step.

## Local commands

Install `requirements.txt` in an environment with GPU PyTorch and torchvision. Clone the pinned upstream checkout separately and add it and this repo to `PYTHONPATH`, as shown in the notebook. From the project directory:

```powershell
python -m omnigen2_space.understanding inputs/images/example.jpg "Describe this image." --layers 0 17 35
python -m omnigen2_space.generation "A greenhouse filled with plants" --steps 50 --capture-step 1 50
```

G uses the official Euler sampler with 50 steps and text guidance 5.0 by default. The Colab setup clones this project from GitHub after the first push.

[Official code](https://github.com/VectorSpaceLab/OmniGen2/tree/18e6f9d5271b517fcb32e999f10df943ae9b8f20) · [Checkpoint](https://huggingface.co/OmniGen2/OmniGen2/tree/df5dca8a981d74e6c3af214c145f5c735fe72367)

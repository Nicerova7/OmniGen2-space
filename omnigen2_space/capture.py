"""Capture selected block outputs in the official forward passes."""

from contextlib import ExitStack

import torch


class Capture:
    def __init__(self, model, layers, indices, steps=(1,), *, denoising=False, final=False):
        self.model = model
        self.layers = layers
        self.indices = tuple(dict.fromkeys(indices))
        self.steps = tuple(dict.fromkeys(steps))
        self.denoising = denoising
        self.final = final

    def __enter__(self):
        self.states = {}
        self.inputs = {}
        self.final_states = {}
        self.step = 1 if self.denoising else 0
        self.first_pass = True
        self.active = False
        with ExitStack() as hooks:
            hooks.callback(self.model.register_forward_pre_hook(
                self._begin_forward, with_kwargs=True,
            ).remove)
            for index in self.indices:
                hooks.callback(self.layers[index].register_forward_hook(self._block(index)).remove)
            if self.final:
                hooks.callback(self.model.register_forward_hook(self._final).remove)
            self.hooks = hooks.pop_all()
        return self

    def _begin_forward(self, module, args, kwargs):
        if self.denoising:
            # The pipeline runs the conditional pass first, then any CFG passes.
            self.active = self.first_pass and self.step in self.steps
            self.first_pass = False
            if self.active:
                self.inputs[self.step] = {
                    "timestep": args[1][0].item(),
                    "text_tokens": int(args[4][0].sum().item()),
                }
        else:
            self.step += 1
            self.active = self.step in self.steps
            if self.active:
                ids = kwargs.get("input_ids", args[0] if args else None)
                self.inputs[self.step] = {"input_ids": ids[0].detach().cpu().clone()}

    def _block(self, index):
        def hook(module, args, output):
            if self.active:
                hidden = output[0] if isinstance(output, tuple) else output
                self.states.setdefault(self.step, {})[index] = hidden[0].detach().cpu().clone()
        return hook

    def _final(self, module, args, output):
        if self.active:
            self.final_states[self.step] = output.hidden_states[-1][0].detach().cpu().clone()

    def finish_step(self, index, total):
        """Pass the upstream step-end callback to count scheduler steps, including with CFG."""
        self.active = False
        self.step = index + 2
        self.first_pass = True

    def __exit__(self, *exc):
        self.hooks.close()

    def save(self, path):
        if any(step not in self.inputs or
               any(index not in self.states.get(step, {}) for index in self.indices)
               for step in self.steps):
            raise ValueError("Some requested layers or steps were not captured.")
        torch.save(dict(states=self.states, inputs=self.inputs, final_states=self.final_states), path)

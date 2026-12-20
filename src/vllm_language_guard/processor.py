"""vLLM Model Runner V2 adapter. Keep CUDA imports out of the frontend."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

from .policy import has_tool_result, policy, user_text

logger = logging.getLogger(__name__)


def _options(params):
    return getattr(params, "extra_args", None) or {}


def _mode(params, combined):
    args = _options(params)
    if not isinstance(args, dict):
        raise ValueError("Expected an object for vllm_xargs")
    mode = args.get("language_guard", args.get("script_guard", "auto"))
    if "script_guard" in args and args["script_guard"] != mode:
        raise ValueError("Conflicting language_guard and script_guard options")
    if mode not in ("auto", "ru", "off") and not (combined and mode == "stock"):
        raise ValueError("Invalid language_guard mode")
    return mode


class LanguageGuard(LogitsProcessor):
    """Standalone guard. No checkpoint Python modules are imported."""

    combined = False

    @classmethod
    def validate_params(cls, sampling_params):
        _mode(sampling_params, cls.combined)

    def __init__(self, vllm_config, req_states):
        import numpy as np
        import torch

        from .vocabulary import load_vocabulary

        mc = vllm_config.model_config
        tokenizer = getattr(mc, "tokenizer", None)
        directory = tokenizer if tokenizer and Path(tokenizer).is_dir() else mc.model
        self.table = load_vocabulary(directory, req_states.vocab_size)
        self.states = req_states
        device = req_states.device
        capacity = req_states.max_num_reqs
        self.ids = torch.as_tensor(self.table.ids, device=device)
        self.groups = torch.as_tensor(self.table.groups, device=device)
        self.exempt = torch.zeros(
            (capacity, (self.table.n_groups + 7) // 8), dtype=torch.uint8, device=device
        )
        self.flags = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.host = np.zeros(capacity, dtype=np.uint8)
        self.pending = {}
        self.stock = None
        logger.info(
            "Language Guard ready (%d token IDs, combined=%s)", self.ids.numel(), self.combined
        )

    def add_request(self, req_idx, sampling_params):
        mode = _mode(sampling_params, self.combined)
        # Recycled slots may have held a literal exception from another request.
        self.host[req_idx] = 0
        self.pending[req_idx] = (mode, sampling_params)
        return mode != "off"

    def _classify_slot(self, slot, mode):
        import numpy as np
        import torch

        if mode in ("stock", "off"):
            return 0
        if mode == "ru":
            return 1
        length = int(self.states.prompt_len.np[slot])
        history = self.states.all_token_ids.gpu
        if not 0 <= length <= history.shape[1]:
            raise ValueError("Invalid committed prompt length")
        # A single host copy on admission. Never read a previous output tail.
        prompt = history[slot, :length].cpu().numpy()
        table = self.table
        flag = policy(user_text(prompt, table.tokens, table.hints))
        if (
            flag == 1
            and has_tool_result(prompt)
            and (np.take(table.hints, prompt, mode="clip") & 2).any()
        ):
            flag = 3
        if flag in (2, 3):
            bitmap = torch.from_numpy(table.exemptions(prompt))
            self.exempt[slot].copy_(bitmap)
        return flag

    def apply_staged_writes(self):
        for slot, (mode, params) in self.pending.items():
            self.exempt[slot].zero_()
            flag = self._classify_slot(slot, mode)
            self.host[slot] = max(flag, 0)
            self.flags[slot] = max(flag, 0)
            if self.stock is not None:
                # The optional companion reads only extra_args. Never mutate the
                # shared SamplingParams object or access the companion's internals.
                choice = "off" if flag < 0 else ("auto" if mode == "stock" else mode)
                args = dict(_options(params), script_guard=choice)
                self.stock.add_request(slot, SimpleNamespace(extra_args=args))
        self.pending.clear()
        if self.stock is not None:
            self.stock.apply_staged_writes()

    def apply(self, logits, ctx):
        if self.stock is not None:
            logits = self.stock.apply(logits, ctx)
        active = self.host[ctx.idx_mapping_np]
        if not active.any() or not logits.shape[0]:
            return logits
        if logits.stride(1) != 1 or logits.shape[0] != ctx.expanded_idx_mapping.numel():
            raise ValueError("Unexpected logits layout for V2")
        from .kernels import arguments, suppress_cjk

        per_row = bool((active == 3).any())
        modes = arguments(ctx, self.states, self.flags) if per_row else self.flags
        suppress_cjk(
            logits, ctx.expanded_idx_mapping, modes, self.ids, self.groups, self.exempt, per_row
        )
        return logits


class WithScriptGuard(LanguageGuard):
    """Retain a separately installed Qwen4 ScriptGuard on ordinary turns."""

    combined = True

    @classmethod
    def validate_params(cls, sampling_params):
        super().validate_params(sampling_params)
        from script_guard import ScriptGuard

        ScriptGuard.validate_params(sampling_params)

    def __init__(self, vllm_config, req_states):
        from script_guard import ScriptGuard

        super().__init__(vllm_config, req_states)
        self.stock = ScriptGuard(vllm_config, req_states)

"""Stateful XH2 execution. One engine owns one device and serves one request at a time."""

from dataclasses import dataclass

import numpy as np

if __package__:
    from .m50_runtime import get_runtime
    from .mtp import DraftModel
    from .sampling import Sampler, Sampling
else:
    from m50_runtime import get_runtime
    from mtp import DraftModel
    from sampling import Sampler, Sampling


@dataclass
class Stats:
    cached: int = 0
    drafted: int = 0
    accepted: int = 0


@dataclass
class Checkpoint:
    ids: list
    logits: np.ndarray
    states: list
    cache_blocks: list


class QwenEngine:
    def __init__(
        self, model, device, *, mtp=True, projector=None, on_load=None, managed_kv=False
    ):
        runtime = get_runtime()
        self.device = device
        self.embedding = model.embedding
        self.context = model.info["context_length"]
        if model.info.get("name") not in (
            "qwen3.5_decode",
            "qwen3.5-0.8b_decode",
            "qwen3_decode",
            "qwen3_30b_a3b_decode",
            "qwen3.6-27b_decode",
            "qwen3-vl_decode",
        ):
            raise ValueError("Unsupported XH2 graph. See README for tested GGUF builds")
        backend = getattr(runtime, "BACKEND", "Xh2HalBackend")
        if not 0 <= device < runtime.get_device_num(backend):
            raise ValueError(f"Unavailable XH2 device {device}")
        self.plan = None
        if managed_kv:
            if not hasattr(runtime.Buffer, "allocate"):
                raise ValueError(
                    "Managed KV requires the driver backend or a recent native extension"
                )
            if __package__:
                from .runtime_plan import bind_pair, plan_pair
            else:
                from runtime_plan import bind_pair, plan_pair
            self.plan = plan_pair(model.path)
            if on_load is not None:
                on_load("plan")
        self.devices = runtime.DevManager([device], backend)
        self.weights = runtime.WeightManager(self.devices)

        def load(name, shared_inputs=()):
            option = runtime.Option(self.weights)
            option.set_model_offset(*model.files[name])
            option.enable_host_lazy_loading(True)
            if shared_inputs:
                option.set_dummy_tensors(shared_inputs)
            module = runtime.load(str(model.path), option)
            if on_load is not None:
                on_load(name)
            return module

        planned = list(self.plan["slots"]) if managed_kv else []
        self.prefill = load("prefill.hmm", planned)
        self.runtime_name = type(self.prefill).__module__
        names = [
            self.prefill.get_input_name(i) for i in range(self.prefill.get_num_inputs())
        ]
        kv = [name for name in names if name.startswith("model_layers_")]
        batch, self.chunk, width = self.prefill.get_input_info("input_1").shape
        if batch != 1 or width != self.embedding.shape[1] or not kv:
            raise ValueError("Incompatible Qwen embedding or KV cache layout")
        if managed_kv and set(kv) != set(planned):
            raise ValueError("Prefill cache names differ from HMM")
        self.decode = load("decoder.hmm", kv)
        if managed_kv:
            bind_pair(runtime, device, self.plan, self.prefill, self.decode)
            if on_load is not None:
                on_load("arena")
        lanes, self.block, _ = self.decode.get_input_info("input_1").shape
        for lane in range(1, lanes):
            for key in ("current_length", "valid_length"):
                self.decode.set_input(f"{key}_batch{lane}", np.zeros(1, np.int32))
        self.draft = (
            DraftModel(load, self.embedding) if self.block > 1 and mtp else None
        )
        self.has_mask = "linear_attn_mask" in names
        self.has_positions = "time_position_ids" in names
        self.has_vision = "deepstack_visual_embed_0" in names
        self.vision = None
        if projector:
            if not self.has_vision:
                raise ValueError("This model does not accept a visual projector")
            if __package__:
                from .vision import Vision
            else:
                from vision import Vision

            self.vision = Vision(projector, self.devices, width)
        self.states = {}
        self.row_caches = []
        for name in kv:
            tensor = self.prefill.get_dev_input(name)
            if not managed_kv:
                self.decode.set_dev_input(name, tensor)
            # Explicit FlashAttention stores K in the same row layout as V.
            # The original transposed K has no contiguous token rows.
            if "_vcache_input" in name or (
                "_kcache_input" in name
                and tensor.info.stride[2] > tensor.info.stride[3]
            ):
                self.row_caches.append(tensor)
        outputs = {
            self.prefill.get_output_name(i)
            for i in range(self.prefill.get_num_outputs())
        }
        for name in names:
            if not name.startswith(("past_conv_cache_", "past_recurrent_state_")):
                continue
            output = name.replace("past_conv_cache", "conv_cache_out").replace(
                "past_recurrent_state", "recurrent_state_out"
            )
            state = self.prefill.get_dev_input(name)
            if output in outputs:
                self.prefill.set_dev_output(output, state)
            self.decode.set_dev_input(name, state)
            if self.block == 1:
                self.decode.set_dev_output(output, state)
            self.states[output] = state
        self.decode_frame = None
        if (
            self.has_positions
            and self.has_mask
            and not self.has_vision
            and self.block == 1
            and hasattr(runtime, "DecodeFrame")
        ):
            self.decode_frame = runtime.DecodeFrame.create(self.decode, self.embedding)
        self.checkpoints = {}
        self.stats = Stats()

    device_greedy = False

    def enable_device_greedy(self, kernel):
        if self.decode_frame is None or not hasattr(self.decode_frame, "bind_selector"):
            raise ValueError("Device greedy requires a driver Qwen3.5-0.8B text frame")
        self.decode_frame.bind_selector(kernel)
        self.device_greedy = True

    def _run(self, module, tokens, start, visual=None):
        count = len(tokens)
        inputs = np.zeros(module.get_input_info("input_1").shape, dtype=np.float16)
        length = inputs.shape[1]
        inputs[0, :count] = self.embedding[tokens]
        if self.has_vision:
            features = np.zeros((3, *inputs.shape), dtype=np.float16)
            if visual:
                visual.fill(start, inputs, features)
            for index, feature in enumerate(features):
                module.set_input(f"deepstack_visual_embed_{index}", feature)
        module.set_input("input_1", inputs)
        if self.has_positions:
            pos = np.arange(start, start + length, dtype=np.int32)
            positions = visual.positions(pos) if visual else (pos, pos, pos)
            # The graph spells its vertical position input "hight".
            for axis, values in zip(("time", "hight", "width"), positions):
                name = axis + "_position_ids"
                module.set_input(
                    name, values.reshape(module.get_input_info(name).shape)
                )
        module.set_input("valid_length", np.array([start], dtype=np.int32))
        module.set_input("current_length", np.array([count], dtype=np.int32))
        if self.has_mask:
            mask = np.zeros((1, length), dtype=np.float16)
            mask[0, :count] = 1
            module.set_input("linear_attn_mask", mask)
        module.run(sync=True)

    def _save(self, ids, logits):
        # Protect packed rows in the incomplete block from subsequent decoding.
        blocks = []
        if len(ids) % self.chunk:
            for tensor in self.row_caches:
                info = tensor.info
                size = self.chunk * info.stride[2]
                for head in range(info.shape[1]):
                    offset = head * info.stride[1] + len(ids) // self.chunk * size
                    data = np.empty(size, dtype=np.uint8)
                    tensor.buffer().copy_to_host(data, offset)
                    blocks.append((tensor, offset, data))
        states = [state.clone() for state in self.states.values()]
        self.checkpoints[len(ids)] = Checkpoint(ids, logits, states, blocks)

    def prefix_length(self, ids):
        for length in sorted(self.checkpoints, reverse=True):
            if ids[:length] == self.checkpoints[length].ids:
                return length
        return 0

    def _prompt(self, ids, cache, visual):
        cache = cache and self.block == 1 and visual is None
        start = self.prefix_length(ids) if cache else 0
        self.stats.cached = start
        if start:
            checkpoint = self.checkpoints[start]
            logits = checkpoint.logits
            for tensor, offset, data in checkpoint.cache_blocks:
                tensor.buffer().copy_from_host(data, offset)
            for saved, state in zip(checkpoint.states, self.states.values()):
                saved.copy_to(state)
        else:
            for state in self.states.values():
                state.set_zero()
        # Keep at most the last full block boundary and the complete prompt.
        boundary = (len(ids) - 1) // self.chunk * self.chunk
        keep = {boundary, len(ids)}
        self.checkpoints = {
            n: v for n, v in self.checkpoints.items() if n <= start and n in keep
        }
        anchor = None
        offset = start
        while offset < len(ids):
            end = min((offset // self.chunk + 1) * self.chunk, len(ids))
            tokens = ids[offset:end]
            self._run(self.prefill, tokens, offset, visual)
            if self.draft:
                hidden = self.prefill.get_output("post_norm_hidden").numpy()
                anchor = self.draft.prime(tokens, hidden, offset, anchor)
            if end == len(ids) or (cache and end == boundary):
                rows = self.prefill.get_output("logits").numpy()[0]
                logits = rows[min(len(tokens), len(rows)) - 1].copy()
                if cache:
                    self._save(ids[:end], logits)
            offset = end
        return logits, anchor

    def _verify(self, token, anchor, start, sampler, remaining, stop_ids):
        # All visible tokens come from the target sampler. Only consecutive
        # agreements advance the verify graph past its first input position.
        count = min(self.block - 1, remaining)
        proposals = (
            self.draft.propose(token, anchor, start, count) if self.draft else []
        )
        self.stats.drafted += len(proposals)
        self._run(self.decode, [token, *proposals], start)
        rows = self.decode.get_output("logits").numpy()[0]
        accepted = 0
        next_tokens = []
        for i in range(len(proposals) + 1):
            prediction = sampler.sample(rows[i])
            next_tokens.append(prediction)
            if (
                prediction in stop_ids
                or len(next_tokens) == remaining
                or i == len(proposals)
                or prediction != proposals[i]
            ):
                break
            accepted += 1
        self.stats.accepted += accepted
        for name, state in self.states.items():
            self.decode.get_dev_output(f"{name}_{accepted}").copy_to(state)
        if (
            self.draft
            and next_tokens[-1] not in stop_ids
            and len(next_tokens) < remaining
        ):
            hidden = self.decode.get_output("post_norm_hidden").numpy()
            if accepted == self.block - 1:
                self.draft.advance(
                    proposals[-1],
                    hidden[:, accepted - 1 : accepted],
                    start + accepted - 1,
                )
            anchor = hidden[:, accepted : accepted + 1].copy()
        return next_tokens, anchor

    def generate(
        self,
        ids,
        stop_ids,
        limit,
        *,
        settings=Sampling(),
        cache=False,
        visual=None,
        greedy_exclude=(),
    ):
        if not ids or limit < 1 or len(ids) + limit + self.block - 1 > self.context:
            raise ValueError(
                f"Invalid input or generation length for context {self.context}"
            )
        self.stats = Stats()
        sampler = Sampler(settings)
        select = self.device_greedy and visual is None and sampler.plain_greedy
        choose = sampler.sample
        if greedy_exclude:
            from .sampling import greedy

            if self.block != 1 or select or not sampler.plain_greedy:
                raise ValueError("Exclusions require single-token CPU greedy selection")

            def choose(scores):
                return greedy(scores, exclude=greedy_exclude)

        logits, anchor = self._prompt(ids, cache, visual)
        pending = [choose(logits)]
        start = len(ids)
        remaining = limit
        while remaining:
            for token in pending:
                if token in stop_ids:
                    return
                yield token
                remaining -= 1
                if not remaining:
                    return
            if self.block > 1:
                pending, anchor = self._verify(
                    token, anchor, start, sampler, remaining, stop_ids
                )
                start += len(pending)
            elif select:
                pending = [self.decode_frame.greedy_step(token, start)]
                start += 1
            else:
                if self.decode_frame is not None and visual is None:
                    scores = self.decode_frame.step(token, start)
                else:
                    self._run(self.decode, [token], start, visual)
                    scores = self.decode.get_output("logits").numpy()[0]
                pending = [choose(scores)]
                start += 1

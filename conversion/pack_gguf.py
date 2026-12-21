"""Build XH2 Qwen text GGUF v3 files from compiled graphs and HF assets."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import mmap
from pathlib import Path
import struct
import tempfile

from inference.hmm import inspect_model
from inference.hmm_weights import map_weights
from inference.houmo_gguf import _directory


# GGUF v3 value types. Embedded files are one-dimensional GGML_TYPE_I8 tensors.
U32, I32, F32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
ALIGNMENT = 32
ARCH = {"qwen3_5": "qwen35", "qwen3_moe": "qwen3moe", "qwen3_5_moe": "qwen35moe"}
ASSETS = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "chat_template.jinja",
)


def _string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _value(kind, value):
    if kind == STRING:
        return _string(value)
    if kind == ARRAY:
        element, items = value
        out = bytearray(struct.pack("<IQ", element, len(items)))
        for item in items:
            out.extend(_value(element, item))
        return out
    return struct.pack({U32: "<I", I32: "<i", F32: "<f", BOOL: "<?"}[kind], value)


def _header(metadata, sizes):
    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(sizes), len(metadata)))
    for key, (kind, value) in metadata.items():
        out.extend(_string(key))
        out.extend(struct.pack("<I", kind))
        out.extend(_value(kind, value))
    offset = 0
    for name, size in sizes.items():
        if size <= 0:
            raise ValueError(f"Empty asset {name}")
        out.extend(_string(name))
        out.extend(struct.pack("<IQIQ", 1, size, 24, offset))
        offset += size + (-size % ALIGNMENT)
    out.extend(bytes(-len(out) % ALIGNMENT))
    return out


def _load(path):
    return json.loads(path.read_bytes())


def _tokenizer(hf, cfg, generation, arch):
    tokenizer = _load(hf / "tokenizer.json")
    settings = _load(hf / "tokenizer_config.json")
    model = tokenizer["model"]
    if model["type"] != "BPE":
        raise ValueError("Expected a Qwen BPE tokenizer")
    count = cfg["vocab_size"]
    vocab = model["vocab"]
    if not 0 < len(vocab) <= count <= 1_000_000:
        raise ValueError("Invalid vocabulary size")
    tokens = [None] * count
    types = [5] * count
    ids = {}

    def put(word, i, kind):
        if not isinstance(i, int) or not 0 <= i < count:
            raise ValueError("Token outside embedding vocabulary")
        if tokens[i] not in (None, word) or ids.get(word, i) != i:
            raise ValueError(f"Conflicting token at index {i}")
        tokens[i], types[i], ids[word] = word, kind, i

    for word, i in vocab.items():
        put(word, i, 1)

    def add(i, entry):
        word = entry["content"]
        control = entry.get("special", False) or (
            word.startswith("<|") and word.endswith("|>")
        )
        put(word, i, 3 if control else 4)

    for entry in tokenizer.get("added_tokens", []):
        add(entry["id"], entry)
    for i, entry in settings.get("added_tokens_decoder", {}).items():
        add(int(i), entry)
    for i, word in enumerate(tokens):
        if word is None:
            tokens[i] = f"[PAD{i}]"
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    if not merges:
        raise ValueError("Missing tokenizer merges")
    fields = {
        "model": (STRING, "gpt2"),
        "pre": (STRING, "qwen2" if arch == "qwen3moe" else "qwen35"),
        "tokens": (ARRAY, (STRING, tokens)),
        "token_type": (ARRAY, (I32, types)),
        "merges": (ARRAY, (STRING, merges)),
    }
    for key, dest in (("eos", "eos"), ("pad", "padding"), ("bos", "bos")):
        word = settings.get(key + "_token")
        if isinstance(word, dict):
            word = word["content"]
        token_id = (
            ids[word]
            if word is not None
            else generation.get(key + "_token_id", cfg.get(key + "_token_id"))
        )
        if isinstance(token_id, list) and token_id:
            token_id = token_id[0]
        if token_id is None and key == "bos":
            continue
        if (
            not isinstance(token_id, int)
            or not 0 <= token_id < count
            or types[token_id] == 5
        ):
            raise ValueError(f"Missing or invalid special token {key}")
        fields[dest + "_token_id"] = (U32, token_id)
    if "add_bos_token" in settings:
        fields["add_bos_token"] = (BOOL, settings["add_bos_token"])
    result = {"tokenizer.ggml." + k: v for k, v in fields.items()}
    template = hf / "chat_template.jinja"
    chat = (
        template.read_bytes().decode()
        if template.is_file()
        else settings.get("chat_template")
    )
    if isinstance(chat, str) and chat:
        result["tokenizer.chat_template"] = (STRING, chat)
    return result


def _metadata(hf, cfg, arch, info, name, size_label, basename):
    generation = hf / "generation_config.json"
    gen = _load(generation) if generation.is_file() else {}
    meta = {"general.architecture": (STRING, arch), "general.type": (STRING, "model")}
    for key, field, kind in (
        ("top_k", "top_k", I32),
        ("top_p", "top_p", F32),
        ("temperature", "temp", F32),
    ):
        if key in gen:
            meta["general.sampling." + field] = (kind, gen[key])
    meta["general.name"] = (STRING, name)
    if basename:
        meta["general.basename"] = (STRING, basename)
    if size_label:
        meta["general.size_label"] = (STRING, size_label)

    def arch_field(key, value, kind=U32):
        meta[arch + "." + key] = (kind, value)

    arch_field("block_count", cfg["num_hidden_layers"])
    arch_field("context_length", cfg["max_position_embeddings"])
    arch_field("embedding_length", cfg["hidden_size"])
    if "intermediate_size" in cfg:
        arch_field("feed_forward_length", cfg["intermediate_size"])
    arch_field("attention.head_count", cfg["num_attention_heads"])
    arch_field("attention.head_count_kv", cfg["num_key_value_heads"])
    rope = cfg.get("rope_parameters", cfg)
    if arch.startswith("qwen35"):
        sections = rope["mrope_section"]
        if len(sections) not in (3, 4):
            raise ValueError("Expected three or four RoPE sections")
        arch_field(
            "rope.dimension_sections",
            (I32, sections + [0] * (4 - len(sections))),
            ARRAY,
        )
    arch_field("rope.freq_base", rope["rope_theta"], F32)
    arch_field("attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"], F32)
    if arch.endswith("moe"):
        arch_field("expert_count", cfg["num_experts"])
        arch_field("expert_used_count", cfg["num_experts_per_tok"])
    arch_field("attention.key_length", cfg["head_dim"])
    arch_field("attention.value_length", cfg["head_dim"])
    meta["general.file_type"] = (U32, 2)
    meta["is_hmm"] = (BOOL, True)
    meta["hmm.info"] = (STRING, json.dumps(info))
    if arch.endswith("moe"):
        arch_field("expert_feed_forward_length", cfg["moe_intermediate_size"])
    if "shared_expert_intermediate_size" in cfg:
        arch_field(
            "expert_shared_feed_forward_length", cfg["shared_expert_intermediate_size"]
        )
    if arch.startswith("qwen35"):
        arch_field("ssm.conv_kernel", cfg["linear_conv_kernel_dim"])
        arch_field("ssm.state_size", cfg["linear_key_head_dim"])
        arch_field("ssm.group_count", cfg["linear_num_key_heads"])
        arch_field("ssm.time_step_rank", cfg["linear_num_value_heads"])
        arch_field(
            "ssm.inner_size",
            cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"],
        )
        arch_field("full_attention_interval", cfg["full_attention_interval"])
        arch_field(
            "rope.dimension_count", int(cfg["head_dim"] * rope["partial_rotary_factor"])
        )
    meta["general.quantization_version"] = (U32, 2)
    meta.update(_tokenizer(hf, cfg, gen, arch))
    return meta


def _graph_info(path, cfg, *, prefill, mtp):
    graph = inspect_model(path)
    if "models" in graph:
        devices = len(graph["devices"])
        children = list(graph["models"].values())
        inputs = [t["info"] for t in graph["input"]]
        outputs = [t["info"] for t in graph["output"]]
    else:
        devices = 1
        children = [graph]
        inputs, outputs = graph["input"], graph["output"]
    name = "next_token_embedding" if mtp else "input_1"
    input_map = {t["name"]: t for t in inputs}
    shape = input_map.get(name, {}).get("shape", [])
    logits = {t["name"]: t["shape"] for t in outputs}.get("logits", [])
    if (
        len(shape) != 3
        or input_map[name]["dtype"] != "FLOAT16"
        or len(input_map) != len(inputs)
        or shape[-1] != cfg["hidden_size"]
        or len(logits) != 3
        or logits[-1] != cfg["vocab_size"]
        or shape[0] != logits[0]
    ):
        raise ValueError(f"Graph and embedding/logits dimensions differ in {path.name}")
    # A first-block experiment can have the same embedding/logits dimensions as
    # a full graph. Count the KV pairs on the external interface, per lane.
    interval = cfg.get("full_attention_interval", 1)
    if interval < 1:
        raise ValueError("Invalid attention interval")
    expected = (1 if mtp else cfg["num_hidden_layers"] // interval) * shape[0]
    contexts = set()
    layout = {}
    for axis, long_axis in (("k", "key"), ("v", "value")):
        if mtp:
            caches = [t for t in inputs if t["name"] == f"past_{long_axis}_cache"]
        else:
            caches = [t for t in inputs if f"_{axis}cache_input" in t["name"]]
        if len(caches) != expected or not expected:
            raise ValueError(f"Unexpected {axis.upper()} cache count in {path.name}")
        for cache in caches:
            layout[cache["name"]] = cache
            dims = cache["shape"]
            if (
                len(dims) != 4
                or dims[1] != cfg["num_key_value_heads"]
                or dims[-1] != cfg["head_dim"]
            ):
                raise ValueError(f"Invalid KV layout in {path.name}")
            contexts.add(dims[2])
    info = children[0]["info"]
    flash = set()
    for child in children:
        current = child["info"]
        attrs = json.loads(current.get("custom_msg") or "{}")
        if any(
            current[k] != info[k] for k in ("core_num", "version", "name", "batch_num")
        ):
            raise ValueError("Inconsistent HMMS children")
        if (
            attrs.get("is_prefill", prefill) != prefill
            or attrs.get("ndevice", devices) != devices
            or attrs.get("llm_batch", shape[0]) != shape[0]
        ):
            raise ValueError(f"Incompatible phase, devices or lanes in {path.name}")
        if attrs.get("context_length"):
            contexts.add(attrs["context_length"])
        if "flash_attention" in attrs:
            flash.add(bool(attrs["flash_attention"]))
    if (
        len(contexts) != 1
        or not 0 < next(iter(contexts)) <= cfg["max_position_embeddings"]
        or len(flash) > 1
    ):
        raise ValueError(
            f"Missing or inconsistent context or attention settings in {path.name}"
        )
    descriptor = dict(
        target="xh2",
        batch=info["batch_num"],
        core_num=info["core_num"],
        device_num=devices,
        context_length=contexts.pop(),
        name=info["name"],
        size="",
        flash_attention=flash.pop() if flash else None,
        version=info["version"],
    )
    return descriptor, layout


def _embedding(source, folder, cfg):
    shape = (cfg["vocab_size"], cfg["hidden_size"])
    expected = struct.pack("<4I", 2, *shape, 1)
    if source.suffix == ".pt":
        import torch

        tensor = torch.load(source, map_location="cpu", weights_only=True)
        if isinstance(tensor, dict):
            tensor = tensor["weight"]
        if (
            not isinstance(tensor, torch.Tensor)
            or tuple(tensor.shape) != shape
            or not tensor.is_floating_point()
        ):
            raise ValueError(
                "Expected a floating-point token embedding matching the config"
            )
        source = folder / "quant_embedding.bin"
        with source.open("xb") as out:
            out.write(expected)
            for block in tensor.detach().split(4096):
                block.half().numpy().astype("<f2", copy=False).tofile(out)
    with source.open("rb") as f:
        if (
            f.read(16) != expected
            or source.stat().st_size != 16 + 2 * shape[0] * shape[1]
        ):
            raise ValueError("Expected a matching XH2 FP16 embedding")
    return source


def _write_gguf(output, meta, files):
    sizes = {name: path.stat().st_size for name, path in files.items()}
    header = _header(meta, sizes)
    digests = {}
    stream = output.open("xb")
    try:
        with stream:
            stream.write(header)
            for name, path in files.items():
                digest = hashlib.sha256()
                with path.open("rb") as src:
                    start = stream.tell()
                    while block := src.read(4 << 20):
                        stream.write(block)
                        digest.update(block)
                    if stream.tell() - start != sizes[name]:
                        raise ValueError(f"Size changed during packaging: {name}")
                stream.write(bytes(-sizes[name] % ALIGNMENT))
                digests[name] = digest.digest()
        with (
            output.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            info, entries = _directory(data, inspection=True)
            if data[: len(header)] != header or entries.keys() != files.keys():
                raise ValueError("GGUF directory verification failed")
            for name, (start, size) in entries.items():
                digest = hashlib.sha256()
                for i in range(0, size, 4 << 20):
                    digest.update(data[start + i : start + min(i + (4 << 20), size)])
                if digest.digest() != digests[name]:
                    raise ValueError(f"GGUF member mismatch: {name}")
            return info
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def pack(
    hf,
    prefill,
    decoder,
    embedding,
    output,
    *,
    prefill_mtp=None,
    decoder_mtp=None,
    strip=False,
    name=None,
    size_label=None,
    basename=None,
    timestamp=None,
    flash_attention=None,
):
    """Create and verify a standalone package. Never replace an existing output."""
    if output.exists():
        raise FileExistsError(output)
    config = _load(hf / "config.json")
    cfg = config.get("text_config", config)
    arch = ARCH.get(config["model_type"])
    if not arch:
        raise ValueError(f"Unsupported Qwen model type {config['model_type']}")
    if bool(prefill_mtp) != bool(decoder_mtp):
        raise ValueError("Supply both MTP graphs")
    files = {}
    info = None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for suffix, pre, dec in (
            ("", prefill, decoder),
            ("_mtp", prefill_mtp, decoder_mtp),
        ):
            if not pre:
                continue
            first, pre_kv = _graph_info(pre, cfg, prefill=True, mtp=bool(suffix))
            second, dec_kv = _graph_info(dec, cfg, prefill=False, mtp=bool(suffix))
            if info is None:
                info = second
            for item in (first, second):
                for key in (
                    "batch",
                    "core_num",
                    "device_num",
                    "context_length",
                    "flash_attention",
                    "version",
                ):
                    if item[key] != info[key]:
                        raise ValueError(f"Inconsistent graph setting: {key}")
            # A b4 decoder has extra lanes, but lane zero must reuse prefill KV.
            if any(dec_kv.get(key) != value for key, value in pre_kv.items()):
                raise ValueError("Inconsistent prefill and decode KV layouts")
            dest = folder / f"decoder{suffix}.hmm" if strip else None
            map_weights(pre, dec, strip=dest)
            files[f"prefill{suffix}.hmm"] = pre
            files[f"decoder{suffix}.hmm"] = dest or dec
        if info["flash_attention"] is None:
            if flash_attention is None:
                raise ValueError(
                    "Graph lacks attention metadata, specify --flash-attention or --no-flash-attention"
                )
            info["flash_attention"] = flash_attention
        elif flash_attention is not None and info["flash_attention"] != flash_attention:
            raise ValueError("Conflicting attention metadata")
        info["convert_time"] = timestamp or datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        meta = _metadata(
            hf, cfg, arch, info, name or info["name"], size_label, basename
        )
        files = {"quant_embedding.bin": _embedding(embedding, folder, cfg), **files}
        files["decoder.hmm"] = files.pop("decoder.hmm")
        files.update({key: hf / key for key in ASSETS if (hf / key).is_file()})
        return _write_gguf(output, meta, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hf", "prefill", "decoder", "embedding", "outfile"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("prefill-mtp", "decoder-mtp"):
        parser.add_argument("--" + arg, type=Path)
    for arg in ("name", "size-label", "basename", "timestamp"):
        parser.add_argument("--" + arg)
    parser.add_argument("--flash-attention", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--strip",
        action="store_true",
        help="Remove shared weights with the independent HMM writer",
    )
    opts = vars(parser.parse_args())
    try:
        result = pack(output=opts.pop("outfile"), **opts)
    except (OSError, ValueError, KeyError, ImportError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

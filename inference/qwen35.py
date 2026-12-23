"""Run a single prompt, interactive chat, or a resident M50 chat service."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from chat import Chat, Completion, image_part
from chat import encode_prompt as encode_prompt
from engine import QwenEngine
from houmo_gguf import HoumoGGUF
from sampling import Sampling

Qwen35 = QwenEngine


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, help="Single-device Houmo GGUF")
    parser.add_argument(
        "--device", default="0", help="Device ID or comma-separated pool for --serve"
    )
    parser.add_argument("-n", "--max-tokens", type=int, default=128)
    parser.add_argument("--mmproj", help="Qwen3-VL 448x448 projector GGUF")
    parser.add_argument("--image", type=Path, help="JPEG or PNG for the first CLI turn")
    parser.add_argument(
        "--no-mtp", action="store_true", help="Disable draft proposals for Qwen3.6"
    )
    parser.add_argument(
        "--device-greedy",
        action="store_true",
        help="Use the generated Qwen3.5-0.8B greedy selector on the driver backend",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt reuse")
    parser.add_argument(
        "--managed-kv",
        action="store_true",
        help="Plan KV memory and share one stream per engine (driver or native)",
    )
    parser.add_argument(
        "--astra",
        choices=("fast", "overlap", "direct"),
        help="Opt into Astra decoding on the adapted Qwen3 MoE 16K b1 graph",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--serve", action="store_true")
    modes.add_argument("--chat", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8081, type=int)
    parser.add_argument("--alias", help="Model ID for the HTTP API")
    parser.add_argument(
        "--stream", action="store_true", help="Print CLI output incrementally"
    )
    parser.add_argument("--system")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--repeat-penalty", type=float, default=1)
    parser.add_argument("--presence-penalty", type=float, default=0)
    parser.add_argument("--frequency-penalty", type=float, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("prompt", nargs="?")
    args = parser.parse_args()
    try:
        args.devices = [int(d) for d in args.device.split(",")]
        args.sampling = Sampling(
            **{name: getattr(args, name) for name in vars(Sampling())}
        )
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error("Expected distinct nonnegative device IDs")
    if not args.serve and len(args.devices) > 1:
        parser.error("Multiple devices require --serve")
    if args.serve and (args.prompt or args.image or args.system):
        parser.error("Supply messages in HTTP requests when using --serve")
    if args.image and not args.mmproj:
        parser.error("--image requires --mmproj")
    if args.max_tokens < 1 or not (
        args.chat or args.serve or (args.prompt or "").strip()
    ):
        parser.error(
            "Provide a prompt or select --chat or --serve, and a positive token limit"
        )
    return args


def conversation(engine, chat, args):
    messages = [{"role": "system", "content": args.system}] if args.system else []
    initial = len(messages)
    text = args.prompt
    image = args.image
    while True:
        if text is None:
            try:
                text = input("> ").strip()
            except EOFError:
                return
            if text == "/exit":
                return
            if text == "/clear":
                del messages[initial:]
                text = None
                continue
        content = text
        if image:
            content = [image_part(image.read_bytes()), {"type": "text", "text": text}]
        user = {"role": "user", "content": content}
        try:
            prompt = chat.prepare([*messages, user], args.max_tokens)
        except ValueError as exc:
            if not args.chat:
                raise
            print(f"{exc} (/clear resets history)", file=sys.stderr)
            text = None
            continue
        result = Completion(
            chat,
            prompt,
            args.max_tokens,
            args.sampling,
            cache=args.chat and not args.no_cache,
        )
        chunks = []
        for part in result.stream(engine):
            chunks.append(part)
            if args.stream or args.chat:
                print(part, end="", flush=True)
        answer = "".join(chunks)
        print("" if args.stream or args.chat else answer)
        print(json.dumps({**result.timings(), "stop": result.reason}), file=sys.stderr)
        if not args.chat:
            return
        if answer.strip():
            messages.extend([user, {"role": "assistant", "content": answer}])
        image = None
        text = None


def main():
    args = parse_args()
    started = perf_counter()
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    args.alias = args.alias or model.path.stem
    engines = []
    for device in args.devices:
        if args.astra:
            from astra import Astra

            engine = Astra(
                model,
                device,
                mode=args.astra,
                managed_kv=args.managed_kv,
                mtp=not args.no_mtp,
                projector=args.mmproj,
            )
            if not engine.supported:
                raise ValueError("Astra requires the adapted Qwen3 MoE 16K b1 graph")
        else:
            engine = QwenEngine(
                model,
                device,
                mtp=not args.no_mtp,
                projector=args.mmproj,
                managed_kv=args.managed_kv,
            )
        if args.device_greedy:
            if args.astra:
                raise ValueError("Device greedy is unavailable with Astra")
            from conversion.fp16_top import build

            engine.enable_device_greedy(build())
        engines.append(engine)
        print(
            f"{engine.prefill.get_backend_name()} device={device} "
            f"runtime={engine.runtime_name} "
            f"managed_kv={args.managed_kv} "
            f"load={perf_counter() - started:.2f}s chunk={engine.chunk} mtp={bool(engine.draft)}",
            file=sys.stderr,
        )
        started = perf_counter()
    if args.serve:
        from server import serve

        serve(engines, chat, args)
    else:
        conversation(engines[0], chat, args)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError) as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit(130)

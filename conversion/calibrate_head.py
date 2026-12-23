"""Collect final RMSNorm values from a calibration set of text prefixes on M50."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import numpy as np

from inference import xh2_runtime as rt
from .graph import plan
from .qwen35 import load, parallel_attention, TextModel

CALIBRATION = [
    "The package arrived on Monday afternoon. Please check the delivery address and confirm the tracking number.",
    "To make bread, mix the flour and water, set the bowl aside, and wait for the dough to rise.",
    "The following table lists the number of users in each age group. Calculate the average and the standard deviation.",
    "import json\nfrom pathlib import Path\n\ndef load_config(path):\n    with open(path) as f:\n        return json.load(f)",
    "Without changing the order, find the longest sequence of consecutive even integers in the array.",
    "Machine learning is a branch of computer science that deals with algorithms and statistical models.",
    "She took a notebook from the shelf and began to write a long letter to her friend in London.",
    "The river flows past the station and turns east toward the sea. At the first bridge there is a small cafe.",
    "长江发源于青藏高原，自西向东流经多个省市，最后在上海附近注入东海。",
    "考虑一个由不同长度的线段组成的三角形，已知其中两边的长度，如何计算第三条边的取值范围？",
    "周五上午九点开会，请大家提前阅读会议材料，准备各自部门的工作进展和下周计划。",
    "我想做一个记录家庭支出的应用，能够分类统计每个月的消费金额，并生成简单的图表。",
    "在网络不稳定的情况下，客户端需要判断请求是否已经成功，并根据服务端返回的状态决定是否重试。",
    "秋天的早晨，阳光透过窗帘照在木地板上，厨房里飘来了咖啡和烤面包的香味。",
    "Les visiteurs peuvent prendre le train ou le bus pour rejoindre le centre ville depuis la gare.",
    "Cuando terminó la reunión, todos los participantes recibieron un resumen por correo electrónico.",
    "雨の日には傘を持って出かけると便利です。駅の近くに小さな本屋があります。",
    "Вечером мы решили прогуляться по парку, а затем вернулись домой и приготовили ужин.",
]


def collect(path, tokenizer, device, *, mlp=False, qkv=False, combined=False):
    from .qwen35_paired_qkv import LAYERS

    if sum((mlp, qkv, combined)) > 1:
        raise ValueError("Choose one projection family")
    from tokenizers import Tokenizer

    model = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=1,
        linked=True,
        history=True,
        split_rms=True,
        final_sums=False,  # Keep the calibration rows reproducible across decoder upgrades.
        te_controls=True,
        batched_history=True,
        half_history=True,
        vp_history=True,
        vp_update=True,
        vp_attention=True,
    )
    p = model.session.variants[0]
    # Keep final alive across the vocabulary kernels. The normal planner may
    # reuse its storage once the projection input is packed.
    keys = [f"layers.{j}.ff_gate.a0" for j in range(24)] if mlp else ["final"]
    if qkv:
        keys = [f"layers.{i}.qkv.a0" for i in LAYERS]
    if combined:
        keys = [
            f"layers.{j}.{k}.a{i * 1024}"
            for j in range(24)
            for k, n in (("attn", 2), ("down", 4))
            for i in range(n)
        ]
    outputs = (*p.outputs, *keys)
    layout = plan(
        p.steps,
        p.constants,
        outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    model.session.variants[0] = replace(p, outputs=outputs, plan=layout)
    model.bind()
    tok = Tokenizer.from_file(str(tokenizer))
    rows = []
    for text in CALIBRATION:
        model.reset()
        for token in tok.encode(text, add_special_tokens=False).ids:
            model.forward(token)
            pipe = model.session.pipelines[0]
            if mlp or qkv or combined:
                a = np.stack(
                    [
                        pipe.read(k).view(np.float16).reshape(4, 2048)[:2, :1024]
                        for k in keys
                    ]
                ).astype(np.float32)
                rows.append(a[:, 0] + a[:, 1] / 64)
            else:
                rows.append(pipe.read("final").copy())
    if mlp or qkv or combined:
        x = np.stack(rows)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite projection input")
        return x
    x = np.concatenate(rows)
    if not np.isfinite(x).all() or x.shape[1] != 1024 or x.dtype != np.float32:
        raise ValueError("Unexpected final activations")
    return x


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("tokenizer", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--combined",
        action="store_true",
        help="Collect attention output and down projection inputs",
    )
    group.add_argument(
        "--qkv",
        action="store_true",
        help="Collect inputs of all 18 linear attention layers",
    )
    group.add_argument(
        "--mlp",
        action="store_true",
        help="Collect packed gate/up inputs for all 24 layers",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    values = collect(
        args.path,
        args.tokenizer,
        args.device,
        mlp=args.mlp,
        qkv=args.qkv,
        combined=args.combined,
    )
    if before != rt.free_bytes(args.device):
        raise ValueError("Device memory changed")
    with args.o.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    print(values.shape)

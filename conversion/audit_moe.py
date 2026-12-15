"""Check the codes and scales of every imported projection in a block export."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np
import onnx

from autoround import Checkpoint
from moe_block import PREFIX, positive_scale, read_block


def names(key):
    if ".mlp.experts." not in key:
        return key + ".qweight", key + ".scale_or_exp", ()
    _, idx, kind = key.rsplit(".", 2)
    base = PREFIX + "mlp.moeblock.expert_" + kind
    return base + "_qweight", base + "_scale_or_exp", int(idx)


def audit(directory, export, restore=None, normalize=False):
    source = Checkpoint(directory, directory)
    raw = read_block(source, directory / "block0")
    meta = json.loads((export / "meta.json").read_text())
    if restore:
        restore.mkdir(parents=True)
        for name in ("config.json", "token_embedding.pt"):
            shutil.copyfile(export / name, restore / name)
        shutil.copytree(export / "hf_config", restore / "hf_config")
        meta["hf_model_path"] = str(restore.resolve())
        meta["model_name"] = restore.name
    output = {}
    for phase in ("prefill", "decode"):
        model = onnx.load(export / meta[phase + "_onnx"])
        graph = model.graph
        weights = {w.name: onnx.numpy_helper.to_array(w) for w in graph.initializer}
        bits = {}
        replace = {}
        for node in graph.node:
            if node.op_type in ("Linear", "MoeBlock"):
                attrs = {
                    a.name: onnx.helper.get_attribute_value(a) for a in node.attribute
                }
                for k in node.input:
                    if k.endswith("qweight"):
                        bits[k] = (
                            attrs["hmfp_weight_man_bit"],
                            attrs["hmfp_weight_nshare"],
                        )
                        if (
                            restore
                            and ("self_attn" in k or "expert_" in k)
                            and (
                                attrs["mode"] != b"ssfp"
                                or attrs["hmfp_weight_hidden_bit"]
                            )
                        ):
                            raise ValueError(f"Expected unhidden SSFP codes for {k}")
        totals = {}
        for key, spec in source.layers.items():
            if not key.startswith(PREFIX):
                continue
            qname, sname, idx = names(key)
            width, group = bits[qname]
            if width != spec.bits or group != 64:
                raise ValueError(f"Unexpected bit width or grouping at {key}")
            q, s = spec.unpack({k: raw[key + "." + k] for k in spec.layout()})
            codes, scales = weights[qname][idx], weights[sname][idx]
            expected_codes = q.T.reshape(-1, group, spec.outputs)
            expected_scales = s.repeat(spec.group // group, axis=0)[:, None, :]
            if (
                codes.shape != expected_codes.shape
                or scales.shape != expected_scales.shape
            ):
                raise ValueError(f"Unexpected shape at {key}")
            target_codes, target_scales = expected_codes, expected_scales
            if normalize:
                target_codes, target_scales = positive_scale(
                    expected_codes, expected_scales, width
                )
            if restore:
                for name, original in (
                    (qname, target_codes),
                    (sname, target_scales),
                ):
                    if weights[name].dtype != original.dtype:
                        raise ValueError(f"Incompatible dtype at {key}")
                    if name not in replace:
                        replace[name] = weights[name].copy()
                    replace[name][idx] = original
            stats = totals.setdefault(f"W{width}G{spec.group}", Counter())
            stats.update(
                layers=1,
                codes=q.size,
                scales=scales.size,
                changed_codes=int(np.count_nonzero(codes != expected_codes)),
                changed_scales=int(np.count_nonzero(scales != expected_scales)),
                unexpected_codes=int(np.count_nonzero(codes != target_codes)),
                unexpected_scales=int(np.count_nonzero(scales != target_scales)),
                changed_products=int(
                    np.count_nonzero(
                        codes.astype("f4") * scales
                        != expected_codes.astype("f4") * expected_scales
                    )
                ),
            )
        if sum(x["layers"] for x in totals.values()) != 388:
            raise ValueError("Not all projections were checked")
        output[phase] = dict(projections=totals, bits=bits)
        print(phase, totals, flush=True)
        if restore:
            for w in graph.initializer:
                if w.name in replace:
                    w.CopyFrom(
                        onnx.numpy_helper.from_array(replace.pop(w.name), w.name)
                    )
            dest = restore / meta[phase + "_onnx"]
            dest.parent.mkdir(parents=True)
            onnx.save_model(
                model,
                dest,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="weights.data",
            )
        del graph, weights, model
    (export / "audit.json").write_text(json.dumps(output, indent=2))
    if restore:
        (restore / "meta.json").write_text(json.dumps(meta, indent=2))
        result = audit(directory, restore, normalize=normalize)
        for report in result.values():
            for stats in report["projections"].values():
                if stats["unexpected_codes"] or stats["unexpected_scales"]:
                    raise ValueError("Restored codes or scales differ")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--restore", type=Path)
    parser.add_argument(
        "--normalize", action="store_true", help="use nonnegative scales"
    )
    args = parser.parse_args()
    audit(args.directory, args.export, args.restore, args.normalize)

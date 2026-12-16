"""Retain graph signatures and nonlearned SDK constants only."""

from pathlib import Path
import json
import onnx
from onnx import external_data_helper as ext


def strip(template, dest):
    meta = json.loads((template / "meta.json").read_text())
    dest.mkdir()
    for phase in ("decode", "prefill"):
        path = template / meta[phase + "_onnx"]
        model = onnx.load(path, load_external_data=False)
        count = 0
        for t in model.graph.initializer:
            if t.name.endswith(("qweight", "scale_or_exp", "get_weight")):
                t.ClearField("raw_data")
                assert not t.int32_data and not t.float_data
                t.data_location = onnx.TensorProto.DEFAULT
                del t.external_data[:]
                assert not t.raw_data
                count += 1
            elif ext.uses_external_data(t):
                assert t.name in (
                    "model.cos_slice.cos_cached",
                    "model.sin_slice.sin_cached",
                )
                ext.load_external_data_for_tensor(t, str(path.parent))
                t.data_location = onnx.TensorProto.DEFAULT
                del t.external_data[:]
        assert count == 23, count
        meta[phase + "_onnx"] = phase + ".onnx"
        (dest / (phase + ".onnx")).write_bytes(model.SerializeToString())
        print(phase, count, "unpopulated learned tensors")
    meta["model_name"] = "empty"
    meta["hf_model_path"] = ""
    meta["quant_scheme"]["nodes"] = {}
    (dest / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    import sys

    strip(*map(Path, sys.argv[1:]))

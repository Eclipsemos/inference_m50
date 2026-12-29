"""Load the public ShipRS level-0 checkpoint and export only its predictions."""

import hashlib
from pathlib import Path

CHECKPOINT = "36aa7982f5b2dd9ddb99fbb17d74317d8855447176c409410c1e2250da5a5b86"


def load(path):
    import torch
    from ultralytics.nn import modules, tasks

    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("Unexpected YOLOv12n checkpoint")
    allowed = [
        tasks.DetectionModel,
        torch.nn.Sequential,
        torch.nn.BatchNorm2d,
        torch.nn.Conv2d,
        torch.nn.Linear,
        torch.nn.SiLU,
        torch.nn.Upsample,
        torch.nn.Identity,
        torch.nn.ModuleList,
        set,
    ]
    layers = "Conv DWConv ABlock A2C2f AAttn DFL Bottleneck C3k C3k2 Concat Detect"
    for name in layers.split():
        allowed.append(
            getattr(modules if hasattr(modules, name) else modules.block, name)
        )
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = checkpoint["model"].float().eval()
    if model.names != {0: "Ship", 1: "DOCK"}:
        raise ValueError(model.names)
    model.model[-1].export = True
    model.model[-1].format = "onnx"
    return model


if __name__ == "__main__":
    import argparse
    import torch
    import onnx

    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--clip", type=Path)
    a = p.parse_args()
    model = load(a.checkpoint)
    dummy = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        print(model(dummy).shape, flush=True)
        torch.onnx.export(
            model,
            dummy,
            str(a.output),
            dynamo=False,
            opset_version=17,
            input_names=["images"],
            output_names=["predictions"],
        )
    onnx.checker.check_model(str(a.output))
    if a.clip:
        onnx.utils.extract_model(
            str(a.output),
            str(a.clip),
            ["images"],
            ["/model.21/Sigmoid_output_0", "/model.21/dfl/Reshape_1_output_0"],
        )

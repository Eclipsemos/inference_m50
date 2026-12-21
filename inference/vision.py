"""Fixed 448x448 Qwen3-VL projector and merged-grid M-RoPE positions."""

from dataclasses import dataclass
import numpy as np

if __package__:
    from .houmo_gguf import HoumoGGUF
    from .m50_runtime import get_runtime
else:
    from houmo_gguf import HoumoGGUF
    from m50_runtime import get_runtime


GRID = 14
PATCHES = GRID * GRID


@dataclass
class ImageFeatures:
    offset: int
    layers: list

    def fill(self, start, inputs, features):
        left = max(start, self.offset)
        right = min(start + inputs.shape[1], self.offset + PATCHES)
        if left >= right:
            return
        source = slice(left - self.offset, right - self.offset)
        target = slice(left - start, right - start)
        for output, layer in zip([inputs, *features], self.layers):
            output[:, target] = layer[:, source]

    def positions(self, pos):
        inside = (pos >= self.offset) & (pos < self.offset + PATCHES)
        text = np.where(pos >= self.offset + PATCHES, pos - PATCHES + GRID, pos)
        local = pos - self.offset
        return (
            np.where(inside, self.offset, text),
            np.where(inside, self.offset + local // GRID, text),
            np.where(inside, self.offset + local % GRID, text),
        )


class Vision:
    def __init__(self, path, devices, width):
        runtime = get_runtime()
        gguf = HoumoGGUF(path, projector=True)
        self.weights = runtime.WeightManager(devices)
        option = runtime.Option(self.weights)
        option.set_model_offset(*gguf.files["visual.hmm"])
        self.model = runtime.load(str(gguf.path), option)
        if tuple(self.model.get_input_info("pixel_values").shape) != (
            1,
            3,
            2,
            448,
            448,
        ) or tuple(self.model.get_output_info("image_embeds").shape) != (
            1,
            PATCHES,
            width,
        ):
            raise ValueError("Expected the Qwen3-VL 448x448 projector")

    def encode(self, data, offset):
        import cv2

        if not data or not data.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
            raise ValueError("Expected JPEG or PNG image bytes")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image")
        h, w = image.shape[:2]
        scale = 448 / max(h, w)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(image, size, interpolation=interpolation)
        rgb = np.full((448, 448, 3), 114, dtype=np.uint8)
        rgb[: size[1], : size[0]] = resized[:, :, ::-1]
        # The XH2 visual graph takes unscaled RGB values in FP16.
        chw = rgb.astype(np.float16).transpose(2, 0, 1)
        pixels = np.repeat(chw[:, None], 2, axis=1)[None]
        self.model.set_input("pixel_values", pixels)
        self.model.run(sync=True)
        outputs = ["image_embeds", *(f"deepstack_feature_{i}" for i in range(3))]
        return ImageFeatures(
            offset, [self.model.get_output(name).numpy() for name in outputs]
        )

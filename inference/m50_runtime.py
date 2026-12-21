"""Select the Python interface before creating a device or loading any model."""

import os
from importlib import import_module


def get_runtime():
    backend = os.environ.get("M50_RUNTIME", "driver")
    if backend == "driver":
        return (
            import_module(".xh2_runtime", __package__)
            if __package__
            else import_module("xh2_runtime")
        )
    if backend == "vendor":
        from tcim_lite import runtime

        return runtime
    if backend != "native":
        raise ValueError("M50_RUNTIME must be driver, vendor or native")
    try:
        return (
            import_module("._m50_native", __package__)
            if __package__
            else import_module("_m50_native")
        )
    except ImportError as exc:
        raise ImportError(
            "M50_RUNTIME=native requires the project extension. "
            "Run bash inference/build_native.sh SDK_ROOT with the same M50_PYTHON "
            f"and check the runtime library path. Loader error: {exc}"
        ) from exc

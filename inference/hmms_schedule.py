"""Decode and cross-check the observed two-device HMMS schedule."""

from collections import Counter

if __package__:
    from .hmm import _tensor
else:
    from hmm import _tensor


def _present(t, i):
    return t._location(i, "I", True) is not None


def _ref(t, i):
    return t.r.table(t.ref(i))


def _list(t, i, limit=4096):
    return t.tables(i, limit) if _present(t, i) else []


def _vector(t, i, fmt="I"):
    r = t.r
    return [r.number(p, fmt) for p in r.vector(t.ref(i), 2 if fmt == "H" else 4, 4096)]


def _layout(t):
    info = _tensor(t, external=True)
    return dict(
        dtype=info["dtype"],
        shape=info["shape"],
        stride=info["stride"],
        block=info["block_layout"],
        bytes=t.scalar(4, "Q"),
    )


def _partition(parts, whole, axis):
    shape = whole["shape"]
    if axis >= len(shape) or len(parts) != 2:
        raise ValueError("Invalid HMMS split axis or cardinality")
    cursor = 0
    for item in parts:
        child = item["shape"]
        if (
            item["dtype"] != whole["dtype"]
            or len(child) != len(shape)
            or child[:axis] + child[axis + 1 :] != shape[:axis] + shape[axis + 1 :]
            or child[axis] <= 0
        ):
            raise ValueError("Incompatible HMMS partition")
        origin = [0] * len(shape)
        origin[axis] = cursor
        if item.get("origin", origin) != origin:
            raise ValueError("Invalid HMMS slice origin")
        cursor += child[axis]
    if cursor != shape[axis]:
        raise ValueError("Incomplete HMMS partition")


def _port(w):
    t = _ref(w, 0)
    sig = _layout(t)
    slices = [
        dict(device=s.scalar(2, default=0), origin=_vector(s, 1), **_layout(_ref(s, 0)))
        for s in _list(w, 3, 64)
    ]
    if slices:
        if [x["device"] for x in slices] != [0, 1]:
            raise ValueError("Unexpected HMMS slice devices")
        _partition(slices, sig, 1)
    return dict(name=t.string(2), layout=sig, device=w.scalar(1, "i", 0), slices=slices)


def _ports(t, slot):
    return [_port(w) for w in _list(t, slot)]


def _match_launch(ports, child, slot):
    tensors = child.root().tables(slot, 4096)
    if len(ports) != len(tensors) or any(
        p["layout"] != _layout(t) for p, t in zip(ports, tensors)
    ):
        raise ValueError("HMMS launch arguments differ from child tensors")


def schedule(reader, children, full=False):
    root = reader.root()
    if not _present(root, 5):
        return None
    devices = [t.scalar(1, default=0) for t in root.tables(2, 64)]
    if devices != [0, 1]:
        raise ValueError("Expected the two-device HMMS schedule")
    inputs, outputs = _ports(root, 3), _ports(root, 4)
    env = {p["name"]: p for p in inputs}
    rows = []
    groups = {}
    launches = {}
    active = None
    merged = False
    kinds = {
        0: (1, "merge"),
        2: (0, "copy"),
        3: (2, "launch"),
        6: (5, "slice"),
        7: (6, "begin"),
        8: (0, "end"),
    }
    for index, t in enumerate(root.tables(5, 65536)):
        op = t.scalar(0, default=0)
        tag = t.scalar(4, "B", 0)
        if (
            merged
            or op not in kinds
            or tag != kinds[op][0]
            or bool(tag) != _present(t, 5)
        ):
            raise ValueError(f"Unsupported HMMS operation at {index}")
        cfg = _ref(t, 5) if tag else None
        src, dst = _ports(t, 1), _ports(t, 2)
        row = dict(
            index=index,
            offset=t.pos,
            opcode=op,
            tag=tag,
            inferred=kinds[op][1],
            inputs=[p["name"] for p in src],
            outputs=[p["name"] for p in dst],
        )
        if any(env.get(p["name"]) != p for p in src):
            raise ValueError(f"Unresolved HMMS input at {index}")
        if op == 7:
            device = _ref(cfg, 2).scalar(0, default=0)
            if active is not None or device not in devices or device in groups or src:
                raise ValueError("Unexpected HMMS group start")
            active = device
            groups[device] = dst
            row.update(count=cfg.scalar(0), flag=cfg.scalar(1, "B"))
        elif op == 0:
            axes = _vector(cfg, 0)
            if (
                active is not None
                or set(groups) != set(devices)
                or dst != outputs
                or len(axes) != len(dst)
                or len(src) != 2 * len(dst)
                or any(src[i::2] != groups[i] for i in devices)
            ):
                raise ValueError("Invalid HMMS merge")
            for j, (axis, out) in enumerate(zip(axes, dst)):
                items = [p["layout"] for p in src[2 * j : 2 * j + 2]]
                _partition(items, out["layout"], axis)
                for item, part in zip(items, out["slices"]):
                    if any(part[k] != v for k, v in item.items()):
                        raise ValueError("HMMS output slice mismatch")
            row["axes"] = axes
            merged = True
        elif active is None:
            raise ValueError("HMMS operation outside group")
        elif op == 8:
            if src or dst or active not in launches:
                raise ValueError("Unexpected HMMS group end")
        elif op == 3:
            name = cfg.string(0)
            if (
                name not in children
                or cfg.scalar(1, default=0) != active
                or active in launches
                or _vector(cfg, 2, "H") != devices
            ):
                raise ValueError("Invalid HMMS child binding")
            _match_launch(src, children[name], 6)
            _match_launch(dst, children[name], 7)
            launches[active] = name
            row.update(child=name, devices=devices, raw3=cfg.scalar(3, "Q", 0))
        elif len(src) != 1 or len(dst) != 1:
            raise ValueError("Expected unary HMMS operation")
        elif op == 6:
            i = cfg.scalar(0, default=0)
            parts = src[0]["slices"]
            if (
                i != active
                or len(parts) != 2
                or any(parts[i][k] != v for k, v in dst[0]["layout"].items())
            ):
                raise ValueError("HMMS selected slice differs")
            row["origin"] = parts[i]["origin"]
        elif op == 2:
            if any(
                src[0]["layout"][k] != dst[0]["layout"][k]
                for k in ("shape", "dtype", "bytes")
            ):
                raise ValueError("HMMS copy extent differs")
            row["direction"] = [src[0]["device"], dst[0]["device"]]
        row["device"] = active
        rows.append(row)
        if op == 8:
            active = None
        if op != 7:
            for p in dst:
                if p["name"] in env:
                    raise ValueError("Duplicate HMMS output")
                env[p["name"]] = p
    if not merged or set(launches.values()) != set(children):
        raise ValueError("Incomplete HMMS schedule")
    result = dict(
        operations=len(rows),
        counts=dict(Counter(x["inferred"] for x in rows)),
        launches=[x for x in rows if x["opcode"] == 3],
        merge_axes=rows[-1]["axes"],
        split_inputs=sum(bool(p["slices"]) for p in inputs),
        split_outputs=sum(bool(p["slices"]) for p in outputs),
    )
    if full:
        result.update(records=rows, ports=env)
    else:
        result["launches"] = [
            dict(
                device=x["device"],
                child=x["child"],
                inputs=len(x["inputs"]),
                outputs=len(x["outputs"]),
            )
            for x in result["launches"]
        ]
    return result

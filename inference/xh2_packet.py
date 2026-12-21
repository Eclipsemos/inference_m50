"""Serialize the single-kernel, single-workspace XH2 1.5.0 launch parameters."""

from struct import pack, pack_into


def schedule():
    # The same HSCD entry is used by one- and two-core graphs on M50.
    return pack("<I4s4H5I", 16, b"HSCD", 8, 8, 0, 4, 8, 4, 1, 2, 0)


def parameters(
    schedule_addr, workspace, io_addr, io_count, weight_addr=0, weight_count=0
):
    """Build the HMPM record from IPU-visible addresses of live allocations."""
    if not schedule_addr or not io_addr or not 0 < io_count <= 8192:
        raise ValueError("Expected a schedule and IO table")
    if bool(weight_count) != bool(weight_addr) or not 0 <= weight_count <= 65536:
        raise ValueError("Inconsistent weight table")
    data = bytearray(80)
    # Root fields point to IO, workspace, optional weights and launch options.
    if weight_count:
        data += pack(
            "<I4s4x6H5I", 24, b"HMPM", 12, 20, 4, 8, 12, 16, 12, 256, 192, 140, 16
        )
    else:
        data += pack("<I4s6H4I", 20, b"HMPM", 12, 16, 4, 8, 0, 12, 12, 212, 148, 16)
    data += pack("<6HIIQQQ", 12, 36, 8, 16, 24, 4, 12, 32, 1, 0, schedule_addr)
    data += pack("<III2x5HIIIHHI", 0, 1, 16, 10, 20, 4, 8, 12, 10, 24, 12, 2, 1, 0)
    flag = b"skip_prolog_epilog_recording"
    data += pack("<QI", 1, len(flag)) + flag + bytes(4)

    # External arrays use indirect addresses. The workspace uses a direct vector.
    if weight_count:
        data += pack("<i3xBIiQQQ", -40, 2, 4, -110, 0x80100, weight_addr, weight_count)
    data += pack(
        "<4HI3xBI4H5IQI",
        8,
        12,
        7,
        8,
        8,
        1,
        12,
        8,
        16,
        4,
        8,
        8,
        12,
        0x80100,
        0,
        1,
        workspace,
        0,
    )
    data += pack(
        "<4HI3xBI2x5HIQQQ",
        8,
        14,
        7,
        8,
        8,
        2,
        16,
        10,
        28,
        12,
        20,
        4,
        10,
        0x80100,
        io_addr,
        io_count,
    )
    words = (len(data) - 80) // 8
    pack_into("<Q", data, 8, words + 8)
    pack_into("<4H", data, 16, 0xCDAB, 64, words, sum(data[80:]) & 0xFFF)
    return bytes(data)

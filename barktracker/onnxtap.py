"""Make a tensor from inside an ONNX model one more of its outputs.

The learned stage (learn.py) reads what fmn10 computes just before its last layer. The model file only
hands out class scores, so the tensor's name is added to the graph's list of outputs, in memory. That is
a few bytes of protobuf, so the `onnx` package isn't needed.
"""
from __future__ import annotations


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = shift = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        shift += 7
        if c < 128:
            return v, i


def _encode(v: int) -> bytes:
    out = bytearray()
    while True:
        c = v & 0x7F
        v >>= 7
        out.append(c | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _field(number: int, data: bytes) -> bytes:
    return _encode(number << 3 | 2) + _encode(len(data)) + data


def add_output(model: bytes, name: str) -> bytes:
    """The model (ModelProto bytes) with `name` listed as a further graph output."""
    out, i = bytearray(), 0
    while i < len(model):
        start = i
        key, i = _varint(model, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            _, i = _varint(model, i)
        elif wire == 2:
            n, i = _varint(model, i)
            i += n
        else:
            i += {1: 8, 5: 4}[wire]
        if number == 7:                              # the graph: ValueInfoProto(name) as output (field 12)
            key_end = _varint(model, start)[1]
            body = model[_varint(model, key_end)[1]:i]
            out += _field(7, body + _field(12, _field(1, name.encode())))
        else:
            out += model[start:i]
    return bytes(out)

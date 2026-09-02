#!/usr/bin/env python3
"""Dump a GGUF tensor table as `name dtype [dims] abs_offset`, one per line.

Shares the spec-derived reader in gguf_q8_golden.py, so the fixtures under
tests/data are not produced by the crate they gate. Offsets printed here are
absolute: data_start + the file's own relative offset.

    tools/gguf_tensor_table.py models/foo.gguf > tests/data/foo.gguf.tensors

That reader pulls in numpy, so this script needs it too.
"""
import sys

from gguf_q8_golden import GGML, parse


def main():
    _, _, tensors, data_off, _ = parse(sys.argv[1])
    for name in sorted(tensors):
        t = tensors[name]
        dtype = GGML.get(t["ttype"], (str(t["ttype"]),))[0]
        dims = ",".join(str(d) for d in t["dims"])
        print(f"{name} {dtype} [{dims}] {data_off + t['off']}")


if __name__ == "__main__":
    main()

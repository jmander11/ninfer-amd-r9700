"""The model file without what FITQ files replace (Qwen4-35B-A3B):
python3 -m tools.convert.qwen4_35b_a3b.fitq2_base MODEL.ninfer PREFIX OUT.ninfer

Leaves out the routed experts, the matrices in PREFIX.dense, the MTP layer's experts when
PREFIX.mtp.records exists, and the DFlash drafter. Every other object is copied byte for byte. The
result runs only with NINFER_FITQ_EXPERTS=PREFIX and --spec mtp or none.
"""

import struct
import sys
from pathlib import Path

from tools.artifact.container import (
    Artifact,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
    write_artifact,
)


def dense_names(path):
    with open(path, "rb") as f:
        magic, _, count = struct.unpack("<8sII", f.read(16))
        assert magic == b"NIFITQ2D"
        f.seek(64)
        return {f.read(128)[:72].rstrip(b"\0").decode() for _ in range(count)}


def spec(obj):
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.name, obj.encoding, obj.bytes)
    return TensorSpec(obj.name, obj.shape, obj.format, obj.layout)


def main():
    source, prefix, out = sys.argv[1:4]
    drop = {"text/routed_experts/records"}
    if Path(prefix + ".dense").exists():
        drop |= dense_names(prefix + ".dense")
    if Path(prefix + ".mtp.records").exists():
        drop.add("mtp/routed_experts/records")
    with Artifact(source) as artifact:
        missing = drop - {obj.name for obj in artifact.objects}
        assert not missing, f"not in the model file: {sorted(missing)[:3]}"
        kept = [
            o for o in artifact.objects if o.name not in drop and not o.name.startswith("dflash/")
        ]
        entries = [(spec(o), artifact.payload(o)) for o in kept]
        write_artifact(out, artifact.identity, entries)
        print(
            f"kept {len(kept)} of {len(artifact.objects)} objects, {Path(out).stat().st_size} bytes"
        )
        del entries


if __name__ == "__main__":
    main()

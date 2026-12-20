import hashlib
import json
from pathlib import Path


def prediction_path(args):
    src = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(json.dumps(vars(args), sort_keys=True).encode())
    files = [Path(args.gold), *sorted(src.rglob("*.py"))]
    if hasattr(args, "index_dir"):
        files.append(Path(args.index_dir) / "docs.jsonl")
    for name in ("model", "lora", "base_model"):
        path = getattr(args, name, "")
        if path and Path(path).is_dir():
            for pattern in ("*.json", "*.safetensors", "*.bin"):
                files.extend(sorted(Path(path).glob(pattern)))
    for f in files:
        h.update(str(f.resolve()).encode())
        with f.open("rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    tag = h.hexdigest()
    if not args.out:
        return src.parent / "runs" / f"pred-{args.mode}-{tag}.jsonl"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = out.with_name(out.name + ".sha256")
    if stamp.exists():
        if stamp.read_text() != tag:
            raise ValueError("prediction run mismatch")
    elif out.exists():
        raise ValueError("unversioned predictions")
    else:
        with stamp.open("x") as f:
            f.write(tag)
    return out

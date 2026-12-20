"""Acquire the two official Meta checkpoints and prepare the exact inference encoder."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = "https://dl.fbaipublicfiles.com/robojepa/wm/wm-1b/cooldown_1b_300k.pth.tar"
ENCODER_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt"
MODEL_FILE = "cooldown_1b_300k.pth.tar"
RAW_FILE = "vjepa2_1_vitG_384.pt"
ENCODER_FILE = "vjepa2_1_vitG_target_only.pt"


def hash_stream(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hash_stream(stream)


def exact_state(path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint["target_encoder"]
    if not state:
        raise ValueError("Missing V-JEPA target encoder")
    return state


def signature(state):
    """Hash names, shapes, dtypes and all contiguous tensor bytes; independent of torch.save format."""
    h = hashlib.sha256()
    elements = 0
    for name in sorted(state):
        x = state[name].detach().cpu().contiguous()
        desc = json.dumps([name, str(x.dtype), list(x.shape)], separators=(",", ":")).encode()
        h.update(len(desc).to_bytes(4, "big"))
        h.update(desc)
        h.update(memoryview(x.numpy()).cast("B"))
        elements += x.numel()
    return {"tensors": len(state), "parameters": elements, "weights_sha256": h.hexdigest()}


def expected():
    return json.loads((ROOT / "experiments/official_encoder.json").read_text(encoding="utf-8"))


def verify_encoder(path):
    if signature(exact_state(path)) != expected()["target_encoder"]:
        raise ValueError(f"Encoder tensors differ from the evaluated encoder: {path}")


def check_official_header(path):
    spec = expected()
    if path.stat().st_size != spec["official_archive_bytes"]:
        raise ValueError("Incomplete official encoder download")
    with ZipFile(path) as archive:
        name = spec["official_header_name"]
        if hashlib.sha256(archive.read(name)).hexdigest() != spec["official_header_sha256"]:
            raise ValueError("Official encoder archive metadata differs")


def predictor_spec():
    records = json.loads((ROOT / "experiments/large_assets.json").read_text(encoding="utf-8"))
    return next(r for r in records if Path(r["path"]).name == MODEL_FILE)


def obtain(url, path, size, check):
    if path.is_file():
        check(path)
        return
    partial = path.with_name(path.name + ".part")
    if shutil.which("curl") is None:
        raise SystemExit(
            "Install curl or download both files manually from the official URLs and use prepare."
        )
    if not partial.exists() or partial.stat().st_size < size:
        # Fixed HTTPS Meta URLs. Transfers resume in a side file and publish only after verification.
        subprocess.run(
            [
                "curl",
                "--fail",
                "--show-error",
                "--retry",
                "4",
                "--retry-all-errors",
                "--proto",
                "=https",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
    check(partial)
    partial.replace(path)


def verify_model(path):
    spec = predictor_spec()
    if path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
        raise ValueError(f"RoboJEPA 1B predictor hash differs: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("urls", "download", "prepare", "verify"))
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument(
        "--predictor-only",
        action="store_true",
        help="For timing pre-encoded fixtures; no visual encoder is loaded",
    )
    args = p.parse_args()
    if args.operation == "urls":
        print(MODEL_URL, ENCODER_URL, sep="\n")
        return
    if args.directory is None:
        p.error("Provide the model directory on the GPU server")
    folder = args.directory.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    raw, out = folder / RAW_FILE, folder / ENCODER_FILE
    if args.operation == "download":
        obtain(MODEL_URL, folder / MODEL_FILE, predictor_spec()["bytes"], verify_model)
        if args.predictor_only:
            print("Verified official predictor in", folder)
            return
        obtain(ENCODER_URL, raw, expected()["official_archive_bytes"], check_official_header)
    else:
        verify_model(folder / MODEL_FILE)
        if args.predictor_only:
            print("Verified official predictor in", folder)
            return
    if args.operation == "verify" or out.exists():
        verify_encoder(out)
    else:
        if args.operation != "download":
            check_official_header(raw)
        import torch

        state = exact_state(raw)
        if signature(state) != expected()["target_encoder"]:
            raise ValueError("Downloaded official encoder tensors do not match the frozen model")
        tmp = out.with_name(out.name + ".tmp")
        torch.save({"target_encoder": state}, tmp)
        verify_encoder(tmp)
        tmp.replace(out)
    print("Verified official predictor and target encoder in", folder)


if __name__ == "__main__":
    main()

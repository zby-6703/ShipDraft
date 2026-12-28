"""Verify local assets, sampled source parity and the archived paper statistics."""
import argparse
from pathlib import Path

import torch

from .data import Scenes
from .metrics import summarize
from .model import ROOT, WEIGHTS, load_model
from .runtime import configure, read_json, sha256


def assets():
    lines = (ROOT / "assets.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Changed asset: {name}")
    return len(lines)


@torch.inference_mode()
def source_parity():
    configure()
    expected = torch.load(WEIGHTS / "parity_reference.pt", map_location="cpu", weights_only=True)
    models = {variant: load_model(variant)[0] for variant in ("v5", "direct")}
    count = 0
    for name, split in expected["splits"].items():
        scenes = Scenes(ROOT / "data", name)
        scenes.verify_images()
        images, targets, _ = scenes.batch(split["indices"], "cpu")
        geoms = [target["geometry"] for target in targets]
        for kind, model in models.items():
            readings, details = model(images, geoms, return_training=True)
            for fields, actual in (("readout", readings), ("raw", details["raw"])):
                for key, value in split["expected"][kind][fields].items():
                    torch.testing.assert_close(actual[key], value, atol=0, rtol=0, msg=f"{kind}/{name}/{key}")
        count += len(split["indices"])
    return count


def check_results(generated):
    archive = ROOT / "results" / "main"
    report = read_json(archive / "report.json")
    count = 0
    for split in ("validation", "historical_test"):
        file = f"{split}_predictions.json"
        archived = read_json(archive / file)
        if summarize(archived) != report[split]:
            raise ValueError(f"Archived {split} statistics changed")
        if generated is not None:
            observed = read_json(generated / file)
            if observed != archived:
                raise ValueError(f"{split} predictions differ from the archived FP32 reference")
        count += sum(map(len, archived.values()))
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, help="also require exact parity with evaluation output")
    args = parser.parse_args()
    count = assets()
    samples = source_parity()
    predictions = check_results(args.generated)
    print(f"Verified {count} files; all crop hashes; {samples} CPU crops per main model; "
          f"{predictions} archived rows and paper statistics.")


if __name__ == "__main__":
    main()

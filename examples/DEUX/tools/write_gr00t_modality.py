#!/usr/bin/env python3
"""Write meta/modality.json for GR00T into a flat DEUX dataset (after converting it to LeRobot v2.1).

GR00T N1.x reads LeRobot v2.1 datasets and finds the parts of the 28-dim vectors through
meta/modality.json. examples/DEUX/modality.json is the file for the default three cameras; this tool
writes one that matches whatever cameras the dataset has. From the repository root:

    uv run --project scripts/lerobot_conversion python scripts/lerobot_conversion/convert_v3_to_v2.py \
        --repo-id <org>/deux-laundry-sample --root data/gr00t
    python examples/DEUX/tools/write_gr00t_modality.py data/gr00t/<org>/deux-laundry-sample
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deux_policy.spec import ACTION, CAMERAS, IMAGE_KEY, OBS_STATE, PART_DIM, PARTS  # noqa: E402


def modality() -> dict:
    out = {"state": {}, "action": {}}
    i = 0
    for k in PARTS:
        out["state"][k] = {"original_key": OBS_STATE, "start": i, "end": i + PART_DIM[k]}
        out["action"][k] = {"original_key": ACTION, "start": i, "end": i + PART_DIM[k]}
        i += PART_DIM[k]
    out["video"] = {c: {"original_key": IMAGE_KEY[c]} for c in CAMERAS}
    out["annotation"] = {"human.task_description": {"original_key": "task_index"}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    info = json.loads((a.root / "meta" / "info.json").read_text())
    feats = info["features"]
    for key in (OBS_STATE, ACTION, *IMAGE_KEY.values()):
        if key not in feats:
            sys.exit(f"{a.root} has no {key}: flatten it first (DEUXLerobot flatten_dataset.py)")
    if info.get("codebase_version") != "v2.1":
        print(f"note: dataset is {info.get('codebase_version')}; GR00T N1.x expects v2.1 (convert_v3_to_v2.py)")
    (a.root / "meta" / "modality.json").write_text(json.dumps(modality(), indent=2))
    print(f"wrote {a.root / 'meta' / 'modality.json'}")


if __name__ == "__main__":
    main()

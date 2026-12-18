#!/usr/bin/env bash
# Train a LeRobot policy on the flat DEUX laundry dataset.
#   bash training/train_lerobot.sh act       data/deux_laundry        outputs/act_deux_laundry
#   bash training/train_lerobot.sh diffusion data/deux_laundry_480    outputs/diffusion_deux_laundry
#   bash training/train_lerobot.sh smolvla   data/deux_laundry        outputs/smolvla_deux_laundry
# Extra arguments after the third are passed to lerobot-train (e.g. --steps=20000 --batch_size=16).
#
# Notes
# - trackio logging is on by default in LeRobot 0.7 and uploads to a Space under your Hugging Face account;
#   it is switched off here. Remove --trackio.enable=false if you want it.
# - Diffusion needs every camera at one size: make the dataset with
#   tools/flatten_dataset.py ... --uniform-size 480x640, and train with n_obs_steps=1.
# - SmolVLA starts from lerobot/smolvla_base, whose cameras are named camera1..3: --rename_map maps ours.
set -euo pipefail
policy=${1:?act|diffusion|smolvla}
data=${2:?flat dataset root}
out=${3:?output dir}
shift 3
common=(--dataset.repo_id=deux/laundry --dataset.root="$data" --output_dir="$out" --job_name="$(basename "$out")"
        --policy.push_to_hub=false --trackio.enable=false)
case "$policy" in
  act)
    exec lerobot-train "${common[@]}" --policy.type=act --batch_size=8 --steps=100000 "$@" ;;
  diffusion)
    exec lerobot-train "${common[@]}" --policy.type=diffusion --policy.n_obs_steps=1 --batch_size=32 --steps=100000 "$@" ;;
  smolvla)
    exec lerobot-train "${common[@]}" --policy.path=lerobot/smolvla_base --batch_size=32 --steps=20000 \
      --rename_map='{"observation.images.ego": "observation.images.camera1", "observation.images.left_hand_grasp": "observation.images.camera2", "observation.images.right_hand_grasp": "observation.images.camera3"}' \
      "$@" ;;
  *) echo "unknown policy $policy (act|diffusion|smolvla)"; exit 2 ;;
esac

"""GR00T N1.7 modality config for DEUX laundry folding (embodiment tag new_embodiment).

Three cameras, the 28 joints as four groups, 30-step action chunks (1 s at 30 fps). Arm actions are
learned relative to the current arm state and restored to absolute targets by the GR00T processor, so
the server returns absolute joint targets like every other DEUX policy server. Hand actions are absolute.

Run from the repository root (see examples/DEUX/README.md):

    USE_WANDB=0 bash examples/finetune.sh --base-model-path nvidia/GR00T-N1.7-3B \
        --dataset-path <v2.1 dataset with meta/modality.json> --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path examples/DEUX/deux_config.py --output-dir <dir>
    python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> --embodiment-tag NEW_EMBODIMENT \
        --modality-config-path examples/DEUX/deux_config.py --port 5555
"""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

PARTS = ["left_arm", "right_arm", "left_hand", "right_hand"]
REPRESENTATION = {"left_arm": ActionRepresentation.RELATIVE, "right_arm": ActionRepresentation.RELATIVE,
                  "left_hand": ActionRepresentation.ABSOLUTE, "right_hand": ActionRepresentation.ABSOLUTE}

deux_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego", "left_hand_grasp", "right_hand_grasp"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=PARTS),
    "action": ModalityConfig(
        delta_indices=list(range(30)),
        modality_keys=PARTS,
        action_configs=[ActionConfig(rep=REPRESENTATION[k], type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
                        for k in PARTS],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(deux_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)

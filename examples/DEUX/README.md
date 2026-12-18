# DEUX

DEUX 양팔 로봇(팔 7축 × 2, 핸드 7모터 × 2, 카메라 3대)에서 GR00T N1.7과 LeRobot 정책을 학습하고 실행하는 예제입니다. 전체 사용법은 DEUX 문서의 빨래 개기 페이지에 있습니다.

녹화(MCAP)를 LeRobot 데이터셋으로 바꾸는 변환기는 [DEUXLerobot](https://github.com/xyz-wook/DEUXLerobot)에 있습니다.

## 파일

| 경로 | 내용 |
|---|---|
| `deux_config.py` | GR00T 모달리티 설정. 카메라 3대, 관절 28개(왼팔, 오른팔, 왼손, 오른손), 30스텝 청크. 팔은 상대값, 손은 절댓값 |
| `modality.json` | GR00T 데이터셋의 `meta/modality.json` (기본 카메라 3대) |
| `deux_policy/` | 관측·액션 정의, 정책 서버 통신 규약, 어댑터 제어 로직, LeRobot 정책 서버 |
| `ros2/deux_policy_adapter.py` | 로봇 PC에서 실행하는 ROS 2 노드. GR00T 서버와 LeRobot 서버 모두에 붙습니다 |
| `tools/flatten_dataset.py` | DEUXLerobot v3 데이터셋(부위별 feature)을 LeRobot 정책용 28차원 벡터 데이터셋으로. `--uniform-size`: Diffusion용 |
| `tools/write_gr00t_modality.py` | 데이터셋의 카메라 구성에 맞는 `meta/modality.json` 생성 |
| `tools/openloop_eval.py` | 로봇 없이 시연 데이터로 정책 서버 평가 |
| `tools/replay_sim.py` | MuJoCo에서 관절만 움직여 시연과 예측 동작 재생 (`deux_description` 필요) |
| `training/train_lerobot.sh` | ACT, Diffusion, SmolVLA 학습 예시 |
| `tests/` | 단위 테스트, 가짜 ROS와 가상 로봇으로 돌리는 어댑터 테스트, LeRobot 서버 테스트 |

## 빠른 시작 (저장소 최상위에서)

```bash
# GR00T 학습 (데이터셋은 LeRobot v2.1 + meta/modality.json)
USE_WANDB=0 MAX_STEPS=40000 SAVE_STEPS=10000 GLOBAL_BATCH_SIZE=16 \
uv run bash examples/finetune.sh --base-model-path nvidia/GR00T-N1.7-3B \
    --dataset-path <dataset> --modality-config-path examples/DEUX/deux_config.py \
    --embodiment-tag NEW_EMBODIMENT --output-dir outputs/gr00t_deux

# GR00T 정책 서버
uv run python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path examples/DEUX/deux_config.py --port 5555

# LeRobot 정책 서버 (별도 가상 환경)
pip install -e "examples/DEUX[server,sim]"
python -m deux_policy.server --policy-path <checkpoint>/pretrained_model --port 5555

# 로봇 PC
pip install -e examples/DEUX
python3 examples/DEUX/ros2/deux_policy_adapter.py --ros-args -p server_host:=<GPU PC 주소>
```

## 테스트

```bash
cd examples/DEUX
pytest tests/test_core.py tests/test_adapter_fake_ros.py      # ROS를 source하지 않은 셸에서
DEUX_TEST_CKPTS=<체크포인트 폴더> pytest tests/test_lerobot_server.py
```

`test_adapter_fake_ros.py`는 rclpy 대신 `tests/fake_ros`를 씁니다. DDS를 쓰지 않으므로 실제 로봇에 명령이 나가지 않습니다.

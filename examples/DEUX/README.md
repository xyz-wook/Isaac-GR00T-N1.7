# DEUX

DEUX 양팔 로봇(팔 7축 × 2, 핸드 7모터 × 2, 카메라 3대)에서 GR00T N1.7 정책을 학습하고 실행하는 예제입니다. 전체 사용법은 DEUX 문서의 Imitation Learning 페이지에 있습니다.

녹화(MCAP)를 LeRobot 데이터셋으로 바꾸는 변환기는 [DEUXLerobot](https://github.com/xyz-wook/DEUXLerobot)에 있습니다. ACT, Diffusion, SmolVLA 같은 LeRobot 정책은 이 예제에서 다루지 않습니다. DEUXLerobot으로 데이터셋을 만든 뒤 [LeRobot](https://github.com/huggingface/lerobot)의 공식 도구로 학습합니다([문서](https://huggingface.co/docs/lerobot)).

## 파일

| 경로 | 내용 |
|---|---|
| `deux_config.py` | GR00T 모달리티 설정. 카메라 3대, 관절 28개(왼팔, 오른팔, 왼손, 오른손), 30스텝 청크. 팔은 상대값, 손은 절댓값 |
| `modality.json` | GR00T 데이터셋의 `meta/modality.json` (기본 카메라 3대) |
| `deux_policy/` | 관측·액션 정의, 정책 서버 통신 규약(GR00T 서버와 같음), 어댑터 제어 로직 |
| `ros2/deux_policy_adapter.py` | 로봇 PC에서 실행하는 ROS 2 노드. GR00T 정책 서버에 붙습니다 |
| `tools/write_gr00t_modality.py` | 데이터셋의 카메라 구성에 맞는 `meta/modality.json` 생성 |
| `tools/make_start_pose.py` | 녹화한 에피소드의 첫 프레임으로 어댑터 시작 자세 파일(`start_pose_file`) 생성 |
| `tools/openloop_eval.py` | 로봇 없이 시연 데이터로 정책 서버 평가 |
| `tools/replay_sim.py` | MuJoCo에서 관절만 움직여 시연과 예측 동작 재생 (`deux_description` 필요) |
| `tests/` | 단위 테스트, 가짜 ROS와 가상 로봇으로 돌리는 어댑터 테스트 |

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

# 오픈루프 평가와 동작 재생 (별도 가상 환경)
pip install -e "examples/DEUX[eval,sim]"

# 로봇 PC
pip install -e examples/DEUX
python3 examples/DEUX/ros2/deux_policy_adapter.py --ros-args -p server_host:=<GPU PC 주소>
```

## 테스트

```bash
cd examples/DEUX
pytest tests      # ROS를 source하지 않은 셸에서
```

`test_adapter_fake_ros.py`는 rclpy 대신 `tests/fake_ros`를 씁니다. DDS를 쓰지 않으므로 실제 로봇에 명령이 나가지 않습니다.

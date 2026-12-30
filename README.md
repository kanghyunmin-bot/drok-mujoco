# DRoK MuJoCo

[**Ubuntu 설치 파일**](https://github.com/kanghyunmin-bot/drok-mujoco/releases/latest) · [사용법](#조종하기) · [모터 16대](docs/motors.md) · [로봇 모델](docs/model.md) · [검증과 빌드](docs/verification.md)

궤도 로봇 DRoK의 6축 팔과 그리퍼, 플리퍼 4개, 좌우 궤도를 조종합니다. 왼쪽의 실시간 MuJoCo 화면에서 손끝을 끌고 오른쪽의 원형 조이스틱으로 주행합니다. 비포장도로, 7단 계단, 곡면, 자갈밭을 선택할 수 있습니다.

![MuJoCo 실시간 영상과 그리퍼, 조이스틱, 플리퍼를 배치한 험지 조종 화면](docs/joystick.jpg)

## Ubuntu에 설치하기

**Ubuntu 24.04 또는 26.04 데스크톱 · x86-64**에서 사용합니다. OpenGL과 X11 또는 XWayland가 필요합니다. MuJoCo를 미리 설치할 필요는 없습니다. 첫 실행 때 인터넷에서 버전과 해시가 고정된 Python 패키지를 받아 사용자별 가상환경에 설치합니다.

1. [Release](https://github.com/kanghyunmin-bot/drok-mujoco/releases/latest)에서 `.deb`와 `SHA256SUMS`를 같은 새 폴더에 받습니다.
2. 그 폴더에서 아래 명령으로 검사하고 설치합니다.
3. 앱 메뉴의 **DRoK MuJoCo**를 열거나 터미널에서 `drok-mujoco`를 실행합니다. 실행할 때는 일반 사용자 권한을 사용하세요.

```bash
sha256sum -c SHA256SUMS && sudo apt install ./drok-mujoco_*_amd64.deb
drok-mujoco
```

| 명령 | 실행 내용 |
| --- | --- |
| `drok-mujoco` | 험지 MuJoCo 창과 [조이스틱 화면](http://127.0.0.1:8801/) |
| `drok-mujoco control` | 평지 MuJoCo 창과 [조이스틱 화면](http://127.0.0.1:8792/) |
| `drok-mujoco demo` | 평지 로봇팔 자동 시연 |
| `drok-mujoco terrain` | 험지 MuJoCo 창만 열기 |
| `drok-mujoco check` | 그래픽 창 없이 네 구간 주행 검사 |
| `drok-mujoco setup` | 사용자 전용 Python 환경 준비 |

두 창을 여는 모드에서는 MuJoCo 창을 닫으면 해당 시뮬레이션이 종료됩니다. 브라우저가 열리지 않으면 위 표의 주소를 같은 PC에서 여세요. 다른 포트를 쓰려면 `drok-mujoco field --port 8810`처럼 지정합니다.

## 조종하기

- **주행**은 오른쪽 조이스틱을 원하는 방향으로 끌면 됩니다. 중심에서 멀수록 명령이 커집니다. 놓거나 창을 전환하면 정지 명령이 들어가고 차체가 감속합니다. W·A·S·D 키도 사용할 수 있습니다.
- **그리퍼**는 영상 위의 주황색 점이나 손가락을 잡아 움직입니다. 오른쪽 열기·닫기로 손가락 간격을 바꿉니다.
- **플리퍼**는 앞과 뒤 슬라이더로 각각 좌우 한 쌍을 조절합니다. 상단에서 지형을 바꾸면 해당 구간의 출발점으로 이동합니다.
- **카메라**는 왼쪽 MuJoCo 화면의 빈 곳을 드래그해 회전합니다. 휠로 확대하고 오른쪽 버튼을 누른 채 끌면 시점이 이동합니다. Viser 3D에서는 간략한 로봇 형상으로 전환됩니다.
- **물리 정보 → 모터 16대**에서 행을 선택하면 제조사 제원, 적용한 전달비, 모터별 추정 토크와 현재 한도가 보입니다. [계산 근거와 가정](docs/motors.md)을 확인하세요.
- **MuJoCo 단축키**로는 Space 일시정지, F5 자동·수동 전환, F6 초기화, F7 관절축 표시, Enter 관절 선택을 지원합니다.

![모터별 토크와 한도, 선택한 모터의 제조사 정보](docs/motors.jpg)

## 소스에서 실행하기

[Python용 MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html)가 설치돼 있으면 저장소에서 `./mujoco.sh` 또는 `./mujoco.sh --terrain`으로 창을 열 수 있습니다. 조종까지 사용할 때는 다음 명령을 실행하세요. Ubuntu의 `python3-venv`가 필요합니다.

```bash
git clone https://github.com/kanghyunmin-bot/drok-mujoco.git
cd drok-mujoco
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
./terrain.sh --open
```

평지 조종은 `./control.sh --open`으로 실행합니다. 기존 관절별 Viser 패널은 소스에서 `./mujoco.sh --viser --open`으로 열 수 있습니다. 제어는 로컬 Zenoh 세션을 사용합니다. 시뮬레이션 전용이며 실물 로봇 제어, 외부 PC 영상 중계, 강화학습은 이 배포판에 들어 있지 않습니다.

## 설치 문제와 삭제

첫 실행 중 다운로드가 끊기면 `drok-mujoco setup`을 다시 실행하세요. 패키지 버전은 `drok-mujoco --version`으로 확인합니다. Ubuntu 패키지 삭제 명령은 `sudo apt remove drok-mujoco`입니다. 사용자 환경과 실행 기록은 각각 `~/.local/share/drok-mujoco`와 `~/.local/state/drok-mujoco`에 유지됩니다. XDG 경로를 설정하면 해당 위치를 사용합니다.

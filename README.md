# DRoK MuJoCo

[**Ubuntu 설치 파일**](https://github.com/kanghyunmin-bot/drok-mujoco/releases/latest) · [사용법](#조종하기) · [로봇 모델](docs/model.md) · [검증과 빌드](docs/verification.md)

궤도 로봇 DRoK의 6축 팔과 그리퍼, 플리퍼 4개, 좌우 궤도를 조종합니다. MuJoCo 창에서 접촉과 움직임을 보고 같은 PC의 Viser 화면에서 손끝을 끌어 보세요. 비포장도로, 7단 계단, 곡면, 자갈밭을 선택할 수 있습니다.

![산길을 주행하는 DRoK의 MuJoCo 시뮬레이션](docs/terrain-trail.jpg)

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
| `drok-mujoco` | 험지 MuJoCo 창과 [브라우저 조종](http://127.0.0.1:8801/) |
| `drok-mujoco control` | 평지 MuJoCo 창과 [브라우저 조종](http://127.0.0.1:8792/) |
| `drok-mujoco demo` | 평지 로봇팔 자동 시연 |
| `drok-mujoco terrain` | 험지 MuJoCo 창만 열기 |
| `drok-mujoco check` | 그래픽 창 없이 네 구간 주행 검사 |
| `drok-mujoco setup` | 사용자 전용 Python 환경 준비 |

두 창을 여는 모드에서는 MuJoCo 창을 닫으면 해당 시뮬레이션이 종료됩니다. 브라우저가 열리지 않으면 위 표의 주소를 같은 PC에서 여세요. 다른 포트를 쓰려면 `drok-mujoco field --port 8810`처럼 지정합니다.

## 조종하기

- **그리퍼**에서 손가락이나 가운데 주황색 점을 드래그합니다. 이동 방향을 화면, XY, XZ, Z 중에서 고르고 열기·절반·닫기로 간격을 변경합니다.
- **플리퍼와 주행**을 펼쳐 전진·후진·회전과 플리퍼 각도를 조절합니다. 험지의 **시험 구간**을 바꾸면 해당 구간의 시작 위치로 이동합니다.
- **카메라**는 MuJoCo와 Viser에서 각각 회전할 수 있습니다. 빈 곳을 왼쪽 버튼으로 끌고 휠로 확대합니다.
- **MuJoCo 단축키**로는 Space 일시정지, F5 자동·수동 전환, F6 초기화, F7 관절축 표시, Enter 관절 선택을 지원합니다.

![Viser에서 그리퍼의 주황색 점을 잡아 이동한 모습](docs/viser-gripper.jpg)

## 소스에서 실행하기

[Python용 MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html)가 설치돼 있으면 저장소에서 `./mujoco.sh` 또는 `./mujoco.sh --terrain`으로 창을 열 수 있습니다. 조종까지 사용할 때는 다음 명령을 실행하세요. Ubuntu의 `python3-venv`가 필요합니다.

```bash
git clone https://github.com/kanghyunmin-bot/drok-mujoco.git
cd drok-mujoco
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
./terrain.sh --open
```

평지 조종은 `./control.sh --open`으로 실행합니다. 제어는 로컬 Zenoh 세션을 사용합니다. 시뮬레이션 전용이며 실물 로봇 제어, 외부 PC 영상 중계, 강화학습은 이 배포판에 들어 있지 않습니다.

## 설치 문제와 삭제

첫 실행 중 다운로드가 끊기면 `drok-mujoco setup`을 다시 실행하세요. 패키지 버전은 `drok-mujoco --version`으로 확인합니다. Ubuntu 패키지 삭제 명령은 `sudo apt remove drok-mujoco`입니다. 사용자 환경과 실행 기록은 각각 `~/.local/share/drok-mujoco`와 `~/.local/state/drok-mujoco`에 유지됩니다. XDG 경로를 설정하면 해당 위치를 사용합니다.

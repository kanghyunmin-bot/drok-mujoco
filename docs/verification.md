# 검사와 배포

## 소스 검사

저장소 루트에서 [설치 안내](../README.md)의 가상환경을 준비합니다. 검사마다 `checks`에 새 결과 디렉터리가 생깁니다.

```bash
.venv/bin/python src/verify.py
.venv/bin/python src/check_field.py
```

- `verify.py`는 기준 관절 원점과 축, 관성, 팔 메쉬 7개의 해시, 순기구학, 역기구학, 차체와 그리퍼 동작을 확인합니다. [기준 자료](../tests/reference)는 DARM 모델에서 가져온 수치와 해시입니다.
- `verify.py`의 모터 검사는 URDF·MJCF의 13축 힘 상한, 양방향 포화, 속도별 구동과 제동, 출력 제약, 초기화, 16대 환산값을 비교합니다.
- `check_field.py`는 주행 거리, 7개 계단의 접촉, 자갈 이동, 잘못된 명령 처리와 물리 경고를 검사합니다. 패키지의 `drok-mujoco check`도 같은 검사를 실행합니다.

### 창과 브라우저 검사

Ubuntu의 Xvfb와 xauth를 사용합니다. 브라우저 검사는 Google Chrome과 Playwright가 필요합니다. 일반 사용자 계정에서 별도 가상 디스플레이를 사용하세요.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
xvfb-run -a -s "-screen 0 1600x1000x24 -nolisten tcp" .venv/bin/python src/check_window.py
xvfb-run -a -s "-screen 0 1600x1000x24 -nolisten tcp" .venv/bin/python src/check_station.py
xvfb-run -a -s "-screen 0 1600x1000x24 -nolisten tcp" .venv/bin/python src/check_joystick.py
xvfb-run -a -s "-screen 0 1600x1000x24 -nolisten tcp" .venv/bin/python src/check_joystick.py --terrain
```

`check_station.py`는 별도 Viser 조종 모드를 확인합니다. `check_joystick.py`는 실제 브라우저에서 MuJoCo 카메라 회전·확대·이동, 그리퍼 역기구학, 플리퍼, 대각선 회전과 입력 해제, 포커스 이동, 통신 단절, 모터 16대 표시를 검사합니다. `--executable /usr/bin/drok-mujoco`를 추가하면 설치판으로 동일한 검사를 실행합니다.

## Ubuntu 패키지

Ubuntu에서 `dpkg-deb`로 빌드합니다. 빌드와 설치는 분리되어 있습니다. `VERSION`과 동일한 Git 태그에서 빌드하면 커밋 시간이 파일 시각의 기준이 됩니다.

```bash
./packaging/build-deb.sh
(cd dist && sha256sum -c SHA256SUMS)
sudo apt install ./dist/drok-mujoco_*_amd64.deb
drok-mujoco setup
drok-mujoco check
xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" "$(drok-mujoco setup)" tests/check_package.py
```

패키지 검사는 일반 사용자가 쓰기 불가능한 시스템 경로에서 실행합니다. 디스플레이가 없을 때의 안내, 한글·공백이 포함된 XDG 경로, MuJoCo 프레임, Zenoh 수신, 조이스틱과 모터 정보 표시 요소, 무조코 영상 프레임, 주행·정지 명령, 종료 후 포트 해제를 확인합니다.

[GitHub Actions](../.github/workflows/ubuntu.yml)는 PR과 수동 실행에서 빌드 및 설치를 검사합니다. `VERSION`과 일치하는 `vX.Y.Z` 태그를 푸시하면 같은 검사 후 `.deb`와 `SHA256SUMS`가 첨부된 초안이 생깁니다. 관리자는 검사 로그와 첨부 파일을 확인하고 릴리스 설명을 추가해 게시합니다.

## 검증 범위

시뮬레이션은 Ubuntu 24.04의 Python 3.12와 Ubuntu 26.04의 Python 3.14에서 확인했습니다. 설치 검사는 x86-64 컨테이너와 소프트웨어 OpenGL을 사용했습니다. 실제 모니터, GPU 드라이버, 다른 CPU 아키텍처에 따라 창 동작과 속도가 달라질 수 있습니다.

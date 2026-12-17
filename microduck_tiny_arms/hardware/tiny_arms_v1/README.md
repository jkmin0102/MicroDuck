# Microduck 티라노팔 실물 시험

양쪽 어깨에 **FEETECH FS0307**을 하나씩 장착하고 **Seeed Studio XIAO RP2040 (102010428)** 한 장으로 두 팔을 제어한다. 양팔은 같은 타이밍에 움직이고 기존 Microduck 보행 정책은 원래 관절을 계속 제어한다. 코드는 이 폴더의 `main.py`다.

| 부품 | 수량 | 사양 및 주문 참고 |
|---|---:|---|
| FEETECH FS0307 | 2 | 4.4g, 20 × 8.3 × 17.3mm, 아날로그 위치 서보. [제조사 데이터시트](https://akizukidenshi.com/goodsaffix/fs0307.pdf) · [국내 제품 목록](https://www.devicemart.co.kr/goods/view?no=1273293) · [Pololu](https://www.pololu.com/product/3420) |
| Seeed Studio XIAO RP2040 | 1 | 표준형 102010428. [공식 핀맵](https://wiki.seeedstudio.com/XIAO-RP2040/) · [국내 제품 목록](https://www.devicemart.co.kr/goods/view?no=14440616) |
| 조정된 5V 전원 | 1 | 서보 시험용 5V, 최소 2A 공급 가능. 시작할 때 전압을 측정한다. 전류 제한형 실험실 전원 권장 |
| 순간 버튼, 서보 전원 스위치, 케이블 및 장착부 | 각 2, 1, 필요 수량 | 버튼은 누르면 접점이 닫히는 방식. XIAO용 USB-C 데이터 케이블과 서보 커넥터 맞은편의 배선 포함 |

FS0307은 4.8V에서 제조사 정지 토크가 약 0.049N·m이며 축이 막혔을 때의 전류가 개당 0.4A다. 이 값은 연속 사용 정격이 아니므로 팔이나 기구 끝점이 막힌 채로 힘을 계속 주지 않는다. Pololu가 3.3V 제어 신호 호환을 확인했다. 3.3V는 신호 전압이고, 서보 전원은 5V다. [FEETECH 사양서](https://akizukidenshi.com/goodsaffix/fs0307.pdf) · [Pololu 입력 설명](https://www.pololu.com/product/3420)

지난 평지 시뮬레이션은 움직이는 팔 10g과 몸통에 고정된 장착부 5g을 한쪽당 가정했다. 실제 서보 두 개만 약 8.8g이므로 팔·혼·브래킷·나사·배선과 몸통에 장착되는 보드·전원의 무게도 따로 기록한다. 시뮬레이션에서 어깨 토크 최고 표본은 약 5.9mN·m였고, 이는 가정한 서보 모델로 계산한 값이다. 출력축은 좌우 어깨에서 몸통을 가로지르는 방향으로, 팔의 손끝은 몸통 앞쪽을 향하게 둔다. 모터는 몸통 가까이 두고 케이블은 관절과 떨어진 곳에 고정한다.

## 배선

| 연결 | 목적 |
|---|---|
| XIAO D0 / GPIO26 → 왼쪽 서보 신호 | 50Hz PWM |
| XIAO D1 / GPIO27 → 오른쪽 서보 신호 | 50Hz PWM |
| XIAO D2 / GPIO28 → 버튼 → GND | 2초 대기 뒤 8초간 팔 움직이기 |
| XIAO D3 / GPIO29 → 버튼 → GND | 첫 누름에서 중립 제어 활성화. 동작 중 누르면 팔을 중립으로 복귀 |
| 별도 5V 전원 `+` → 전원 스위치 → 두 서보 V+ | 서보 전원 |
| 별도 전원 `−` → 두 서보 GND와 XIAO GND | 공통 신호 기준 |

벤치에서는 PC의 USB로 XIAO에 전원을 공급하고, 서보 V+는 별도 5V 전원에만 연결한다. 두 전원은 GND만 공유한다. 연결 전 실제 서보 커넥터의 V+·GND·신호 핀을 확인한다. 무선 보행 시험에서 하나의 휴대용 5V 전원을 쓰는 경우 PC USB를 분리한 다음 5V를 XIAO `5V`와 서보 전원으로 각각 분기한다. 로봇 본체의 Dynamixel 버스와 전원은 팔 회로에서 분리한다. [Seeed 전원 및 핀 사양](https://wiki.seeedstudio.com/XIAO-RP2040/#hardware-overview)

## 설치와 첫 시험

1. [XIAO RP2040용 MicroPython UF2](https://www.micropython.org/download/SEEED_XIAO_RP2040/)의 안정 릴리스를 보드에 설치한다. 펌웨어를 복사하는 동안 서보 전원은 끈다. 연결된 포트를 확인한 뒤 아래 명령으로 `main.py`를 보드에 복사한다.

   ```bash
   uvx mpremote connect /dev/ttyACM0 fs cp waveform.py :waveform.py
   uvx mpremote connect /dev/ttyACM0 fs cp main.py :main.py
   uvx mpremote connect /dev/ttyACM0 reset
   ```

2. 팔을 장착하기 전에 빈 혼으로 D3을 눌러 1500µs 중립을 맞춘다. 전원을 끄고 혼을 중립 자세에 가깝게 설치한다. 거울처럼 설치한 양쪽이 함께 올라가는지 본다. 방향이 반대라면 해당 `DIRECTION` 부호를 바꾼다. 좌우 중립은 `CENTER_US`로 조금씩 맞춘다.
3. 첫 장착 시험은 기본값 `AMPLITUDE_US = 50`으로 한다. 두 팔의 전 구간에서 머리·다리·배선과 간섭이 없으면 150µs로 늘린 뒤 다시 복사한다. 데이터시트 환산으로 약 ±5°와 ±15°이며 실제 각도는 혼에 표시를 붙여 확인한다. 부팅 시 PWM은 꺼져 있다. **D3 → D2** 순서로 누르면 팔이 중립으로 간 뒤 정해진 시간만 움직이고 다시 중립을 유지한다. 동작 중 D3은 약 0.6초에 걸쳐 중립으로 복귀시킨다. 즉시 전원을 끊으려면 서보 전원 스위치를 사용한다.
4. **받침대에서 팔만 움직이기 → 서서 팔 움직이기 → 팔 중립 상태로 보행 → 팔을 움직이며 보행** 순으로 확인한다. 두 보행 시험에서는 같은 속도 명령과 같은 거리 또는 시간으로 비교한다. 보행 시험에는 바닥에 걸리는 USB나 전원선을 두지 않는다.

소프트웨어는 호스트에서 버튼 입력, PWM 범위, 동작 종료와 중립 복귀를 검증한다. 실제 GPIO 파형과 장착 후 동작은 보드가 연결된 상태에서 확인해야 한다.

## MuJoCo에서 같은 구성 재생

`scripts/evaluate_motorized_arms.py`는 FS0307의 4.8V 사양을 적용한다. 모터 외형은 20 × 8.3 × 17.3mm이고 질량은 한 개당 4.4g이다. 정지 토크와 무부하 속도는 각각 0.049N·m와 10.47rad/s로 근사한다. 이 두 점으로 선형 토크–속도 한계를 구성하며 위치 제어 게인과 반사 관성은 추정값이다. XIAO는 몸통 뒤에 장착된 2g 보드로 가정했다. 제어기의 전기 회로는 모델링하지 않고 `waveform.py`에서 실제 제어 코드와 같은 명령을 만들어 50Hz로 적용한다.

팔 중립 유지와 팔 흔들기 시험은 동일한 초기 위치와 속도에서 시작한다. 두 시험 모두 9초부터 전진을 명령한다. 팔 흔들기는 5–13초이며, 마지막 3초는 팔을 중립으로 되돌린 상태에서 계속 걷는다. 팀의 기존 61D 관측, 14D 행동과 보행 체크포인트를 사용한다.

```bash
# 이 실험 worktree에서 실행
PYTHONPATH=src ../microduck_rl/.venv/bin/python scripts/evaluate_motorized_arms.py \
  --output logs/fs0307_xiao/NEW_RUN --angle-deg 15 --video
```

## OpenSpiRobs 꼬리 실험

기존 티라노 모델에 `--style tyranno --spiral-tail`을 지정하면 케이블 구동 꼬리를 사용한다. 펼친 길이는 110mm, 뿌리 폭은 24mm, 끝 폭은 7mm다. `spiral_tail_design.json`에 스파이럴 계수와 원본 도구에서 추출한 대칭 사다리꼴 단면을 기록했다. [OpenSpiRobs 설계 도구](https://github.com/ZhanchiWang/Open-Spiral-Robots/tree/731eba4e3f097ff2a6c367f0e90a973099edb1f1/design-tool)

기본은 두 축이다. 16개 마디마다 같은 사다리꼴 판을 90° 돌려 겹쳐 십자 단면을 만들었다. 몸통 뒤 XIAO 보드 아래에 두 개의 FEETECH FS0307 서보 모델을 배치했다. 지름 12mm 드럼 하나는 상·하 케이블을, 다른 드럼은 좌·우 케이블을 움직인다. 한쪽 케이블을 당길 때 반대쪽에 여유가 생긴다. MuJoCo에서는 마디마다 교차하는 수동 스프링 힌지 두 개를, 케이블에는 당길 때만 힘이 전달되는 공간 힘줄을 둔다. 십자 꼬리 14g과 서보별 구동부 5g은 시제품 질량 가정이다. `--tail-axes 1`로 상하 전용 9g 꼬리를 재현할 수 있다.

같은 팔 동작과 전진 명령에서 꼬리 서보 중립과 두 축 구동을 비교한다. `*_tail.npy`에는 몸통 좌표계 기준 꼬리 끝의 앞·좌·위 위치(m), 바닥 접촉 여부, 서보별 실측각(rad), 서보별 명령각(rad)이 기록된다. 결과 JSON은 같은 기준 자세에서 원본, 얼굴만 변경, 팔과 보드 추가, 꼬리를 포함한 전체 모델의 질량과 무게중심, 무게중심 기준 관성을 비교한다. 얼굴 외장은 렌더링 전용이며 실물 외장의 질량은 물성 계산에 반영해야 한다. `scripts/render_tyranno_concept.py <output.png> --spiral-tail`로 꼬리와 후면 구동부를 볼 수 있다.

실물 제작에는 원본 도구의 CAD 내보내기, 뒤판 고정구와 케이블 가이드 설계, TPU 질량과 굽힘 강성 측정이 남아 있다. [OpenSpiRobs 비상업 라이선스](https://github.com/ZhanchiWang/Open-Spiral-Robots/blob/731eba4e3f097ff2a6c367f0e90a973099edb1f1/LICENSE)

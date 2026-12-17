# MicroDuck 시뮬레이션 기록

[프로젝트 개요](../README.md)

## 동작 전환 재생

아래 명령은 연구실의 실험 환경에서 사용한 명령이다. 해당 실험에서 사용한 정책 가중치와 실행 설정이 필요하다. 이 문서에 첨부한 CSV와 영상은 가중치 없이 열 수 있다.

```bash
cd microduck_rl
uv run python scripts/play_roulade_ground_pick.py --full-sequence
```

뷰어에서 **Play**를 누르면 누운 자세에서 시작해 최종 기립까지 진행한다. **Reset Environment**로 초기 자세를 다시 설정할 수 있다. 제어 주기는 0.02초다. 아래는 해당 실행에 사용한 정책 파일의 식별 정보다.

| 제어 단계 | 기록에서 확인할 정책 |
|---|---|
| 누운 자세에서 기립 | `microduck_recovery_supine` · seed 42 · `model_4999.pt` |
| 앉기 및 일어서기 | `alpha_sitstand.onnx` · 배포 리비전 `665ae4eb` |
| 앞구르기 | `microduck_roulade` · `model_4999.pt` |
| 보행과 정지 | `velstand` · `model_4999.pt` |
| 바닥 숙이기와 복귀 | `ground_pick` · `model_4999.pt` |

원본 가중치 확인용 [SHA-256 목록](data/policy-sha256.csv)과 비교한다. 로봇은 바퀴가 없는 다리형이며, 각 정책의 관절 순서와 기준 자세, 명령 해석을 일치시켜야 한다. GroundPick은 입 끝을 바닥으로 내렸다가 다시 일어서는 동작이다.

## 전환 시간을 바꿔 비교하기

앞구르기, 보행, 바닥 숙이기의 세 정책만 연결한 실험이다. 같은 워크스페이스에서 두 명령을 각각 실행한다.

```bash
uv run python scripts/play_roulade_ground_pick.py --walk
uv run python scripts/play_roulade_ground_pick.py --walk --stand-hold-seconds 0.25 --preparation-seconds 0.5
```

[실험별 집계](data/policy-switch.csv)에서 `roll_bend`는 앞구르기와 숙이기 두 정책, `roll_walk_bend`와 `short_wait`는 보행을 추가한 기본 설정과 대기 단축 설정, `five_policies`는 전체 동작을 가리킨다. 각 조건은 seed 42를 사용했다. 최종 기립 단계 진입 시각의 중앙값은 해당 단계에 도달한 환경만 집계한다.

- [환경 0 전환 기록](data/transitions.csv)의 `time_s`는 시뮬레이션이 시작된 뒤 경과한 시간이다. 기립 복구는 1.66초에 끝났고, 앞구르기는 6.20초, 보행의 전진 명령은 9.08초, 바닥 숙이기는 13.98초에 시작했다.
- [다섯 정책의 환경별 결과](data/sequence-worlds.csv)에서 `final_stable`은 마지막 1초의 기립 유지, `success`는 전체 조건 통과를 나타낸다. 전체 조건에는 3초 보행 중 전진 거리 0.30 m 이상, 보행 단계에서의 낙상 방지, 입 끝 높이 3 cm 이내, 최종 기립과 정해진 구간의 머리·목 접촉 제한이 포함된다.
- 접촉 판정에 쓰인 1 N은 평가 기준값이다. 각 환경의 측정값은 `gp_peak_head_force_n` 열에 있다. 접촉 평가는 앞구르기를 마친 뒤의 정해진 구간에 적용했다.

## 개조 모델의 세 가지 실험

| 실험 | 기록과 해석 |
|---|---|
| 팔과 꼬리 구동 | [기존 보행 정책의 움직임](data/arm-tail-walk.csv)에서 `tail_neutral`과 `tail_curling`을 비교한다. 0.20 m/s 명령으로 9~13초 구간을 관측했다. 조건별 64회, seed 42다. |
| 속도 추종 | [명령별 평가](data/speed.csv)는 선택된 501회차 정책의 검증 결과다. 정지 조건을 포함한 5가지 속도에서 각각 16개 환경을 사용했다. `median_forward_m_s`는 전진 속도의 중앙값이고 `resumed_stand`는 정지 후 기립 복귀 횟수다. |
| 꼬리 타격 | [반동 비교](data/recoil.json)는 같은 시작 위치에서 `gentle`과 `with_recoil`을 비교했다. 두 조건에서 스윙 속도도 달라졌으므로 결과는 두 제어 설정 전체의 차이를 나타낸다. `out_of_reach`는 공이 닿지 않는 대조 조건이다. |

## 영상과 시뮬레이션 시간

- 기본형은 35초 평가 영상에서 환경 0의 처음 19초를 원래 속도(1배속)로 재생한다. 전환 구간 그림은 같은 환경에서 기록한 시각을 사용했다.
- 티라노 모델의 보행은 9초 시연 영상을 원래 속도로 재생한다. 속도 표는 별도 검증 집계에서 가져왔다.
- 꼬리 타격은 제공된 두 조건의 비교 영상을 같은 순서로 반복 재생한다.

모든 값은 기존 시뮬레이션 기록에서 정리했다. 시간 단위는 초, 길이는 m, 각도는 도로 표시했으며 표에서 환산한 값은 해당 열에 단위를 표기했다.

# MicroDuck 3D 모델

[MicroDuck 기본형](MicroDuck.stl)과 [티라노](Tyranno.stl)를 열면 GitHub의 3D 뷰어에서 각 로봇을 살펴볼 수 있다. 왼쪽 버튼을 누른 채 드래그하면 시점이 회전한다. 오른쪽 버튼으로 드래그하면 화면을 이동하고, 휠을 굴리면 확대하거나 축소할 수 있다.

## 두 모델을 같은 축척으로 비교하기

[컬러 3D 뷰어](https://jkmin0102.github.io/MicroDuck/)를 열면 두 로봇을 브라우저에서 바로 볼 수 있다. 오프라인에서는 [HTML 파일](../index.html)을 **Download raw file**로 저장한 뒤 Chrome이나 Edge에서 연다.

- **나란히**를 선택하면 같은 시점에서 기본형과 티라노의 머리, 어깨, 몸통 뒤쪽을 비교할 수 있다.
- **꼬리 확대**를 누르면 티라노의 두 구동축에서 꼬리 끝까지 이어진 케이블을 따라가며 볼 수 있다. **전체 보기**를 누르면 앞서 선택한 모델로 돌아간다.
- **시점 초기화** 버튼이나 더블 클릭으로 처음 각도로 돌아간다. 화면을 터치할 때는 한 손가락으로 회전하고 두 손가락으로 확대하거나 이동한다.

## 형상과 자세

[저장소의 모델 정의](https://github.com/jkmin0102/MicroDuck/tree/37b1bb73a23924cb7cefcd9aafe1fe38d75a36e2/microduck_tyranno_tail_tap/src/mjlab_microduck/robot)를 바탕으로 발바닥이 같은 높이에 오도록 두 로봇을 배치했다. 두 모델은 관절 자세를 고정한 외형 비교용이다. 동작 영상과 실험 결과는 [프로젝트 README](../../README.md)에서 확인할 수 있다.

| 모델 | 구성과 근거 |
|---|---|
| MicroDuck | [부품 배치](../../microduck_rl/src/mjlab_microduck/robot/microduck/robot_allcollisions.xml)와 [기준 관절각](../../microduck_rl/src/mjlab_microduck/robot/microduck_constants.py)에 따라 조립했다. |
| 티라노 | [꼬리 타격 실험 버전](../../microduck_tyranno_tail_tap/src/mjlab_microduck/robot/tyranno.py)의 머리 외장, 소형 팔과 어깨 서보, 후면 구동부를 반영했다. 양쪽 어깨는 [시각화 코드](../../microduck_tyranno_tail_tap/scripts/render_tyranno_mounts.py)에 따라 0.20 rad로 두었다. |
| 티라노 꼬리 | [설계값](../../microduck_tyranno_tail_tap/hardware/tiny_arms_v1/spiral_tail_design.json)과 [구동 모델](../../microduck_tyranno_tail_tap/src/mjlab_microduck/robot/spiral_tail.py)에 따라 길이 110 mm의 꼬리를 16개 마디로 구성했다. 각 마디에는 서로 직교하는 두 판이 있고 케이블 4개가 양 축을 따라 지나간다. |

웹에서 빠르게 열 수 있도록 삼각형 수를 줄이고 각 부품의 시각 형상을 하나의 STL로 묶었다. 좌표 단위는 mm다. 제작과 치수 검토에는 원본 설계를 사용한다.

## 출처와 이용 조건

- 원본 3D 모델 © [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl). [원본 모델 이용 조건](../../microduck_tyranno_tail_tap/LICENSE-MODELS.md)과 [원본 코드 라이선스](../../microduck_tyranno_tail_tap/LICENSE)를 참조한다.
- 인천대학교 FCSL은 원본 모델을 바탕으로 티라노의 외장과 팔, 꼬리를 추가했다. 두 STL 및 컬러 뷰어에 포함한 3D 형상은 원본을 조립·경량화한 수정본이며 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)으로 배포한다.
- 꼬리의 단면 설계에는 [ZhanchiWang / Open-Spiral-Robots](https://github.com/ZhanchiWang/Open-Spiral-Robots/tree/731eba4e3f097ff2a6c367f0e90a973099edb1f1)의 설계 방법을 참고했다.

# brain_verifier_Research

작은 확산 모델을 PyTorch로 직접 짜서 재질의 질감(천, 나무, 가죽, 돌)을 만들고, 모델이 미세한 무늬를 뭉개는 문제를 줄이는 구조를 시험하는 개인 연구다. 길게는 영상 생성에서 재질이 진짜처럼 보이게 하는 것이 목표다.

## 지금 상태 (2026-12-23)

- **모델.** 64×64 흑백 그림을 만드는 작은 U-Net 확산 모델이다(파라미터 약 155만 개). diffusers 같은 완성된 라이브러리를 쓰지 않고 PyTorch로 짰다.
- **데이터.** 사진이 아니라 코드로 만든 연습용 무늬 네 가지다.
- **첫 실험.** 위층의 특징으로 아래층의 특징을 예측하고, 그 오차로 아래층을 고치는 부품을 넣은 모델(C)과 기본 모델(A)을 비교했다.
- **결과.** 이번 설정에서는 C가 A보다 낫다는 증거가 없었다. 세 시드 중 하나에서는 C가 뚜렷이 더 뭉갰다.

미세한 무늬의 양이 진짜 그림에서 벗어난 정도를 같은 시드끼리 뺀 값이다. 음수면 C가 진짜에 더 가깝다.

| 시드 | C − A (그림 만드는 걸음 50) | C − A (걸음 250) |
|---|---|---|
| 0 | −0.029 | −0.036 |
| 1 | +0.012 | +0.012 |
| 2 | +0.173 | +0.194 |

![A 시드 2와 C 시드 2가 같은 시작 노이즈에서 만든 그림](results/ac_toy/ac_s2.png)

설정, 전체 표, 추가 확인, 아직 모르는 것은 [reports/실험 기록.md](reports/실험%20기록.md)에 있다.

## 실행

```bash
python3 -m venv .venv
.venv/bin/pip install torch numpy scipy matplotlib pillow
cd scripts/study_book
```

```bash
../../.venv/bin/python train_tiny.py 500 ../../results/study_book/mine500.npz   # 기본 모델을 500걸음 학습 (Mac mini에서 약 2분)
```

```bash
../../.venv/bin/python show.py ../../results/study_book/mine500.npz             # 만든 그림을 진짜와 나란히 보기
```

```bash
../../.venv/bin/python compare_ac.py                                            # A 대 C 실험의 표
```

- `compare_ac.py`는 저장된 결과(`results/ac_toy/*.json`)가 있으면 학습을 건너뛰고 표만 다시 찍는다. 처음부터 다시 하려면 `--out 다른폴더`를 준다. Mac mini(MPS)에서 약 3시간 걸린다.
- `check_s2.py`는 학습된 가중치(`.pt`)가 있어야 하는데, 가중치는 저장소에 올리지 않았다. 위 실험을 처음부터 다시 돌린 뒤에 쓸 수 있다.
- 그림의 한글 글꼴은 Mac 기준(Apple SD Gothic Neo)이다.

## 폴더

| 위치 | 내용 |
|---|---|
| `scripts/study_book/tiny.py` | 확산 과정(노이즈 넣기, 학습 한 걸음, DDIM으로 그림 만들기)과 U-Net, 예측 되먹임 부품 |
| `scripts/study_book/materials.py` | 연습용 무늬 네 가지를 만드는 코드 |
| `scripts/study_book/train_tiny.py`, `show.py` | 모델 하나를 학습하고 그림을 보는 스크립트 |
| `scripts/study_book/compare_ac.py`, `check_s2.py` | A 대 C 실험과 추가 확인 |
| `scripts/study_book/mynet.py` | 신경망을 직접 구현하는 자리 (진행 중, 아직 빈 틀) |
| `results/` | 실험 결과 중 작은 파일: 숫자(json), 그림(png), 학습 기록 |
| `reports/` | [실험 기록](reports/실험%20기록.md), [읽을 논문 목록](reports/읽을%20논문%20목록.md) |
| `src/`, `tests/`, `configs/`, `scripts/texloc/`, `scripts/profile/` | 이전 단계의 코드. [이전 단계.md](이전%20단계.md)에 설명이 있다 |

`scripts/study_book/`이라는 이름은 이 코드를 공부용 교재와 함께 만들었기 때문이다. 같은 폴더의 `build.py`, `figures.py`, `diagrams.py`는 그 교재를 만드는 도구다.

## 참고한 논문

- Ho, Jain, Abbeel. Denoising Diffusion Probabilistic Models. 2020. arXiv:2006.11239. 학습 방법과 설정을 따랐다.
- Dhariwal, Nichol. Diffusion Models Beat GANs on Image Synthesis. 2021. arXiv:2105.05233. U-Net 구조와 조건을 넣는 방법을 참고했다.
- Choksi 외. Predify: Augmenting deep neural networks with brain-inspired predictive coding dynamics. 2021. arXiv:2106.02749. 위층이 아래층을 예측하는 구조의 참고 대상이다.

## 코드를 누가 썼나

지금까지의 코드와 문서는 AI(Claude)와 함께 작업해 만들었고, 대부분 AI가 썼다. 신경망을 내 손으로 구현하는 작업은 `scripts/study_book/mynet.py`에서 진행 중이다.

## 올리지 않은 것

모델 가중치(`.pt`), 데이터와 큰 배열(`.npz`), 생성한 영상(`.mp4`), Wan 2.1 가중치, 공부 자료(교재와 논문 해설)는 저장소에 없다.

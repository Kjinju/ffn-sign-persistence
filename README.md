# 고정 폭 FFN의 누적합 부호 유지 실험

KorQuAD 1.0 본문으로 한국어 다음 문자를 예측한다. 세 모델은 블록 4개, 모델 폭 96, 헤드 4개인 동일한 디코더를 사용한다. 주 비교값은 같은 시드에서 측정한 **C 시험 손실 − B 시험 손실**이다. 음수이면 해당 시드에서 부호 유지 규칙이 고정 폭 GELU보다 낮은 손실을 냈다는 뜻이다.

## 새 환경에서 논문 실험 전체 재현하기

기준 실행은 Windows, Python 3.11.16, PyTorch 2.7.1+cu126, NVIDIA GeForce RTX 4080을 사용했다. CUDA 12.6용 PyTorch를 지원하는 NVIDIA 드라이버와 Conda가 있는 환경에서, 이 저장소의 최상위 폴더를 열고 다음 명령을 실행한다. Python 3.11.16 환경을 이미 활성화했다면 설치 명령부터 실행하면 된다. [PyTorch 공식 버전별 설치 안내](https://pytorch.org/get-started/previous-versions/)

```powershell
conda create -n ffn-repro python=3.11.16 pip -y
conda activate ffn-repro
python -m pip install -r requirements-cu126.txt
python reproduce.py --device cuda
```

첫 실행은 공식 KorQuAD 1.0 Train과 Dev를 내려받아 두 원본의 SHA-256과 전처리 버전으로 만든 데이터 식별값을 확인한다. 학습 결과가 없는 폴더에서는 주 실험 9개 모델을 처음부터 학습·시험하고, 직접 감쇠 변형 6개와 곱셈형 9개 모델을 이어서 학습·검증한다. 직접 감쇠 변형의 B·C 대조값은 같은 실행에서 학습한 주 실험 모델에서 가져온다. 인터넷 없이 실행하려면 공식 원본 두 파일을 원래 이름 그대로 `data/raw/`에 넣는다. [KorQuAD 1.0 공식 배포처](https://korquad.github.io/category/1.0_KOR.html)

| 실험 | 평가 자료 | 실행 후 생성되는 결과표 |
|---|---|---|
| 확장형 GELU, 고정 폭 GELU, 고정 폭 부호 유지 | 시험 | `runs/reproduction/main/report.md` |
| 직접 감쇠의 두 변형과 대조군 | 내부 검증 | `runs/reproduction/followup/validation.md` |
| 곱셈형 기본, 좌표 간 전달, 길이 재배열 후 전달 | 내부 검증 | `runs/reproduction/bilinear/validation.md` |

논문과 같은 순서로 정리한 일곱 표는 `runs/reproduction/paper-tables.md`에 생성된다. 모델별 파라미터 수, 데이터 분할, 시험·검증 손실, 부호 유지 배율 분포를 이번 실행에서 얻은 수치로 작성한다.

종료할 때 실험별 평균 손실과 대조 결과를 출력한다. `기준값 일치`는 세 시드의 에포크별 학습·검증 통계, 파라미터 수, 최종 손실과 모델 간 차이가 원래 실행 기록과 일치했다는 뜻이다. 주 실험에서는 부호 유지 모델의 층별 배율 집계도 대조한다. 검증은 반올림 전 수치로 만든 SHA-256 지문을 사용한다. 세 실험 모두 일치하면 종료 코드는 0, 결과가 없거나 수치가 다르면 검증 종료 코드는 1이다.

같은 명령으로 다시 실행하면 마지막으로 저장한 에포크부터 이어간다. 독립된 재학습에는 비어 있는 결과 경로를 지정한다. 이미 끝낸 실행은 `--verify-only`로 곧바로 대조할 수 있다.

```powershell
python reproduce.py --device cuda --output-dir runs/second-run
python reproduce.py --verify-only --output-dir runs/second-run
```

CPU에서는 `python -m pip install -r requirements.txt` 후 `python reproduce.py --device cpu`로 같은 절차를 실행할 수 있다. 장치, 플랫폼 또는 PyTorch 버전이 달라지면 같은 시드에서도 수치가 달라질 수 있다. 이 경우에도 계산한 손실은 결과표로 확인할 수 있다. [PyTorch 재현성 안내](https://docs.pytorch.org/docs/2.7/notes/randomness.html)

| 모델 | FFN | 블록당 FFN 가중치 | 4개 블록 합계 |
|---|---|---:|---:|
| A | 96 → 384 → 96, GELU | 73,728 | 294,912 |
| B | 96 → 96 → 96, GELU | 18,432 | 73,728 |
| C | 96 → 96 → 96, 누적합 부호 유지 | 18,432 | 73,728 |

C는 **입력 특징 축**을 24개씩 나눈다. 출력 좌표마다 네 묶음의 가중합을 차례로 더하고, 끝에서부터 최종 부호가 연속한 횟수 `L`을 센다. 중간 활성화는 `최종합 × L / 4`이며 최종합이 0이면 0이다. 역전파는 배율을 상수로 취급한다.

## 곱셈형 FFN의 세 조건 비교

```powershell
python experiment.py bilinear --device cuda
```

세 조건 모두 한 토큰의 96차원 입력을 `u = Wᵤx`, `v = Wᵥx`로 각각 64차원에 투영하고, 같은 좌표끼리 곱해 `h = u ⊙ v`를 만든다. 마지막 행렬은 64차원을 96차원으로 되돌린다. 블록당 학습 가중치는 세 조건 모두 18,432개다. 기본 모델은 Transformer의 bilinear FFN 계산식을 사용한다. [Shazeer의 논문 식 6](https://arxiv.org/pdf/2002.05202#page=2)

| 조건 | 출력 투영 직전에 하는 계산 |
|---|---|
| 기본 (`bilinear`) | `h`를 그대로 쓴다. |
| 부호유지 길이로 전달 (`bilinear_transfer`) | 입력을 24개씩 더해 얻은 `u`의 누적합 네 개에서 마지막 부호의 연속 길이 `L`을 센다. 각 좌표가 `e = h × ¼ × (1 − L/4)`를 짝에 보내고 `h − e + 짝의 e`를 출력한다. |
| 길이를 섞은 전달 (`bilinear_shuffled`) | 같은 토큰·같은 층의 64개 `L`만 무작위로 재배치한 뒤 동일한 전달을 적용한다. `h`와 좌표쌍의 순서는 고정이다. |

짝은 인접한 좌표 (0, 1), (2, 3), …, (62, 63)이다. 두 좌표가 동시에 부호를 포함한 값을 주고받으므로 쌍의 합이 보존된다. 예를 들어 `h=(4, 1)`, `L=(1, 4)`이면 결과는 `(3.25, 1.75)`다. 최종 `u`가 정확히 0인 좌표의 길이는 0으로 표시하며, 이 표시가 배정된 좌표의 송신율은 0이다. 부호가 정해진 좌표의 송신율은 0~18.75%다.

시드 11·22·33 각각에서 세 모델의 모든 초기 가중치와 학습 창 순서를 맞춘다. 각 모델은 새 AdamW로 3에포크 학습한다. 섞기에는 전용 난수 생성기를 쓴다. 학습 때는 `1000 × 시드 + 에포크 번호`, 검증 때는 매번 `1000 × 시드`로 초기화하므로 같은 장치·같은 배치 순서에서는 검증 순열이 재현된다. 같은 명령으로 재실행하면 마지막 완료 에포크부터 이어간다.

결과는 기본적으로 `runs/bilinear/`에 저장된다. `training.json`에는 9회 학습의 에포크별 이력이, `validation.md`와 `validation.json`에는 **3번째 에포크의 검증 손실**이 담긴다. **전달 − 기본**이 음수이면 기능을 추가해 개선됐고, **전달 − 섞은 전달**이 음수이면 올바른 좌표에 길이를 대응시킨 조건이 더 낮은 손실을 냈다. 두 차이는 시드별 값과 평균으로 확인한다.

## GELU 없는 두 후속 후보 실행

```powershell
python experiment.py followup --device cuda
```

각 후보는 시드 11·22·33에서 B와 동일한 초기 가중치로 시작해 같은 순서의 창을 3에포크 학습한다. `runs/main`에 데이터와 설정이 일치하는 B·C의 완료 체크포인트가 있으면 저장된 검증 이력을 읽는다. 이 경우 새 학습은 총 6회다. 완료된 기준 체크포인트가 없는 조합은 후속 폴더에서 같은 조건으로 학습한다. 기준 폴더는 `--baseline-dir`, 후속 결과 폴더는 `--run-dir`로 지정한다. 중단 후 같은 명령을 실행하면 마지막 완료 에포크에서 재개한다.

| 후보 | 출력 좌표 하나에 적용하는 계산 |
|---|---|
| 부호 반전 깊이 (`depth`) | 최종합 `z`, 부호 유지 배율 `r = L/4`, 반대 부호로 가장 멀리 간 누적합의 절댓값 `d`에 대해 `sign(z) × (abs(z) − (1−r) × min(abs(z), d))` |
| 음수만 감쇠 (`negative`) | `z ≥ 0`이면 `z`, `z < 0`이면 `z × r` |

예를 들어 누적합이 `[1, −0.1, 3, 4]`와 `[1, −4, 3, 4]`이면 C의 출력은 둘 다 2다. 깊이 후보는 각각 3.95와 2를 내고, 음수만 감쇠하는 후보는 둘 다 4를 낸다. 두 후보 모두 추가 학습 파라미터는 0개다. 역전파에서는 최종합에 적용한 배율을 상수로 취급한다. 최종합이 정확히 0이면 두 출력은 0이고, 이 지점의 기울기는 깊이 후보에서 0, 음수만 감쇠하는 후보에서 1이다.

**판정 지표는 3에포크 검증 손실**이다. `runs/followup/validation.md`와 `validation.json`에는 같은 시드의 네 모델 손실, 각 후보와 B·C의 차이, 세 시드 평균이 담긴다. 차이가 음수이면 후보의 검증 손실이 더 낮다. `training.json`에는 에포크별 이력과 기준값의 출처가 남는다. 이전 실험에 쓴 공식 Dev의 시험 점수를 새로운 후보 선택에 재사용하지 않는다. 최종 성능 확인에는 별도의 미사용 자료가 필요하다.

## 주 실험만 실행하기

이 폴더에서 Python 환경의 의존성을 설치한 뒤 실행한다. `run`은 데이터 준비, 사전 검산, 학습 9회, 최종 시험, 보고서 생성을 차례로 수행한다. 장치 기본값 `auto`는 CUDA를 사용할 수 있으면 GPU를 선택한다.

```powershell
python -m pip install -r requirements.txt
python experiment.py run
```

CUDA용 PyTorch를 설치한 환경에서 주 실험에 GPU를 지정하려면 다음과 같이 실행한다.

```powershell
python experiment.py run --device cuda
```

단계별 실행도 가능하다. `check`는 학습 창 한 배치로 세 모델의 순전파·역전파를 검산한다. `train`은 같은 사전 검산을 자동 수행하고 에포크마다 검증한다. `evaluate`는 3에포크 체크포인트 9개를 모두 확인한 뒤 시험 자료를 읽는다.

```powershell
python experiment.py prepare
python experiment.py check
python experiment.py train
python experiment.py evaluate
```

`prepare`는 공식 Train과 Dev JSON을 다운로드한다. 이미 받은 파일을 쓰려면 아래처럼 지정한다. 이후 `run`은 준비된 자료를 재사용한다. 모든 단계에서 `--data-dir`와 `--run-dir`로 입력 자료와 실행 결과의 위치를 지정할 수 있다. [KorQuAD 1.0 공식 배포 페이지](https://korquad.github.io/category/1.0_KOR.html)

```powershell
python experiment.py prepare --train-json .\KorQuAD_v1.0_train.json --dev-json .\KorQuAD_v1.0_dev.json
```

## 데이터와 학습 조건

- 공식 Dev 전체를 최종 시험 분할로 사용한다. 본문과 제목을 NFC로 정규화하고 공백을 정리한다. Dev와 제목이 겹치는 Train 자료를 제외하고, 남은 제목을 SHA-256 순으로 정렬해 앞의 10%를 내림한 개수만 검증에 둔다. 문단 전체가 같으면 시험, 검증, 학습 순으로 먼저 나온 하나를 보존한다.
- 학습 본문의 문자만 어휘에 넣는다. 문단마다 BOS와 EOS를 붙이고 128칸씩 이동해 입력·정답 쌍을 만든다. 각 분할에서 실제 유효 정답 수가 문단별 `문자 수 + 1` 합계와 일치하는지 확인한다.
- 시드 11·22·33 각각에서 B의 초기 가중치를 C에 복사하고 A의 공통 부분에도 복사한다. 각 모델은 새 AdamW로 시작하며 같은 시드·에포크에는 같은 순서의 창을 본다. 배치 크기는 32이고 마지막 짧은 배치도 사용한다.
- 학습률은 0.0003, 행렬 가중치 감쇠는 0.01, 전체 기울기 노름 상한은 1이다. 전 과정은 FP32이며 드롭아웃은 0이다. 학습·검증·시험 손실은 유효 정답의 음의 로그확률 합을 유효 정답 수로 나눈 값이다.
- 중단 후 같은 경로로 `train` 또는 `run`을 재실행하면 마지막으로 저장한 에포크에서 이어간다. 중간 에포크의 체크포인트에는 AdamW 상태도 저장된다. `evaluate`를 재실행하면 완료된 체크포인트의 시험 기록을 재사용한다.

## 기록 파일

| 기본 경로 | 확인할 내용 |
|---|---|
| `data/metadata.json` | 원본 출처·파일명·SHA-256, 분할별 제외 건수, 제목·문단·창·유효 정답 수 |
| `data/<fingerprint>/` | 세 모델이 공유하는 문자 어휘, 제목 분할, 문단 목록과 인코딩된 ID |
| `runs/main/plan.json`, `preflight.json` | 고정 설정, 데이터 식별값, 계산 예시·인과성·기울기 검산 결과 |
| `runs/main/checkpoints/` | 시드·모델별 최근 완료 에포크의 가중치와 학습 이력 |
| `runs/main/training.json` | 9회 학습의 에포크별 학습·검증 손실과 유효 정답 수, 모델별 파라미터 수, Python·PyTorch·장치 정보 |
| `runs/main/test/` | 체크포인트별 시험 손실·유효 정답 수·체크포인트 해시와 C의 층별 배율 횟수 |
| `runs/main/report.md`, `summary.json` | 시드별·평균 시험 손실, B−A·C−B·C−A, C의 층별 배율 사용 비율 |

C의 배율 표에는 ¼, ½, ¾, 1, 최종합 0의 다섯 범주가 있다. 각 시드·층의 분모는 `시험 유효 정답 수 × 96`이다.

## 코드 검증

```powershell
python -m unittest discover -s tests -v -b
```

테스트는 작은 로컬 자료로 문단 중복 제거 우선순위, 창 경계·PAD, 부호 규칙과 기울기, 모델 간 초기값, 학습 재개, 최종 시험 조건과 보고서 계산을 확인한다.

# 16 · Cross-Entropy Loss 면접 노트

[16번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/16_cross_entropy.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/cross_entropy.py)

**각 행에서 정답 열을 하나씩 고른 뒤 평균을 낸다.** `log_probs`까지는 모델의 예측만 들어 있다. 어느 예측을 평가할지는 `targets`가 결정한다.

## 1. 한국어로 먼저 이해하기

면접에서는 “입력은 softmax 전 점수인가요? 정답은 샘플당 클래스 번호 하나인가요? 배치 평균을 반환하나요?”부터 확인한다. 이 문제에서는 셋 다 맞다.

$$
\mathrm{CE}(x,y)=-\log\frac{e^{x_y}}{\sum_{j=0}^{C-1} e^{x_j}}
$$

원문 수식은 **한 샘플**을 다룬다. 배치에서 그 샘플이 b번째 행이라면 다음과 같다.

| 기호 | 뜻 | PyTorch |
|---|---|---|
| $x$ | 클래스 C개에 대한 점수 벡터. 음수도 가능하다. | `logits[b]` → `(C,)` |
| $y$ | 정답 클래스 번호. 0부터 C−1까지의 정수 하나다. | `targets[b]` |
| $j$ | 분모에서 모든 클래스 열을 순회하는 인덱스 | `range(C)` |
| $x_y$ | 정답 열의 점수 | `logits[b, targets[b]]` |

### 정답은 one-hot인가?

입력은 `targets: (B,)`인 `torch.long` 텐서다. 예를 들어 클래스가 3개일 때 정답 번호 2는 one-hot 벡터 `[0, 0, 1]`과 같은 정보를 담는다. 예측 확률을 $p$, 정답 분포를 $q$라고 두면

$$
-\sum_j q_j\log p_j
=-(0\log p_0+0\log p_1+1\log p_2)
=-\log p_2.
$$

그래서 정답 번호로 한 칸만 읽으면 된다. 다른 클래스의 점수도 softmax 분모를 통해 정답 확률에 영향을 준다.

### 같은 점수에 정답만 다르면?

두 샘플 모두 점수가 $[\ln 2,0,0]$이라고 하자. 지수로 바꾸면 $[2,1,1]$이고 합은 4다. 따라서 두 행의 예측 확률은 모두 $[1/2,1/4,1/4]$이다.

| 샘플 | 정답 번호 | 정답 확률 | 손실 |
|---|---:|---:|---:|
| 0 | 0 | 1/2 | $-\ln(1/2)=\ln 2\approx 0.6931$ |
| 1 | 2 | 1/4 | $-\ln(1/4)=\ln 4\approx 1.3863$ |

두 번째 샘플에서 모델은 정답에 절반의 확률만 줬다. 손실은 $\ln 2$만큼 더 크다. 배치 평균은 **약 1.0397**이다.

## 2. 수식에서 코드로

### 힌트에서 무엇을 떠올릴까?

`log_probs = logits - logsumexp(...)`를 보면 **softmax의 분수에 로그를 씌워 보자.** 클래스 c의 로그 확률은 다음과 같다.

$$
\log p_c
=\log\frac{e^{x_c}}{\sum_j e^{x_j}}
=\underbrace{x_c}_{\log e^{x_c}}-\underbrace{\log\sum_j e^{x_j}}_{\mathrm{logsumexp}(x)}.
$$

한 행에서 모든 클래스가 같은 분모를 쓴다. 그래서 행마다 값 하나를 구해서 그 행의 모든 점수에서 뺀다. 여기까지가 LogSoftmax다. 이제 $c=y$인 칸을 읽고 부호를 바꾸면 한 샘플의 손실이다.

원문은 수치적으로 안정적인 구현을 요구하며 풀이에 `F.cross_entropy`와 `nn.CrossEntropyLoss`를 금지한다.

```python
import torch

def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    B, C = logits.shape                                  # (B, C) float
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)  # (B, 1)
    log_probs = logits - log_z                            # (B, C)
    rows = torch.arange(B, device=logits.device)           # (B,)
    target_log_probs = log_probs[rows, targets]            # (B,)
    return -target_log_probs.mean()                        # ()
```

- `dim=-1`은 클래스 축이다. `keepdim=True`로 열 하나를 남기면 브로드캐스팅 덕분에 각 행의 모든 점수에서 같은 값을 뺄 수 있다.
- `torch.logsumexp`는 행의 최댓값 $m$을 이용한 $m+\log\sum_j e^{x_j-m}$ 형태로 계산한다. 지수가 모두 0 이하라서 큰 양수 점수를 그대로 지수화할 때 생기는 overflow를 피한다.
- 시간은 모든 점수를 읽으므로 $O(BC)$다. 추가 공간은 `log_probs`가 $O(BC)$, 행별 값과 인덱스가 $O(B)$다.

### 왜 인덱스가 두 개일까?

손계산 예제에서 `rows = [0, 1]`, `targets = [0, 2]`다. 두 인덱스의 **같은 위치끼리 짝을 짓는다.**

| b | 행 번호 | 열 번호 | 읽는 값 |
|---|---:|---:|---|
| 0 | 0 | 0 | `log_probs[0, 0]` ≈ −0.6931 |
| 1 | 1 | 2 | `log_probs[1, 2]` ≈ −1.3863 |

즉 `log_probs[rows, targets]`는 아래 반복문과 같은 값을 한 번에 가져온다.

```text
각 b에 대해
    target_log_probs[b] = log_probs[b, targets[b]]
```

반면 `log_probs[:, targets]`는 **각 행에서 0번과 2번 열을 둘 다** 가져온다. 결과는 `(2, 2)`이고 필요한 값은 그 대각선에 있다.

## 3. 실제 실수 복기

노트북에 저장된 풀이의 마지막 두 줄이다. 해당 셀에는 실행 결과가 남아 있지 않았다.

```text
log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
return - log_probs.mean(dim=0)
```

첫 줄은 맞다. 마지막 줄에서 배치 축을 먼저 없애면 클래스별 평균 `(C,)`가 남는다. 위 예제에서는 약 `[0.6931, 1.3863, 1.3863]`이다. 더 중요한 단서는 **함수 안에서 targets를 한 번도 읽지 않았다는 점**이다. 정답을 전부 바꿔도 결과가 같다.

`mean()`으로만 바꾸면 scalar가 되지만 여전히 오답이다. 정답 열을 먼저 골라야 한다.

```text
rows = torch.arange(B, device=logits.device)
return -log_probs[rows, targets].mean()
```

## 4. 검증하기

위 함수 다음에 실행한다. 원래 정답 `[0, 2]`이면 약 1.0397, 둘 다 0번으로 바꾸면 약 0.6931이어야 한다. 추가로 점수 차이가 1000인데 낮은 쪽이 정답이면 손실은 약 1000이어야 한다. 기준 함수는 검증할 때만 쓴다.

```python
import math

logits = torch.tensor([[math.log(2), 0., 0.]] * 2, requires_grad=True)
targets = torch.tensor([0, 2])
loss = cross_entropy_loss(logits, targets)
assert loss.ndim == 0
torch.testing.assert_close(loss, torch.tensor(1.5 * math.log(2)))
torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, targets))

changed = cross_entropy_loss(logits, torch.tensor([0, 0]))
torch.testing.assert_close(changed, torch.tensor(math.log(2)))

large = torch.tensor([[1000., 0.]])
torch.testing.assert_close(cross_entropy_loss(large, torch.tensor([1])), torch.tensor(1000.))
loss.backward()
assert torch.isfinite(logits.grad).all()
```

실행 결과는 각각 1.0397과 0.6931이었다. 위 테스트와 저장소 채점 4개(기준값 일치, 큰 점수에서의 안정성, 스칼라 출력, 역전파)를 모두 통과했다.

## 5. 영어 라이브 코딩 스크립트

> Can I assume each row contains raw scores and each target is a single class index? Should I return the batch mean?
>
> I need the negative log probability of the correct class. I'll expand log-softmax and subtract one log-sum-exp per row. I'll keep the last dimension so the subtraction broadcasts across classes.
>
> I see a bug in my first attempt. I averaged over the batch before using the targets. That gave me one value per class.
>
> I'll pair each row index with its target column, then take the negative mean. To check this, I'll keep the scores fixed and change only the labels. The loss should drop when both labels point to the most likely class.

## 6. 영어 꼬리 질문과 답변

**Why not take the log after softmax?**  
A tiny probability can round to zero before I take the log. Computing log probabilities directly avoids that intermediate step.

**Can you skip the full log-probability tensor?**  
Yes. I can compute `logits.logsumexp(dim=1) - logits[rows, targets]` and average the result. Both terms have shape `(B,)`. This saves the explicit log-probability tensor and still takes O(BC) time.

**Would the same indexing work for soft labels?**  
A soft target can assign weight to several classes. I'd multiply each log probability by its target weight, sum across classes, and take the negative batch mean.

## Complexity & optimization · 영어로 말하기

시간·중간 공간 O(BC), 행별 통계 O(B).

**수식 읽기**　`O(BC)` → “big O of B times C” (빅 오 어브 비 타임즈 씨)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I scan all C classes for each of the B examples. | 아이 스캔 올 씨 클래스즈 / 포 이치 어브 더 비 이그잼플즈 |
| The log probabilities take as much space as the logits. | 더 로그 프라버빌리티즈 / 테이크 애즈 머치 스페이스 애즈 더 로짓츠 |
| I can subtract the target logit from the row’s log-sum-exp to skip that extra matrix. | 아이 캔 섭트랙트 더 타깃 로짓 / 프럼 더 로우즈 로그 섬 엑스피 / 투 스킵 댓 엑스트라 메이트릭스 |

## 7. 면접 직전 20초 복습

- $\mathrm{CE}(x,y)=\mathrm{logsumexp}(x)-x_y$. 분모에는 모든 클래스, 분자에는 정답 하나.
- `(B, C) - (B, 1) → (B, C)`. 클래스 축으로 정규화한다.
- `log_probs[rows, targets]` → `(B,)` → `-mean` → scalar. **정답을 읽기 전에 평균 내지 않는다.**

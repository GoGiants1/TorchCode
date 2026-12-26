# 02 · Softmax 면접 노트

[02번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/02_softmax.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/softmax.py)

**먼저 어떤 값들을 한 그룹으로 정규화할지 정하고, 그 축을 `amax`와 `sum`에 똑같이 넣는다.** logits가 `(batch, classes)`라면 샘플 하나의 클래스 점수를 묶어야 한다. `x[0, :]`를 떠올리면 `:`가 두 번째 자리에 있으므로 `dim=1`이고, 마지막 축이라는 뜻으로 `dim=-1`도 쓸 수 있다.

## 1. 한국어로 먼저 이해하기

면접에서는 “어느 축으로 정규화하나요? 점수가 아주 클 수도 있나요?”를 확인한다. 원문은 `torch.softmax`, `F.softmax`, `torch.nn.Softmax`를 금지하고, 수치적으로 안정적이어야 한다고 명시한다.

$$
\mathrm{softmax}(x)_i=\frac{e^{x_i}}{\sum_j e^{x_j}}
$$

점수가 $[0,\ln 2,\ln 5]$이면 지수는 $[1,2,5]$, 합은 8이다. 따라서 확률은 $[1/8,2/8,5/8]$, 즉 `[0.125, 0.25, 0.625]`이고 합은 1이다.

### 헷갈리기 쉬운 네 가지

| 개념 | 기억할 것 |
|---|---|
| `dim` | 인덱스를 바꿔 가며 연산할 축. `x[0, :]`이면 `dim=1`, `x[:, 0]`이면 `dim=0`. |
| `amax` | 해당 축의 최댓값을 반환한다. `argmax`는 최댓값의 **인덱스**를, `x.max(dim=...)`는 값과 인덱스를 함께 반환한다. |
| `keepdim=True` | 줄인 축을 길이 1로 남겨 뺄셈과 나눗셈에서 바로 브로드캐스팅하게 한다. |
| `flatten()` | 텐서를 펼친다. 분류 logits 전체를 펼쳐 softmax를 적용하면 여러 샘플의 점수가 한 그룹에 섞인다. |

`x.shape == (2, 3)`이고 `dim=1`이면 `amax`와 `sum`의 결과는 모두 `(2, 1)`이다. `(2, 3)`과 계산할 때 각 행의 값 하나가 그 행의 세 칸에 적용된다. `keepdim=False`로 얻은 `(2,)`는 브로드캐스팅이 오른쪽부터 축을 맞추기 때문에 3과 2가 충돌한다. **정사각형 입력에서는 에러가 나지 않는다.** `(3, 3)`에서 `(3,)`을 빼면 행마다 달라야 할 값이 열마다 적용된다.

### 왜 최댓값을 빼도 될까?

같은 그룹의 모든 값에서 공통 상수 $m$을 빼면 $e^{-m}$이 분자와 분모에서 약분된다.

$$
\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}
=\frac{e^{-m}e^{x_i}}{e^{-m}\sum_j e^{x_j}}
=\frac{e^{x_i}}{\sum_j e^{x_j}}.
$$

$m=\max_j x_j$를 고르면 **유한한 입력**에서 가장 큰 지수의 입력이 0이 된다. `exp`의 최댓값은 1이고, 분모에는 1인 항이 적어도 하나 있다. 그래서 overflow도 0으로 나누기도 생기지 않는다.

float32에서 `exp(88)`은 약 $1.65\times10^{38}$이고 `exp(89)`는 이미 `inf`다. `[1000, 1001, 1002]`를 그대로 넣으면 `inf / inf`가 되어 세 칸이 모두 NaN이다. 최댓값을 빼서 `[-2, -1, 0]`으로 바꾸면 `[0.0900, 0.2447, 0.6652]`가 나온다.

## 2. 수식에서 코드로

```python
import torch

def my_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    max_values = x.amax(dim=dim, keepdim=True)    # (B, C) -> (B, 1)
    exp_x = (x - max_values).exp()                # (B, C), 모두 1 이하
    return exp_x / exp_x.sum(dim=dim, keepdim=True)  # (B, C) / (B, 1)
```

shape 주석은 `(B, C)` 입력에 `dim=-1`인 경우다. 현재 노트북 풀이는 이름만 다르고 연산은 같다.

입력 원소가 $N$개면 최댓값, 뺄셈, 지수, 합, 나눗셈이 각각 선형이라 시간은 $O(N)$이다. 입력 크기의 중간 텐서를 만들므로 추가 공간도 $O(N)$이다.

## 3. 풀이 복기 · 왜 `y.sum()`의 기울기가 0일까?

노트북의 구현은 채점 3개를 모두 통과했고, 저장소에 남은 오답은 없다. 공부하면서 되짚은 질문은 **역전파를 어떻게 검사하느냐**였다.

ReLU에서는 `y.sum()`을 미분해 위치별 기울기를 확인했다. softmax에 똑같이 하면 전부 0이 나온다. **각 확률은 입력에 따라 변하지만, 확률의 합은 입력을 어떻게 바꿔도 항상 1**이기 때문이다.

$$
L(x)=\sum_i y_i=\frac{\sum_i e^{x_i}}{\sum_j e^{x_j}}=1
\quad\Rightarrow\quad
\frac{\partial L}{\partial x_k}=0.
$$

확률이 `[0.5, 0.5]`에서 `[0.6, 0.4]`로 바뀌면 한쪽의 +0.1과 다른 쪽의 −0.1이 상쇄된다. `torch.autograd.grad(y.sum(), x)`가 보는 것은 바로 **그 합이 얼마나 변했는지**다. 실제 계산에서는 반올림 때문에 정확한 0 대신 `1e-8` 정도의 값이 나올 수 있다. 기준값도 0이므로 비교해서 알 수 있는 게 거의 없다. 예를 들어 `dim`을 잘못 잡은 구현도 똑같이 0이 나온다.

### 해결 · 출력마다 다른 가중치를 준다

$$
L=\sum_i w_i y_i
\quad\Rightarrow\quad
\frac{\partial L}{\partial x_j}=y_j\Bigl(w_j-\sum_i w_i y_i\Bigr).
$$

| 방법 | 코드 | 의미 |
|---|---|---|
| 합 | `torch.autograd.grad(y.sum(), x)` | 모든 $w_i=1$. 괄호 안이 $1-1=0$이다. |
| 출력 하나 고르기 | `torch.autograd.grad(y[0, 0], x)` | 그 위치의 가중치만 1이다. 빠른 확인용이다. |
| 가중합 | `torch.autograd.grad(y, x, grad_outputs=weights)` | `(y * weights).sum()`을 미분하는 것과 같다. |

`weights`는 y와 shape, dtype, device가 같아야 한다. 기준 구현에도 **같은 weights**를 줘야 비교가 된다. `torch.randn_like(y)`로 뽑아도 되고, `[1., 2., 3.]`처럼 서로 다른 고정값을 쓰면 간단하고 재현하기 쉽다. softmax를 적용한 축에서 가중치가 모두 같으면 다시 0이 된다.

1절의 확률 `[1/8, 1/4, 5/8]`에서 첫 번째 출력만 골라 보자. $w=[1,0,0]$이면 $\sum_i w_iy_i=1/8$이므로 기울기는 $[7/64,-1/32,-5/64]$다. 첫 점수를 올리면 첫 확률은 오르고, 나머지 점수를 올리면 첫 확률은 내려간다.

`torch.autograd.grad(outputs, inputs)`는 기울기를 **튜플로 반환**한다. 입력을 하나만 요청했다면 `grad, = ...`로 꺼낸다.

## 4. 검증하기

두 행의 값 범위를 크게 다르게 잡아 **그룹별 최댓값을 제대로 빼는지** 확인한다. 가중치는 행 안에서 다르게 줘서 **0으로 상쇄되지 않는 기울기**를 비교한다.

```python
import math

# 손계산: [0, ln2, ln5] -> [1/8, 2/8, 5/8]
v = torch.tensor([0.0, math.log(2), math.log(5)], dtype=torch.float64, requires_grad=True)
p = my_softmax(v)
torch.testing.assert_close(p, v.new_tensor([1 / 8, 1 / 4, 5 / 8]))
grad, = torch.autograd.grad(p[0], v)
torch.testing.assert_close(grad, v.new_tensor([7 / 64, -1 / 32, -5 / 64]))

x = torch.tensor(
    [[1000., 1001., 1002.],
     [   1.,   -1.,    0.]],
    dtype=torch.float64,
    requires_grad=True,
)
y = my_softmax(x, dim=-1)
ref = torch.softmax(x, dim=-1)
torch.testing.assert_close(y, ref)
torch.testing.assert_close(y.sum(dim=-1), x.new_ones(x.shape[0]))

weights = x.new_tensor([[1., 2., 3.],
                        [3., 1., 2.]])
grad, = torch.autograd.grad(y, x, grad_outputs=weights)
ref_grad, = torch.autograd.grad(ref, x, grad_outputs=weights)
torch.testing.assert_close(grad, ref_grad)
```

한 번의 가중합은 한 가지 역전파 방향만 검사한다. 전체 야코비안을 확인하려면 작은 입력에서 출력 원소를 하나씩 골라 비교하거나 `gradcheck`를 쓴다.

```python
small = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(my_softmax, (small,))

# 최댓값을 배치 전체에서 하나만 구하면 점수가 평범한 둘째 행이 망가진다
z = x.detach().float()
one_max = (z - z.max()).exp()
broken = one_max / one_max.sum(dim=-1, keepdim=True)
assert torch.isfinite(broken[0]).all() and torch.isnan(broken[1]).all()
```

위 코드와 채점 3개(1-D, 2-D, 큰 점수에서의 안정성)를 모두 통과했다. 마지막에 확인한 **전체 최댓값 하나를 빼는 버전도 채점 3개를 통과한다.** 채점에는 행마다 값 범위가 크게 다른 배치가 없다. 그래서 위의 두 행짜리 테스트를 직접 돌려 봐야 한다.

## 5. 영어 라이브 코딩 스크립트

> I’ll implement softmax along a configurable dimension. For logits shaped batch by classes, I’ll default to the last dimension so each example is normalized independently.

> First, I subtract the maximum within each group. This preserves softmax because the common exponential factor cancels. The largest shifted value is now zero, so the largest exponential is one.

> Then I exponentiate and divide by the sum along the same dimension. I use `keepdim=True` for both reductions so each group’s maximum and sum broadcast back over that group.

> For testing, I’ll use two rows with very different logit ranges, compare the output against `torch.softmax`, and check that each row sums to one.

> For backward, I’ll pass the same non-uniform upstream gradient to both implementations. Summing the softmax outputs directly would give a constant and therefore a zero gradient.

## 6. 영어 꼬리 질문과 답변

**Why subtract the max and not the mean?**  
On paper any shift gives the same answer. Only the max guarantees that no exponential goes above one. With scores of zero, zero, and nine hundred, subtracting the mean still leaves six hundred, and that overflows in float32.

**What if several scores tie for the maximum? Is backward still right?**  
Yes. Subtracting the max moves all logits in the group by the same amount, and softmax doesn’t change under a common shift. So the gradient through the max cancels out.

**Why one max per row and not one for the whole batch?**  
With a single max, a row of small scores can be pushed far below zero. All its exponentials underflow to zero and I divide zero by zero.

**Could you verify the gradient with finite differences?**  
Yes. Softmax is smooth for finite logits, so `torch.autograd.gradcheck` works with a small double-precision input. ReLU is different because it has a kink at zero.

**What if you need log probabilities?**  
I’d compute them directly as the logits minus their log-sum-exp. Taking the log after softmax can give negative infinity when a small probability underflows to zero.

## Complexity & optimization · 영어로 말하기

전체 원소 N개: 시간 O(N), 중간 텐서 공간 O(N).

**수식 읽기**　`O(N)` → “big O of N” (빅 오 어브 엔)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I make a few linear passes over the input. | 아이 메이크 어 퓨 리니얼 패시즈 / 오버 디 인풋 |
| The shifted scores and the exponentials take linear space. | 더 시프티드 스코어즈 앤 디 엑스퍼넨셜즈 / 테이크 리니얼 스페이스 |
| Subtracting the max adds two passes, but it prevents overflow. | 섭트랙팅 더 맥스 / 애즈 투 패시즈 / 벗 잇 프리벤츠 오버플로우 |

## 7. 면접 직전 20초 복습

- 묶을 축을 정하고 `amax`와 `sum`에 같은 `dim`, 둘 다 `keepdim=True`.
- `(B, C) - (B, 1) → exp → / (B, 1)`. 가장 큰 지수가 $e^0=1$이라 overflow가 없다.
- 최댓값은 **그룹마다** 하나씩. 배치 전체에서 하나만 구하지 않는다.
- 역전파 검사는 `y.sum()` 대신 `grad_outputs=weights`. 합은 항상 1이라 기울기가 0이다.

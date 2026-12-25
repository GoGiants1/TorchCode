# 08 · RMSNorm 면접 노트

[연습 노트북](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/08_rmsnorm.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/rmsnorm.py) · [예시 풀이](https://github.com/GoGiants1/TorchCode/blob/master/solutions/08_rmsnorm_solution.ipynb) · [BatchNorm 복습](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/07_batchnorm_notes.md)

**입력마다 달라지는 값은 토큰당 분모 하나다. 학습해서 저장하는 값은 feature당 배율 하나다.** 이 둘을 구분하면 왜 평균에는 `keepdim=True`를 쓰고 마지막에는 `*`를 쓰는지 설명할 수 있다.

## 1. 손으로 먼저 풀기

한 토큰이 `x = [3, 4]`이고 `weight = [2, 0.5]`라고 하자. 손계산에서는 ε을 생략한다.

| 단계 | 계산 | 결과 |
|---|---|---|
| Square | 각 원소를 제곱 | `[9, 16]` |
| Mean | 마지막 축에서 평균 | `[12.5]` |
| Root | 제곱근 | `[3.5355]` |
| Normalize | 두 원소를 같은 값으로 나눔 | `[0.8485, 1.1314]` |
| Scale | 각 자리에 해당하는 배율을 곱함 | `[1.6971, 0.5657]` |

첫 풀이의 `x / rms @ weight`는 나눗셈까지 맞았다. 그 뒤 내적을 하면 위 두 값을 더해 **스칼라 2.2627**을 얻는다. 배치가 두 개라면 각 행에서 숫자 하나씩만 남아 출력이 `(2,)`가 된다. 이미 더한 값은 reshape으로 복구할 수 없다.

**왜 정규화한 뒤 다시 곱할까?** 다음 토큰이 `[30, 40]`이라면 분모도 10배가 되어 정규화 결과는 같다. 두 토큰 모두 같은 학습 배율을 적용받는다. 모델은 입력마다 달랐던 전체 크기를 제거하면서 첫 번째 좌표는 키우고 두 번째 좌표는 줄이는 규칙을 배울 수 있다. 이 배율로 각 토큰의 원래 크기를 복원할 수는 없다.

## 2. 수식에서 코드로

토큰 하나의 hidden dimension을 $D$라고 하자.

$$
q = \frac{1}{D}\sum_{j=1}^{D} x_j^2, \qquad
r = \sqrt{q+\epsilon}, \qquad
z_i = x_i/r, \qquad y_i = \gamma_i z_i
$$

| 텐서 | 2D | Transformer | 의미 |
|---|---|---|---|
| `x` | `(N,D)` | `(B,T,D)` | 배치 B, 길이 T, 특성 수 D |
| `q`, `r` | `(N,1)` | `(B,T,1)` | 각 토큰 안에서만 계산 |
| `weight` | `(D,)` | `(D,)` | 같은 층의 모든 위치에서 공유하는 γ |
| `z`, `y` | `(N,D)` | `(B,T,D)` | 입력과 같은 shape |

`r`은 마지막 축으로, `weight`는 앞쪽 축들로 브로드캐스트된다. `keepdim=False`이면 `(B,T)`가 오른쪽부터 `(T,D)`와 맞춰진다. 우연히 크기가 맞으면 에러 없이 잘못 계산될 수 있다. 예를 들어 `(2,2)`에서 `(2,)`로 나누면 행마다 달라야 할 분모가 열마다 달라진다.

### 면접에서 작성할 코드

```python
import torch

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean_square = x.square().mean(dim=-1, keepdim=True)
    rms = (mean_square + eps).sqrt()
    return (x / rms) * weight
```

- `mean(x²)`과 `mean(x)²`은 다르다. `[-1, 1]`의 경우 각각 1과 0이다.
- ε은 제곱근 **안**에 넣는다. ε이 1e-6이고 입력이 0이면 분모는 0.001이다. 밖에 더하면 0.000001이 되어 작은 입력에 대한 민감도가 달라진다.
- `x * torch.rsqrt(mean_square + eps) * weight`도 가능하다. 역제곱근을 곱하는 형태다.
- 함수는 외부에서 받은 `weight`를 사용한다. 모듈로 구현한다면 보통 `nn.Parameter(torch.ones(D))`를 생성자에서 한 번 만든다. 이 문제에는 bias가 없다.

## 3. LayerNorm, BatchNorm과 비교하기

| 항목 | RMSNorm | LayerNorm | BatchNorm |
|---|---|---|---|
| 예시 입력 | `(B,T,D)` | `(B,T,D)`, normalized shape D | `(N,D)` |
| 통계 계산 축 | D | D | N |
| 분자 | x | x − 평균 | x − 평균 |
| 분모 | √(제곱평균 + ε) | √(분산 + ε) | √(분산 + ε) |
| 일반적인 학습 파라미터 | γ, D개 | γ와 β, 2D개 | γ와 β, 2D개 |
| 추론 시 통계 | 현재 토큰 | 현재 토큰 | 보통 저장된 running 통계 |

**RMSNorm을 LayerNorm에서 평균 빼기만 지운 것으로 설명하면 분모를 놓친다.** 모집단 분산을 쓰면 $E[x^2]=\mathrm{Var}(x)+\mu^2$이다. 두 방식은 평균이 0이고 ε과 배율이 같고 bias가 0일 때 일치한다.

- `[3, 3]`이면 LayerNorm은 중심화 후 `[0, 0]`, RMSNorm은 약 `[1, 1]`이다. 여기서는 γ=1, β=0이다.
- 모든 좌표에 같은 상수를 더하면 LayerNorm은 그 상수를 평균에서 상쇄한다. RMSNorm은 일반적으로 출력이 바뀐다.
- 양수 $a$에 대해 $ax/\sqrt{a^2q+\epsilon}=x/\sqrt{q+\epsilon/a^2}$이다. ε을 무시할 수 있을 때 양의 스케일에 거의 불변이다. 음수를 곱하면 부호가 뒤집힌다.
- ε=0이고 입력이 0이 아니면 $z=\sqrt{D}\,x/\lVert x\rVert_2$이다. 따라서 z의 L2 norm은 1이 아니라 $\sqrt{D}$다. 배율 적용 전에는 방향이 유지된다.

### Transformer에서 왜 쓰나?

[원 논문](https://arxiv.org/abs/1910.07467)은 중심화를 생략해도 여러 실험에서 LayerNorm과 비슷한 성능을 얻을 수 있는지 검증했다. 둘 다 입력 원소 수에 선형인 $O(BTD)$ 연산이다. RMSNorm은 평균을 빼는 계산이 없어 구현이 더 단순하다. 실제 속도 차이는 커널 구현, 메모리 대역폭, 텐서 크기에 따라 달라진다.

[LLaMA 논문 §2.2](https://arxiv.org/pdf/2302.13971#page=3)의 예처럼 pre-norm 블록에서는 `h = x + Attention(RMSNorm(x))`, 이어서 `out = h + MLP(RMSNorm(h))`로 쓸 수 있다. **Pre-norm은 위치, RMSNorm은 계산 방식**이다. 각 토큰이 자기 feature만 사용하므로 정규화 단계에서 미래 토큰을 참조하지 않는다. Attention에는 여전히 causal mask가 필요하다.

## 4. 검증과 디버깅

[채점기](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/rmsnorm.py)는 기본 2D 입력, 임의의 weight, 3D 입력, 두 입력의 gradient 존재 여부를 확인한다. 마지막 검사는 gradient 수치가 틀려도 통과할 수 있다.

아래 코드를 위 함수 다음에 실행한다. 내장 정규화 함수는 쓰지 않는다.

```python
x = torch.tensor([[3., 4.], [0., 0.]], dtype=torch.double)
w = torch.tensor([2., 0.5], dtype=torch.double)
y = rms_norm(x, w)
assert y.shape == x.shape
expected = torch.tensor([[6., 2.], [0., 0.]], dtype=x.dtype) / (12.5 + 1e-6)**0.5
torch.testing.assert_close(y, expected)

tokens = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
gain = torch.randn(4, dtype=torch.double, requires_grad=True)
torch.testing.assert_close(rms_norm(tokens, gain)[0, 1], rms_norm(tokens[0, 1], gain))
assert torch.autograd.gradcheck(rms_norm, (tokens, gain))
```

**노트북의 “RMS ≈ 1”은 언제 맞나?** 배율 적용 전 $\mathrm{RMS}(z)=\sqrt{q/(q+\epsilon)}$이다. q가 ε보다 충분히 크고 weight가 전부 1이면 출력 RMS가 1에 가깝다. 영벡터는 0이고, 학습된 weight를 적용한 뒤에는 일반적으로 1이 아니다. 출력 shape부터 확인해야 한다. 첫 풀이처럼 `(2,)`가 되면 디버그 코드가 두 샘플을 묶어 RMS 하나를 계산한다.

### 심화 질문에 대비한 역전파

한 토큰에서 $g_i=\partial L/\partial y_i$, $u_i=g_i\gamma_i$로 두자. $\partial r/\partial x_i=x_i/(Dr)$이므로 직접 경로와 공통 분모를 통하는 경로를 더하면 다음과 같다.

$$
\frac{\partial L}{\partial x_i}
= \frac{u_i}{r} - \frac{x_i}{D r^3}\sum_j u_j x_j,
\qquad
\frac{\partial L}{\partial \gamma_i}
= \sum_{b,t} g_{bti}z_{bti}
$$

배율을 곱하는 단계는 원소별이지만 **정규화 전체에서는 같은 토큰의 좌표들이 공통 분모를 통해 연결**된다. `r.detach()`를 쓰면 두 번째 항이 사라진다. γ는 여러 토큰에서 공유하므로 각 토큰이 기여한 gradient가 합쳐진다.

저정밀도에서는 FP16의 300을 제곱한 90,000이 표현 범위를 넘는다. 제곱 **전에** FP32로 변환해 통계를 계산하고, 출력은 호출자가 요구하는 dtype에 맞출 수 있다. ε은 이미 발생한 overflow를 해결하지 못한다.

## 5. English interview script

### 30-second answer

> RMSNorm controls the scale of each token’s hidden state. I square the features, average them, add a small epsilon, and take the square root. I divide the token by that single number, then multiply each feature by its own learned scale. Unlike LayerNorm, RMSNorm skips centering, so the output can have a nonzero mean. Each token uses its own statistics, so I don’t need running averages at inference time.

### Live coding walkthrough

**Interviewer** — Could you implement RMSNorm from scratch?

**Candidate** — Sure. Can I assume the last dimension is the hidden size, the weight is a vector of that size, and there’s no bias? Should I use one times ten to the minus six for epsilon?

**Interviewer** — Yes. It should also work for a batch of sequences.

**Candidate** — For an input of shape B by T by D, I want one denominator per token. I’ll square the input and take the mean over the last dimension. Using minus one for the axis lets the same code handle a two-dimensional input.

**Candidate** — I’ll keep the reduced dimension so the result has shape B by T by one. That lets me divide every feature in a token by the same number. I’ll add epsilon before taking the square root so an all-zero token has a valid denominator.

**Candidate** — Now I’ll multiply by the weight elementwise. Each feature gets its own learned scale, shared across all batches and positions. The output still has shape B by T by D.

**Interviewer** — How would you test it?

**Candidate** — I’d start with a token containing three and four. Its mean square is twelve point five. With weights of two and one half, I expect six and two divided by the square root of twelve point five plus epsilon. Then I’d try a zero token, compare a token processed alone with the same token inside a batch, and run a numerical gradient check for both inputs.

### Recovering from the original bug

**Interviewer** — You got a vector of length two. What happened?

**Candidate** — I expected two rows of eight features. Let me check where the feature dimension disappeared. The denominator is two by one, so division gives me two by eight. I used a dot product with a length-eight vector, which summed each row into one number. I’ll switch to elementwise multiplication and rerun the test with different weights for each feature.

## 6. English follow-up questions and answers

### Core concepts

**1. Why learn a scale after normalizing the input?**

Normalization removes most of the variation in overall magnitude across tokens. The learned scale lets the model amplify or suppress individual features consistently across tokens. It can’t recover the original magnitude of each token because the same weight vector is shared.

**2. Is the weight equivalent to a linear layer?**

The scaling step is equivalent to multiplying by a diagonal matrix. A dense linear layer can mix features. A diagonal matrix only scales each coordinate, so I can store D values and use an elementwise product.

**3. Why use the mean of squares instead of variance?**

Variance measures the spread around the mean. The mean of squares measures magnitude relative to zero. For a constant vector of threes, the variance is zero and the mean square is nine. That’s why the two normalizers behave differently even with identical weights.

**4. Does RMSNorm guarantee zero mean or unit variance?**

Neither. Before applying the weight, the mean square is close to one when epsilon is negligible. A vector of all ones illustrates the difference. It stays close to all ones, so its variance is zero.

**5. When do LayerNorm and RMSNorm agree?**

When the token already has zero mean, its variance equals its mean square. With the same epsilon, matching scales, and zero bias, both operations then produce the same result.

**6. Is RMSNorm invariant to scaling and shifting?**

For a positive scale factor, the numerator and denominator scale together, approximately canceling when epsilon is small enough. A negative factor also flips the sign. Adding a constant generally changes the result because RMSNorm skips centering.

**7. How does it relate to L2 normalization?**

Ignoring epsilon for a nonzero vector, the RMS is the L2 norm divided by the square root of D. The normalized vector therefore has length square root of D before the learned scale is applied.

### Implementation and debugging

**8. What can go wrong if you drop keepdim?**

Broadcasting aligns dimensions from the right. For a square matrix, a vector of row denominators can accidentally divide the columns instead. The shape still looks correct, so I’d check values using rows with different magnitudes.

**9. Why put epsilon inside the square root?**

It sets a lower bound of the square root of epsilon on the denominator. Moving it outside changes the function, especially near zero. With epsilon equal to one millionth, the intended minimum denominator is one thousandth.

**10. Does a nonzero input gradient prove that backward is correct?**

No. If I detach the denominator, gradients still flow through the numerator. I’d miss how each input affects the shared denominator. I’d use double precision and compare autograd with finite differences.

**11. How would you explain the backward pass without writing the full Jacobian?**

First I multiply the upstream gradient by the learned weight and divide by the RMS. Then I subtract a correction along the input direction because the denominator depends on every feature. For the weight gradient, I multiply the upstream gradient by the normalized input and sum over the batch and sequence axes.

**12. How would you handle mixed precision?**

I’d cast to float32 before squaring if overflow is a concern. Casting after the square can be too late. I’d also check the required output dtype and compare against a float32 reference on large and small inputs.

### Transformer design

**13. Why might you choose RMSNorm over BatchNorm for a causal language model?**

RMSNorm processes each token independently. If training statistics were computed across sequence positions, future tokens could influence earlier ones. RMSNorm avoids that dependency and works the same way when decoding a single token.

**14. Is RMSNorm always faster than LayerNorm?**

Both take linear time in the number of elements. RMSNorm skips centering, which can reduce work. I’d benchmark both kernels on the target hardware with the same shapes and precision before promising a speedup.

**15. Are pre-norm and RMSNorm the same design choice?**

They answer different questions. Pre-norm tells me where normalization goes relative to the residual branch. RMSNorm tells me how to normalize. I can use either RMSNorm or LayerNorm in a pre-norm block.

**16. What happens if the hidden dimension is one?**

With a single nonzero feature whose square is much larger than epsilon, RMSNorm returns approximately its sign times the learned scale. LayerNorm subtracts the feature from itself, leaving only the bias.

## Complexity & optimization · 영어로 말하기

시간·중간 공간 O(BTD), 토큰별 RMS O(BT).

**수식 읽기**　`O(BTD)` → “big O of B times T times D” (빅 오 어브 비 타임즈 티 타임즈 디)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Time scales linearly with the number of elements. | 타임 스케일즈 리니얼리 / 위드 더 넘버 어브 엘러먼츠 |
| Squaring the input creates a full-size temporary tensor. | 스퀘어링 디 인풋 / 크리에이츠 어 풀 사이즈 템퍼레리 텐서 |
| I’d fuse the square and the sum to avoid storing those squares. | 아이드 퓨즈 더 스퀘어 앤 더 섬 / 투 어보이드 스토어링 도즈 스퀘어즈 |

## 7. 면접 직전 20초 체크

- **축** — 토큰마다 분모 하나. `(B,T,D) → (B,T,1)`.
- **수식** — 제곱 → 평균 → ε → 제곱근. 평균을 빼지 않는다.
- **배율** — feature마다 γ 하나. `*`는 좌표를 유지하고 `@ weight`는 합친다.
- **검증** — shape, 서로 다른 배율, 영벡터, 토큰 독립성, gradient 수치.
- **한 문장** — “One denominator per token, one learned scale per feature, and the same shape in and out.”

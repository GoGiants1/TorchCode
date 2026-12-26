# 04 · Layer Normalization 면접 노트

[04번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/04_layernorm.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/layernorm.py) · [BatchNorm 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/07_batchnorm_notes.md) · [RMSNorm 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/08_rmsnorm_notes.md)

**토큰마다 자기 hidden 값들로 평균과 분산을 구해 정규화하고, 모든 토큰에 같은 gamma와 beta를 적용한다.** 분산은 N으로 나눈다. `torch.var`를 쓰면 `correction=0`을 지정해야 한다.

## 1. 한국어로 먼저 이해하기

면접에서는 “마지막 차원만 정규화하나요? gamma와 beta는 길이가 `x.shape[-1]`인 1차원 텐서인가요?”를 확인한다. 원문은 `F.layer_norm`과 `torch.nn.LayerNorm`을 금지하고 autograd 지원을 요구한다.

$$
\mathrm{LayerNorm}(x)=\gamma\cdot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

입력이 `(batch, seq_len, hidden_dim)`이면 각 토큰의 `hidden_dim`개 값으로 **그 토큰의** 평균과 분산을 구한다. 다른 토큰이나 다른 샘플은 보지 않는다. 출력 shape은 입력과 같다.

두 행을 손으로 풀어 보자. 계산이 쉽도록 ε은 0으로 두고 `gamma = [2, 3]`, `beta = [1, -1]`을 쓴다.

| 행 | 평균 μ | 분산 σ² | 정규화 | `* gamma + beta` |
|---|---:|---:|---|---|
| `[1, 3]` | 2 | ((−1)² + 1²) / 2 = 1 | `[-1, 1]` | `[-1, 2]` |
| `[10, 14]` | 12 | ((−2)² + 2²) / 2 = 4 | `[-1, 1]` | `[-1, 2]` |

두 행은 크기도 간격도 달랐지만 정규화하면 같아진다. gamma와 beta는 모든 토큰이 공유하므로 이렇게 사라진 토큰별 차이를 되돌리지 않는다.

## 2. 수식에서 코드로

```python
import torch

def my_layer_norm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)                 # (B, L, D) -> (B, L, 1)
    centered = x - mean                                 # (B, L, D)
    var = centered.square().mean(dim=-1, keepdim=True)  # (B, L, 1), N으로 나눈다
    normalized = centered / (var + eps).sqrt()          # (B, L, D)
    return normalized * gamma + beta                    # (D,)가 앞쪽 축으로 브로드캐스트
```

- `dim=-1`은 마지막 차원만 줄인다. 앞에 축이 몇 개 있든 그대로 동작한다.
- `keepdim=True`는 평균과 분산을 `(B, L, 1)`로 남겨 각 토큰의 값 하나가 그 토큰의 D칸에 적용되게 한다.
- `centered.square().mean(...)`은 `x.var(dim=-1, keepdim=True, correction=0)`과 같은 계산이다. 노트북 풀이는 뒤의 형태를 쓴다.
- `eps`는 **제곱근 안에** 더한다. 분산이 0이어도 분모가 양수다.

입력을 몇 번 훑는 연산뿐이라 시간과 추가 공간 모두 $O(BLD)$다. 학습 파라미터는 gamma와 beta를 합쳐 2D개다.

## 3. 실제 실수 복기 · `torch.var`의 기본값

처음 구현이 기준값과 어긋난 원인은 분산을 나누는 수였다.

```text
# 이전: 기본값 correction=1 -> N - 1로 나눈다
v = torch.var(x, dim=-1, keepdim=True)

# 수정: N으로 나눈다
v = torch.var(x, dim=-1, keepdim=True, correction=0)
```

기본값은 표본으로 모집단의 분산을 추정할 때 쓰는 식이다. LayerNorm은 토큰의 D개 값 자체를 정규화하므로 D로 나눈다. ε을 무시하면 이전 코드의 출력은 정답의 $\sqrt{(D-1)/D}$배다.

| D | 출력 비율 | 눈에 띄나? |
|---:|---:|---|
| 2 | 0.7071 | 바로 보인다 |
| 8 | 0.9354 | 채점(오차 1e-4)에서 걸린다 |
| 768 | 0.9993 | 숫자를 훑어서는 알기 어렵다 |

### 디버깅할 때 속기 쉬운 부분

노트북의 디버그 셀은 `out.std(dim=-1)`을 찍고 “should be ~1”이라고 적어 두었다. 저장된 결과는 이렇다.

```text
Your output std:  tensor([1.0690, 1.0690])
Match ref?       True
```

**1.0690은 틀린 값이 아니다.** `out.std()`도 기본값이 `correction=1`이라 $\sqrt{8/7}=1.0690$이 나온다. 반대로 분산을 `N - 1`로 나눈 **틀린 구현은 여기서 정확히 1.0000을 찍는다.** 정규화 직후의 표준편차를 확인하려면 `out.std(dim=-1, correction=0)`을 쓰고, 최종 판단은 `F.layer_norm`과 비교해서 한다.

## 4. 검증하기

1절의 손계산에서 두 행 모두 `[-1, 2]`가 나와야 한다. 값이 전부 같은 입력은 편차가 0이므로 beta가 그대로 나와야 한다.

```python
x = torch.tensor([[1.0, 3.0], [10.0, 14.0]])
gamma = torch.tensor([2.0, 3.0])
beta = torch.tensor([1.0, -1.0])

out = my_layer_norm(x, gamma, beta, eps=0.0)
expected = torch.tensor([[-1.0, 2.0], [-1.0, 2.0]])
assert out.shape == x.shape
torch.testing.assert_close(out, expected)

x = torch.full((2, 3, 2), 5.0)
out = my_layer_norm(x, gamma, beta)
torch.testing.assert_close(out, beta.expand_as(x))
```

3-D 입력과 1이 아닌 gamma, beta로 기준 구현과 출력 및 기울기를 비교한다. 3절의 `std` 차이도 함께 확인한다.

```python
import math

torch.manual_seed(0)
x = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
gamma = torch.randn(8, dtype=torch.float64, requires_grad=True)
beta = torch.randn(8, dtype=torch.float64, requires_grad=True)
w = torch.randn(2, 3, 8, dtype=torch.float64)

out = my_layer_norm(x, gamma, beta)
ref = torch.nn.functional.layer_norm(x, [8], gamma, beta)
torch.testing.assert_close(out, ref)
grads = torch.autograd.grad(out, (x, gamma, beta), grad_outputs=w)
ref_grads = torch.autograd.grad(ref, (x, gamma, beta), grad_outputs=w)
for g, r in zip(grads, ref_grads):
    torch.testing.assert_close(g, r)

plain = my_layer_norm(x, torch.ones_like(gamma), torch.zeros_like(beta), eps=0.0)
ones = plain.new_ones(2, 3)
torch.testing.assert_close(plain.std(dim=-1, correction=0), ones)
torch.testing.assert_close(plain.std(dim=-1), ones * math.sqrt(8 / 7))   # 1.0690

# 값이 모두 같은 토큰에서도 기울기가 유한해야 한다
flat = torch.full((1, 3), 3.0, requires_grad=True)
my_layer_norm(flat, torch.ones(3), torch.zeros(3))[0, 0].backward()
assert torch.isfinite(flat.grad).all()
```

위 코드와 채점 3개(3-D 기본 동작, 임의의 gamma·beta, gradient 연결)를 모두 통과했다. 채점의 gradient 테스트는 `x.grad`와 `gamma.grad`가 있는지만 본다. 값은 위처럼 기준 구현과 비교해야 확인된다.

## 5. 영어 라이브 코딩 스크립트

짧게 설명할 때는 아래 네 문단이면 된다.

> LayerNorm normalizes over the last dimension. For an input shaped batch by sequence length by hidden size, I’ll compute a separate mean and variance for each token, over its hidden features.

> I’ll take the mean along the last dimension and use `keepdim=True` so it broadcasts when I subtract it from the input. Then I’ll square the centered values and take their mean. LayerNorm divides by the number of features, so this is equivalent to calling `torch.var` with `correction=0`.

> Next, I’ll divide by the square root of variance plus epsilon. Finally, I’ll multiply by gamma and add beta. Both have one value per hidden feature and broadcast across the batch and sequence dimensions.

> I’d check that a 3D input keeps its shape, then compare the result with PyTorch’s `layer_norm` using nontrivial values for gamma and beta. I’d also test a constant input. The centered values should all be zero, so the output should equal beta broadcast across the input.

### 모의 면접 전체 대화

**Interviewer:** Implement Layer Normalization from scratch in PyTorch. Normalize over the last dimension only. The function should support autograd. You can’t use `torch.nn.LayerNorm` or `torch.nn.functional.layer_norm` in your implementation.

**Candidate:** Can I assume that x has at least one dimension and that gamma and beta are both one-dimensional tensors with length `x.shape[-1]`?

**Interviewer:** Yes.

**Candidate:** Okay. If x has shape batch, sequence length, hidden size, I’ll compute a separate mean and variance for each token, using that token’s hidden features. Then I’ll use the same gamma and beta for every token. The output should have the same shape as x.

*[2절 코드의 `mean`과 `centered`까지 입력한다.]*

**Candidate:** I’m using `dim=-1` so this works regardless of how many leading dimensions x has. `keepdim=True` leaves a size-one dimension at the end. For the 3D example, the mean has shape batch, sequence length, one, so it broadcasts across the hidden features when I subtract it.

*[나머지 세 줄을 입력한다.]*

**Candidate:** The variance is the mean of the squared deviations. LayerNorm divides by the number of features, so if I used `torch.var` here, I’d pass `correction=0`. Its default divides by N minus one.

**Candidate:** I add epsilon before taking the square root so the denominator stays positive even when all the values in a row are equal. Then gamma and beta broadcast along the last dimension. All of these operations are differentiable, so autograd can compute gradients for x, gamma, and beta.

**Interviewer:** How would you check it?

**Candidate:** I’ll start with two rows I can check by hand. I’ll use one, three and ten, fourteen. The first row has mean 2 and variance 1. The second has mean 12 and variance 4. With epsilon set to zero for this example, both rows should normalize to minus one, one. I’ll also use nontrivial gamma and beta so the test covers the scale and shift.

*[4절의 첫 번째 테스트를 입력하고 실행한다.]*

**Candidate:** I’ll also check a constant 3D input with the default epsilon. Every centered value should be zero, so the output should equal beta broadcast to the input shape.

**Interviewer:** What’s the complexity?

**Candidate:** Time is linear in the number of elements. Each reduction or elementwise operation does a linear pass over the input. This implementation also uses linear additional space for intermediates like `centered` and `normalized`.

### 기준값과 어긋난 걸 발견했을 때

> My output is off from the reference by a constant factor. I used `torch.var` with its default, which divides by N minus one. LayerNorm divides by N, so I’ll set `correction=0` and rerun the check.

## 6. 영어 꼬리 질문과 답변

**Your output’s standard deviation prints 1.069, not 1. Is that a bug?**  
No. `std` also divides by N minus one by default. With eight features that gives the square root of eight sevenths. If I pass `correction=0`, I get one.

**Why LayerNorm in a Transformer instead of BatchNorm?**  
LayerNorm uses only the current token, so the result doesn’t depend on the batch size or on the other examples. It also runs the same way in training and inference, with no running statistics to store.

**You normalize, then gamma and beta scale and shift again. Doesn’t that undo it?**  
Gamma and beta are shared by every token. The mean and scale we removed were different for each token, so a shared scale and shift can’t bring them back.

**Why put epsilon inside the square root?**  
If a token has zero variance, the square root has an infinite slope at zero, and backward gives NaN. With epsilon inside, the gradient stays finite.

**How is RMSNorm different?**  
RMSNorm skips the mean subtraction and the shift. It divides by the root mean square and applies only a learned scale.

## Complexity & optimization · 영어로 말하기

시간·중간 공간 O(BLD), 토큰별 평균과 분산 O(BL).

**수식 읽기**　`O(BLD)` → “big O of B times L times D” (빅 오 어브 비 타임즈 엘 타임즈 디)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Time is linear in the number of elements. | 타임 이즈 리니얼 / 인 더 넘버 어브 엘러먼츠 |
| I store one mean and one variance per token. | 아이 스토어 원 민 / 앤 원 베리언스 퍼 토큰 |
| I reuse the centered values, so I subtract the mean only once. | 아이 리유즈 더 센터드 밸류즈 / 소 아이 섭트랙트 더 민 온리 원스 |

## 7. 면접 직전 20초 복습

- 토큰마다 평균과 분산 하나씩. `(B, L, D) → (B, L, 1)`, `dim=-1, keepdim=True`.
- 분산은 **N으로 나눈다.** `torch.var(..., correction=0)` 또는 `centered.square().mean(...)`.
- `centered / (var + eps).sqrt() * gamma + beta`. eps는 루트 안에.
- `out.std()`의 1.0690은 기본값 `N - 1` 때문이다. `correction=0`으로 확인한다.
- 값이 모두 같은 입력 → 출력은 beta.

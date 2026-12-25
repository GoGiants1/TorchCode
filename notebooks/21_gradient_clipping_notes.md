# 21 · Gradient Norm Clipping 면접 노트

[21번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/21_gradient_clipping.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/gradient_clipping.py)

**왜 `@torch.no_grad()` 없이도 통과했을까?** 이번 `backward()`에서 `p.requires_grad`는 참이고 `p.grad.requires_grad`는 거짓이다. 최종 풀이의 `p.grad.mul_()`은 기울기 버퍼를 수정한다. 앞서 오류가 났던 `p.div_()`는 학습할 가중치 자체를 수정하려 했다. 두 줄의 차이가 핵심이다.

## 1. 한국어로 먼저 이해하기

면접에서는 “모든 기울기를 하나로 보고 L2 norm을 구하나요? 기울기는 제자리에서 바꾸고, 반환값은 변경 전 크기인가요?”라고 확인한다. 원문은 둘 다 맞다.

가중치의 기울기가 `(1, 2)` 모양의 `[[3, 4]]`, 편향의 기울기가 `(1,)` 모양의 `[12]`라고 하자. 모양이 달라도 전체를 벡터 $g=(3,4,12)$로 생각할 수 있다.

$$
r=\|g\|_2=\sqrt{\sum_i \|g_i\|_2^2}
=\sqrt{5^2+12^2}=13.
$$

`max_norm = 6.5`라면 공통 배율은 $6.5/13=0.5$다.

| 대상 | 변경 전 | 변경 후 |
|---|---|---|
| 가중치의 기울기 | `[[3, 4]]` | `[[1.5, 2]]` |
| 편향의 기울기 | `[12]` | `[6]` |
| 전체 L2 norm | 13 | 6.5 |

**반환값은 `13.0`이다.** 첫 번째 기울기는 크기가 5로 이미 한도보다 작지만 함께 줄인다. 각각 따로 자르면 크기가 5와 6.5가 되어 전체 크기는 $\sqrt{5^2+6.5^2}\approx8.20$이다. 한도도 넘고 두 기울기의 비율도 달라진다.

### 1.1. `p=2`를 어떻게 읽을까?

`param.grad.norm(p=2)`를 보면 **어떤 원소를 한 벡터로 묶고, 그 벡터의 길이를 어떻게 잴까?** 순서로 읽는다. `dim`이 묶을 축을 정하고, `p`가 길이의 정의를 정한다. `keepdim`은 결과의 모양만 바꾼다.

벡터 $x$의 $p$-norm은 $1\le p<\infty$에서 다음과 같다.

$$
\|x\|_p=\left(\sum_j |x_j|^p\right)^{1/p}.
$$

$x=(-3,4)$로 손계산해 보자. 부호가 달라도 길이는 같다.

| 텐서 메서드 | `torch.linalg` 표기 | 계산 | 결과 |
|---|---|---|---|
| `x.norm(p=1)` | `torch.linalg.vector_norm(x, ord=1)` | 절댓값의 합 $3+4$ | 7 |
| `x.norm(p=2)` | `torch.linalg.vector_norm(x, ord=2)` | 제곱합의 제곱근 $\sqrt{9+16}$ | 5 |
| `x.norm(p=float("inf"))` | `torch.linalg.vector_norm(x, ord=float("inf"))` | 가장 큰 절댓값 $\max(3,4)$ | 4 |

노트북의 `param.grad.norm(p=2)`와 아래 풀이의 `torch.linalg.vector_norm(p.grad)`는 같은 계산이다. `vector_norm`의 기본 `ord`는 2이고, `dim`을 생략하면 모든 축의 원소를 한 벡터로 본다. 이번 문제에서는 **기울기 텐서 하나당 스칼라 하나**가 필요하다.

### 1.2. 추가 연습 · 전체, 행별, 열별 norm과 정규화

같은 숫자 3, 4, 12를 세 행에 배치해 보자. 첫 행의 길이는 5, 둘째는 12, 셋째는 0이다. 전체 길이는 $\sqrt{5^2+12^2}=13$이다.

| 입력 `x.shape == (3, 2)` | 결과 shape | 결과 |
|---|---|---|
| `x.norm(p=2)` | `()` | `13.` |
| `x.norm(p=2, dim=1)` | `(3,)` | `[5., 12., 0.]` |
| `x.norm(p=2, dim=-1, keepdim=True)` | `(3, 1)` | `[[5.], [12.], [0.]]` |
| `x.norm(p=2, dim=0)` | `(2,)` | $[3,\sqrt{160}]$ |

`dim=1`은 각 행 안에서 열을 따라 더한다. `dim=0`은 각 열 안에서 행을 따라 더한다. 이 예제에서 마지막 축은 1이므로 `dim=-1`과 `dim=1`이 같다. 입력이 `(B, T, D)`이면 `dim=-1`은 D축을 줄여 토큰마다 길이 하나를 구한다. `keepdim=True`이면 결과는 `(B, T, 1)`이다.

**나눗셈에서 왜 축을 남길까?** PyTorch는 오른쪽 축부터 맞춘다. `(3, 2) / (3,)`은 2와 3이 맞지 않아 실패한다. `(3, 2) / (3, 1)`은 행마다 분모 하나를 두 열에 적용한다. 정사각형 입력에서는 `(2, 2) / (2,)`도 실행되지만, 행별 길이가 각각 다른 열에 적용되는 실수를 놓치기 쉽다.

```python
import torch

x = torch.tensor([[3., 4.], [0., 12.], [0., 0.]])
assert x.norm(p=2).item() == 13.0
lengths = x.norm(p=2, dim=-1, keepdim=True)
torch.testing.assert_close(lengths, torch.tensor([[5.], [12.], [0.]]))
torch.testing.assert_close(x.norm(p=2, dim=1), lengths.squeeze(-1))
torch.testing.assert_close(x.norm(p=2, dim=0), torch.tensor([3., 160**0.5]))

unit = x / lengths.clamp_min(1e-12)
torch.testing.assert_close(unit, torch.tensor([[0.6, 0.8], [0., 1.], [0., 0.]]))
torch.testing.assert_close(unit, torch.nn.functional.normalize(x, p=2, dim=-1))
```

이 float32 예제에서 `clamp_min`은 분모에 하한을 둬서 0벡터가 그대로 0으로 남는다. 길이가 하한보다 작은 벡터는 나눈 뒤에도 길이가 1보다 작다.

**21번에서는 행별 정규화를 하면 왜 틀릴까?** 위 예제에서 정규화하면 첫 두 행의 길이가 각각 1이 되어 전체 길이는 $\sqrt{2}$다. 반면 전역 한도가 1이면 모든 행을 **같은 13**으로 나눠야 전체 길이가 1이 되고 두 행의 길이 비율도 $5:12$로 유지된다. 한도 이하면 원래 값을 그대로 둔다.

### 1.3. 추가 연습 · `fro`, `nuc`, spectral을 한 행렬에서 비교하기

행렬 $A$의 특잇값 벡터를 $\sigma$라고 하자. 특잇값은 행렬이 서로 직교하는 주된 방향의 길이를 각각 몇 배로 바꾸는지 나타낸다. 아래 행렬은 두 행의 내적이 $3(-8)+4(6)=0$이고 행의 길이는 5와 10이다. 따라서 $AA^\top$의 대각 원소는 25와 100이고 나머지는 0이다. 고윳값의 제곱근을 큰 순서로 쓰면 특잇값은 $(10,5)$다.

$$
A=\begin{bmatrix}3&4\\-8&6\end{bmatrix},\qquad
AA^\top=\begin{bmatrix}25&0\\0&100\end{bmatrix}.
$$

| 이름 | `torch.linalg.matrix_norm(A, ord=...)` | 특잇값으로 계산 | 이 행렬의 값 |
|---|---|---|---|
| Frobenius | `"fro"` | $\|\sigma\|_2$ | $\sqrt{10^2+5^2}=\sqrt{125}$ |
| Nuclear | `"nuc"` | $\|\sigma\|_1$ | $10+5=15$ |
| Spectral | `2` | $\|\sigma\|_\infty$ | $10$ |

- **Frobenius**는 원소를 직접 제곱해 더해도 $\sqrt{9+16+64+36}=\sqrt{125}$가 된다. 2차원 기울기에서 `A.norm(p="fro")`와 `A.norm(p=2)`가 같은 이유다. 첫 시도의 핵심 문제는 `fro` 선택보다 가중치 자체를 읽은 데 있었다.
- **Nuclear**는 모든 특잇값의 합이다. 0이 아닌 특잇값의 개수가 rank이므로, 특잇값에 L1 페널티를 주면 일부가 0이 되도록 유도할 수 있다. 이 예제에서 원소 절댓값의 합은 21, 최대 절댓값 열 합인 행렬 1-norm은 11, nuclear norm은 15다.
- **Spectral**은 $\max_{\|v\|_2=1}\|Av\|_2$이다. 단위 벡터 $v=(-0.8,0.6)$을 넣으면 $Av=(0,10)$이므로 최대 증폭률 10을 직접 확인할 수 있다.

```python
import torch

A = torch.tensor([[3., 4.], [-8., 6.]])
s = torch.linalg.svdvals(A)
torch.testing.assert_close(s, torch.tensor([10., 5.]))

fro = torch.linalg.matrix_norm(A, ord="fro")
nuc = torch.linalg.matrix_norm(A, ord="nuc")
spectral = torch.linalg.matrix_norm(A, ord=2)
torch.testing.assert_close(fro, A.norm(p=2))
torch.testing.assert_close(fro, A.norm(p="fro"))
torch.testing.assert_close(fro, torch.linalg.vector_norm(s))
torch.testing.assert_close(nuc, A.norm(p="nuc"))
torch.testing.assert_close(nuc, s.sum())
torch.testing.assert_close(spectral, s.max())
assert torch.linalg.vector_norm(A, ord=1).item() == 21
assert torch.linalg.matrix_norm(A, ord=1).item() == 11

batch = torch.stack([A, A])  # (2, 2, 2)
assert torch.linalg.matrix_norm(batch, ord="fro").shape == (2,)
torch.testing.assert_close(torch.linalg.vector_norm(batch), torch.tensor(250.).sqrt())
```

**같은 `2`라도 함수 이름을 먼저 읽는다.** `vector_norm(A, ord=2)`는 원소 전체의 길이, `matrix_norm(A, ord=2)`는 최대 특잇값이다. 기본적으로 `matrix_norm`은 마지막 두 축을 행렬로 보고 앞의 배치 축을 유지한다. 21번처럼 벡터, 행렬, 고차원 기울기를 모두 같은 방식으로 처리할 때는 `vector_norm`이 편하다.

**계산 비용** — $m\times n$ 행렬에서 Frobenius norm은 원소를 한 번씩 읽어 $O(mn)$에 구한다. Nuclear와 spectral norm을 일반적인 dense SVD로 계산하면 $O(mn\min(m,n))$ 시간이 든다. 위의 SVD는 관계를 검증하기 위한 연습이다. 클리핑 구현에는 특잇값 분해가 필요 없다.

## 2. 수식에서 코드로

노트북처럼 두 번 순회할 수 있는 리스트를 받는다. 같은 장치의 유한한 실수형 dense gradient와 음수가 아닌 한도를 가정한다. `grad is None`을 건너뛰고 유효한 기울기가 없으면 0을 반환하는 처리는 추가 연습이다.

```python
import torch

def clip_grad_norm(parameters: list, max_norm: float) -> float:
    total_sq = None
    for p in parameters:
        if p.grad is None:
            continue
        norm_sq = torch.linalg.vector_norm(p.grad).square()  # 임의 shape → 스칼라
        total_sq = norm_sq if total_sq is None else total_sq + norm_sq

    if total_sq is None:
        return 0.0

    total_norm = total_sq.sqrt().item()
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(scale)  # shape과 저장 공간 유지

    return total_norm
```

첫 순회에서 전체 크기를 알아야 두 번째 순회에서 모든 기울기에 같은 배율을 적용할 수 있다. $r>M$일 때 $g'=(M/r)g$이므로 $\|g'\|_2=(M/r)r=M$이다. $M>0$이면 방향도 유지된다. $M=0$이면 0벡터가 되어 방향은 정의되지 않는다.

## 3. 실제 실수 복기

| 당시 코드 | 수정 | 이유 |
|---|---|---|
| `parameters.norm(p="fro")` | `for p in parameters:` | 리스트 자체에는 `norm` 메서드가 없다. |
| `l2_norm = param.norm(p="fro")` | `p.grad`의 norm을 제곱해 누적 | 가중치를 읽었고, 매번 덮어써 마지막 값만 남았다. |
| `l2_norm.where(l2_norm > max_norm, max_norm)` | 한도를 넘을 때만 `p.grad.mul_(scale)` | 조건이 참이면 큰 값을 그대로 두고, 거짓이면 한도로 올린다. 스칼라를 바꿔도 기울기는 그대로다. |
| `total_norm += param.grad.norm(2) ** 2` 직후 비교 | 루프가 끝나면 `total_sq.sqrt().item()` | 제곱합 10,000과 실제 크기 100은 다르다. |
| `param.div_(max_norm / total_norm)` | `param.grad.mul_(scale)` | 수정 대상과 연산이 모두 달랐다. 0.01로 나누면 값이 100배 커진다. |

### leaf tensor 오류와 no_grad

노트북의 `p`는 직접 생성한 leaf tensor이고 `requires_grad=True`다. 일반적인 gradient tracking 상태에서 여기에 `div_`를 호출하면 PyTorch가 제자리 수정을 막는다. `no_grad`로 감싸면 이 오류는 사라져도 가중치를 바꾸는 버그는 남는다.

이 문제의 순서는 **`loss.backward()` → `p.grad` 클리핑 → `optimizer.step()`** 이다. 기본 `backward()`가 만든 기울기는 여기서 미분을 추적하지 않으므로 데코레이터를 생략했다. 고차 미분을 위해 `create_graph=True`를 쓰면 기울기 자체가 그래프에 연결될 수 있다. 클리핑까지 미분해야 한다면 `.item()`과 제자리 수정이 들어간 이 풀이를 그대로 쓰지 않는다.

### 통과한 코드에서 한 줄 더 확인하기

현재 노트북의 `if total_norm >= max_norm:`은 채점 4개를 통과했다. 두 값이 모두 0이면 `0.0 / 0.0`을 계산하게 된다. 원문대로 `>`를 쓰면 이 경우를 건너뛰고, 한도와 정확히 같을 때 배율 1을 곱하는 작업도 줄인다.

## 4. 검증하기

노트북의 손실은 $L=10\sum_{i=1}^{100}p_i$다. 각 미분값은 10이므로 초기 가중치가 무작위여도 전체 크기는 $10\sqrt{100}=100$이다. 저장된 출력도 변경 전 100, 변경 후 1, 반환값 100이다.

아래 테스트는 위 함수 정의 다음에 실행한다. 먼저 오류가 났던 두 텐서의 속성과 가중치 보존을 확인한다. 이어서 1절의 손계산, 한도 이하, 0 한도, 기울기 누락을 검사한다.

```python
p = torch.randn(100, requires_grad=True)
(p * 10).sum().backward()
assert p.is_leaf and p.requires_grad and not p.grad.requires_grad
before = p.detach().clone()
grad = p.grad
assert clip_grad_norm([p], 1.0) == 100.0
assert p.grad is grad and torch.equal(p, before)
torch.testing.assert_close(p.grad, torch.full_like(p, 0.1))

w = torch.tensor([[1., 1.]], requires_grad=True)
b = torch.tensor([1.], requires_grad=True)
unused = torch.tensor([1.], requires_grad=True)
(w[0, 0] * 3 + w[0, 1] * 4 + b[0] * 12).backward()
assert clip_grad_norm([w, b, unused], 6.5) == 13.0
assert unused.grad is None
assert clip_grad_norm([w, b], 10.0) == 6.5
torch.testing.assert_close(w.grad, torch.tensor([[1.5, 2.]]))
torch.testing.assert_close(b.grad, torch.tensor([6.]))
assert clip_grad_norm([w, b], 0.0) == 6.5
assert clip_grad_norm([w, b], 0.0) == 0.0
assert clip_grad_norm([unused], 1.0) == 0.0
```

위 예제와 원문 채점 4개를 CPU에서 실행해 모두 통과했다. 원문 채점은 한도 준수, 원래 크기 반환, 한도 미만일 때 값 유지, 방향 보존을 확인한다.

## 5. 영어 라이브 코딩 스크립트

> Should I treat all the gradients as one long vector and return its original norm?
>
> I’ll sum the squared norms first, then take one square root.
>
> If the norm exceeds the limit, I’ll multiply every gradient by the same factor. That preserves the direction for a positive limit.
>
> I hit a leaf tensor error because I tried to change the weights. I’ll update their gradients instead.
>
> For gradients with norms of five and twelve, I expect thirteen back. With a limit of six point five, both gradients should be cut in half.

## 6. 영어 꼬리 질문과 답변

**Why does this work without `torch.no_grad()`?**  
With the default backward pass here, the gradient buffers don’t require gradients. I’m modifying those buffers, and the weights stay unchanged.

**Why use a strict greater-than check?**  
If both the norm and the limit are zero, there’s nothing to clip. A strict check avoids dividing zero by zero.

**Can I pass `model.parameters()` directly?**  
This implementation makes two passes. A generator would be exhausted after the first pass. I’d convert it to a list once, which stores one reference per parameter.

**Why call `.item()` only once?**  
The function returns a Python float. On a GPU, reading a scalar on the host can force synchronization, so I wait until I have the global norm.

### Norm을 영어로 설명하기

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I take the L2 norm along the last dimension. | 아이 테이크 디 엘 투 놈 / 얼롱 더 래스트 디멘션 |
| I keep that dimension so each row gets its own divisor. | 아이 킵 댓 디멘션 / 소 이치 로우 겟츠 잇츠 오운 디바이저 |
| The Frobenius norm is the L2 norm of the flattened matrix. | 더 프로비니어스 놈 이즈 / 디 엘 투 놈 어브 더 플래튼드 메이트릭스 |
| The nuclear norm sums the singular values. | 더 뉴클리어 놈 / 섬즈 더 싱귤러 밸류즈 |
| The spectral norm is the largest singular value. | 더 스펙트럴 놈 이즈 / 더 라지스트 싱귤러 밸류 |

## Complexity & optimization · 영어로 말하기

파라미터 텐서가 P개이고 기울기 원소가 총 N개라면 시간은 O(P + N)이다. 각 텐서에 비어 있지 않은 기울기가 있으면 O(N)이다. 최악의 경우 모든 원소를 읽고 한 번씩 수정해야 한다. 입력 리스트와 연산 내부 작업 공간을 제외하면 동시에 유지하는 추가 값은 스칼라 몇 개로 O(1)이다. `torch.cat`으로 합치면 O(N)짜리 복사본이 생긴다.

**수식 읽기**　`O(P + N)` → “big O of P plus N” (빅 오 어브 피 플러스 엔) · `O(1)` → “big O of one” (빅 오 어브 원)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Two passes still take linear time. | 투 패시즈 / 스틸 테이크 리니어 타임 |
| I only keep a few scalars, so extra space is constant. | 아이 온리 킵 어 퓨 스케일러즈 / 소 엑스트라 스페이스 이즈 콘스턴트 |
| I scale the gradients in place to avoid making a copy. | 아이 스케일 더 그래디언츠 인 플레이스 / 투 어보이드 메이킹 어 카피 |

## 7. 면접 직전 20초 복습

- 모든 `p.grad`를 한 벡터로 본다. **제곱 → 합 → 루트** 순서로 원래 크기 $r$을 구한다.
- $r>M$일 때만 `p.grad.mul_(M / r)`. 가중치는 그대로 두고 원래 크기 $r$을 반환한다.
- leaf 오류가 나면 먼저 수정 대상을 확인한다. 이 문제에서는 `p.grad.requires_grad == False`다.

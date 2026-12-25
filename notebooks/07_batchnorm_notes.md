# 07 · BatchNorm 면접 노트

[연습 노트북](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/07_batchnorm.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/batchnorm.py) · [예시 풀이](https://github.com/GoGiants1/TorchCode/blob/master/solutions/07_batchnorm_solution.ipynb)

**2번에서 놓친 핵심은 함수가 끝난 뒤에도 무엇이 남아야 하는가였다.** 학습 중에는 현재 배치로 출력을 계산하고, 다음 호출에서 쓸 통계도 갱신한다. 첫 풀이에서는 출력이 맞았지만 호출자가 가진 통계는 초기값 그대로였다. 현재 노트북의 `mul_().add_()`와 `detach()`가 이 문제를 해결한다.

## 1. 문제를 읽고 먼저 정할 것

| 항목 | Shape | 역할 |
|---|---|---|
| 입력 `x`, 출력 `out` | `(N, D)` | 행은 샘플, 열은 feature |
| `gamma`, `beta` | `(D,)` | feature별로 학습하는 배율과 이동량 |
| `batch_mean`, `batch_var` | `(D,)` | 현재 입력에서 계산하며 입력에 대한 미분에 참여 |
| `running_mean`, `running_var` | `(D,)` | 호출 사이에 보존하는 통계. 보통 0과 1로 초기화 |

| 모드 | 출력 계산에 쓸 통계 | 호출 후 running 통계 |
|---|---|---|
| 학습 | 현재 배치의 평균과 분산 | 두 텐서를 제자리에서 갱신 |
| 추론 | 저장된 평균과 분산 | 그대로 유지 |

각 열 $j$에 대해 아래 값을 계산한다. 이 문제에서는 분산의 분모가 $N$이다.

$$
\mu_j = \frac{1}{N}\sum_{i=1}^N x_{ij}, \qquad
v_j = \frac{1}{N}\sum_{i=1}^N (x_{ij}-\mu_j)^2
$$

$$
\hat{x}_{ij} = \frac{x_{ij}-\mu_j}{\sqrt{v_j+\epsilon}}, \qquad
y_{ij} = \gamma_j\hat{x}_{ij}+\beta_j
$$

학습 중 평균과 분산 각각에 지수이동평균(EMA)을 적용한다. $m$은 **새 배치에 주는 가중치**다.

$$
r_{\text{new}}=(1-m)r_{\text{old}}+m\,s_{\text{batch}}
$$

예를 들어 $m=0.1$이고 배치 평균이 차례로 10, 20이면 running mean은 $0 \to 1 \to 2.9$가 된다. 두 번째 학습 출력에서는 20을 빼고, 그 직후 추론에서는 2.9를 뺀다.

## 2. 손으로 풀어 보는 예제

입력이 아래와 같고 `gamma=1`, `beta=0`이라고 하자.

```text
x = [[1, 10],
     [3, 14]]

열별 평균       [2, 12]
평균을 뺀 값    [[-1, -2],
                [ 1,  2]]
열별 분산       [1, 4]
정규화 결과     [[-1, -1],
                [ 1,  1]]   (eps를 무시한 근삿값)
```

초기 running mean이 `[0, 0]`, running var가 `[1, 1]`이고 momentum이 0.1이면 호출 뒤 값은 각각 `[0.2, 1.2]`, `[1.0, 1.3]`이다. 첫 번째 열의 running var는 갱신해도 1이라서 **다른 초기값이나 다른 열도 확인**해야 한다.

## 3. 첫 풀이에서 놓친 부분

### ① 수식이 맞는데 2번에서 실패한 이유

```python
running_mean = b_mu * momentum + running_mean * (1 - momentum)
```

오른쪽에서 새 텐서를 만들고 함수 안의 이름만 그 텐서에 연결한다. 호출자는 여전히 원래 텐서를 가지고 있다. 이 함수는 출력만 반환하므로 갱신된 통계를 별도로 돌려받을 방법이 없다.

```python
r = torch.tensor([0.])
alias = r
r = r + 1
print(alias)  # tensor([0.])

r = alias
r.add_(1)
print(alias)  # tensor([1.])
```

[2번 테스트](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/batchnorm.py#L39-L51)는 출력값, running mean, running var 순으로 검사한다. `running_mean not updated correctly`까지 도달했다는 건 출력값 검사를 통과했다는 뜻이다. 첫 풀이에서는 running var에도 같은 문제가 있었다.

### ② keepdim을 생략할 수 있는 이유

Broadcasting은 오른쪽 끝부터 축을 맞춘다. 대응하는 크기가 같거나 둘 중 하나가 1이면 확장할 수 있다. 빠진 왼쪽 축은 크기 1처럼 취급한다.

```text
BatchNorm                         LayerNorm
x          (8, 4)                 x          (8, 4)
dim=0         (4,)                dim=-1        (8,)  ← 4와 8이 충돌
정렬 후     (1, 4)                 keepdim    (8, 1)  ← 각 행의 평균
결과        (8, 4)                 결과       (8, 4)
```

- 정규화만 보면 `(D,)`와 `(1, D)` 모두 가능하다.
- `running_mean.lerp_(batch_mean, m)`에서 대상은 `(D,)`다. 소스가 `(1, D)`면 연산 결과가 `(1, D)`가 되어 대상의 차원 수를 바꿔야 하므로 실패한다. `add_`도 마찬가지다.
- `keepdim=True`를 유지한다면 업데이트할 때만 `batch_mean.squeeze(0)`을 쓴다. 인자 없는 `squeeze()`는 D가 1일 때 feature 축까지 제거한다.
- LayerNorm에서 N과 D가 같으면 잘못된 축으로 빼도 실행될 수 있다. 테스트에는 `(3, 5)`처럼 두 크기가 다른 입력을 포함한다.

### ③ 원본 변경과 gradient 추적은 별개다

현재 노트북의 한 줄을 두 연산으로 풀어 보자.

```python
running_mean.mul_(1 - momentum)
running_mean.add_(momentum * batch_mean.detach())
```

첫 줄은 기존 값에 이전 통계의 가중치를 곱한다. 둘째 줄은 새 배치의 기여분을 더한다. 밑줄은 원본 변경을 의미한다. `detach()`는 이번 업데이트에 쓸 평균을 연산 그래프에서 분리한다.

#### 왜 mul_에는 detach가 없고 add_에는 있을까?

**어느 입력에서 gradient가 들어오는지**를 보면 된다. 여기서는 `momentum`이 파이썬 실수이고, 기존 버퍼는 이전 호출에서도 그래프와 분리해 두었다고 가정한다.

| 연산 | 들어오는 값 | 판단 |
|---|---|---|
| `running_mean.mul_(1 - momentum)` | 미분을 추적하지 않는 버퍼와 상수 | 끊을 연결이 없다 |
| `running_mean.add_(momentum * batch_mean.detach())` | 현재 입력 x에서 계산한 평균과 상수 | x로 이어지는 경로를 평균에서 끊는다 |

실제로 `detach()`를 호출하는 대상은 `batch_mean`이다. `add_`를 실행하기 **전에** 연결을 끊는다. 예를 들어 같은 EMA를 아래처럼 쓰면 `add_`에 전달하는 값도 분명해진다.

    observation = batch_mean.detach()
    running_mean.mul_(1 - momentum)
    running_mean.add_(observation, alpha=momentum)

반대로 입력에서 구한 배율로 버퍼를 곱하고 상수 1을 더하는 상황이라면 `buffer.mul_(scale.detach()).add_(1.0)`처럼 곱셈 쪽에서 분리한다. 두 연산 모두 통계 기록용이라면 전체 업데이트를 `with torch.no_grad():` 안에 두어도 된다.

```text
x → batch_mean, batch_var ─┬→ 정규화 → gamma, beta 적용 → loss
                           └→ detach → running 통계 갱신
```

처음에 `running_mean.requires_grad=False`여도 미분 가능한 `batch_mean`을 그대로 더하면 `running_mean`에 `grad_fn`이 생길 수 있다. 여러 배치의 그래프가 통계를 통해 연결되고 메모리를 불필요하게 쓸 수 있다. 업데이트를 마친 뒤 `running_mean.detach()`만 호출하고 반환값을 버려도 원본의 연결은 남는다.

반대로 **정규화 경로에서 평균·분산까지 detach하면 입력 gradient가 틀린다.** 평균만 빼는 작은 예제로 직접 확인할 수 있다.

```python
x = torch.tensor([2., 4.], requires_grad=True)
a = (x - x.mean()).sum()
b = (x - x.mean().detach()).sum()
print(a.item(), b.item())           # 0.0 0.0
print(torch.autograd.grad(a, x)[0])  # tensor([0., 0.])
print(torch.autograd.grad(b, x)[0])  # tensor([1., 1.])
```

첫 식은 어떤 입력에서도 합이 0이므로 미분값도 0이다. 둘째 식은 평균을 상수로 취급해서 각 원소의 직접적인 기여만 남는다. 따라서 `x.grad is not None`만으로 미분의 정확성을 보장할 수 없다.

## 4. 면접에서 작성할 코드

현재 노트북과 같은 방식으로 구현하되, 평균과 분산에 바로 `mean`, `var`라는 이름을 사용한다.

```python
import torch

def my_batch_norm(
    x, gamma, beta, running_mean, running_var,
    eps=1e-5, momentum=0.1, training=True,
):
    if training:
        mean = x.mean(dim=0)
        var = x.var(dim=0, unbiased=False)

        running_mean.mul_(1 - momentum).add_(momentum * mean.detach())
        running_var.mul_(1 - momentum).add_(momentum * var.detach())
    else:
        mean = running_mean
        var = running_var

    x_norm = (x - mean) / torch.sqrt(var + eps)
    return gamma * x_norm + beta
```

### 같은 업데이트를 표현하는 다른 방법

아래 블록은 각각 위 코드의 두 갱신 줄을 **대체**한다. 하나만 선택한다.

```python
# 1. 수식을 그대로 읽기 쉬운 방식
with torch.no_grad():
    running_mean.copy_((1 - momentum) * running_mean + momentum * mean)
    running_var.copy_((1 - momentum) * running_var + momentum * var)
```

```python
# 2. add_의 alpha로 새 값에 가중치 적용
with torch.no_grad():
    running_mean.mul_(1 - momentum).add_(mean, alpha=momentum)
    running_var.mul_(1 - momentum).add_(var, alpha=momentum)
```

```python
# 3. 선형 보간으로 EMA 표현
with torch.no_grad():
    running_mean.lerp_(mean, momentum)
    running_var.lerp_(var, momentum)
```

`r.lerp_(s, m)`은 $r + m(s-r)$을 계산해 저장한다. 전개하면 $(1-m)r+ms$다. `r[:] = ...`도 이 문제의 1차원 버퍼를 제자리에서 바꿀 수 있다. `no_grad()` 안에서도 `r = ...`는 여전히 재할당이다.

| 도구 | 언제 쓰는가 | 주의점 |
|---|---|---|
| `x.detach()` | 특정 경로에서만 미분을 끊을 때 | 원본과 저장 공간을 공유한다 |
| `x.clone()` | 독립적인 복사본이 필요할 때 | 미분 연결은 유지한다 |
| `x.detach().clone()` | 현재 값을 독립적으로 저장할 때 | 별도 메모리를 쓴다 |
| `torch.no_grad()` | 통계 갱신 등 연산 블록의 기록을 끌 때 | 정규화까지 감싸면 필요한 미분도 사라진다 |
| `model.eval()` | BatchNorm, Dropout 등의 동작 모드를 바꿀 때 | 자동 미분은 별도로 제어한다 |

`.data`를 통한 수정은 autograd의 변경 검사를 우회할 수 있어 피한다. 역전파에 필요한 값을 제자리에서 덮어쓰면 오류가 날 수 있으므로 여기서는 통계 버퍼만 변경한다.

## 5. 검증과 추가 질문 대비

### 채점기가 확인하는 것과 직접 더 확인할 것

| 테스트 | 실제 검사 | 추가로 확인할 것 |
|---|---|---|
| 1 | 출력 shape과 열별 평균. gamma가 1이고 beta가 0인 경우 | 일반적인 gamma, beta에서는 출력 평균이 beta에 가깝다 |
| 2 | 학습 출력과 한 번 갱신한 두 통계 | 두 번째 배치에도 첫 배치의 정보가 남는가? |
| 3 | 추론 출력 | 추론 전후 두 버퍼가 동일한가? |
| 4 | x, gamma, beta의 grad 존재 여부 | 실제 미분값이 맞고 버퍼에 그래프가 없는가? |

아래는 4절의 함수를 정의한 뒤 바로 실행할 수 있는 추가 검사다. 입력을 10만큼 옮겨도 학습 출력은 같지만 running mean은 달라져야 한다.

```python
x = torch.tensor([[1., 10.], [3., 14.]], requires_grad=True)
g, b = torch.ones(2), torch.zeros(2)
rm, rv = torch.zeros(2), torch.ones(2)

y1 = my_batch_norm(x, g, b, rm, rv)
torch.testing.assert_close(rm, torch.tensor([0.2, 1.2]))
torch.testing.assert_close(rv, torch.tensor([1.0, 1.3]))

y2 = my_batch_norm(x + 10, g, b, rm, rv)
torch.testing.assert_close(y1, y2)
torch.testing.assert_close(rm, torch.tensor([1.38, 3.28]))
torch.testing.assert_close(rv, torch.tensor([1.0, 1.57]))
assert not rm.requires_grad and not rv.requires_grad

before = rm.clone(), rv.clone()
pred = my_batch_norm(x, g, b, rm, rv, training=False)
torch.testing.assert_close(pred, (x - before[0]) / torch.sqrt(before[1] + 1e-5))
assert torch.equal(rm, before[0]) and torch.equal(rv, before[1])
```

### 실전에서 자주 헷갈리는 부분

- **분산의 정의** — 이 과제는 학습 출력과 running var에 모두 `unbiased=False`를 쓴다. [실제 PyTorch BatchNorm1d](https://docs.pytorch.org/docs/2.12/generated/torch.nn.BatchNorm1d.html)는 학습 출력에는 $N$으로 나눈 분산, running var 갱신에는 $N-1$로 나눈 분산을 쓴다. 면접에서는 어느 규칙을 따를지 먼저 확인한다.
- **디버그 출력의 1.0690** — 샘플이 8개일 때 정규화에는 분모 8을 썼지만 `out_train.std(dim=0)`는 기본적으로 분모 7을 쓴다. 그래서 gamma가 1이면 $\sqrt{8/7}\approx1.069$가 나온다. `out_train.std(dim=0, unbiased=False)`로 비교한다. eps 때문에 정확히 1일 필요도 없다.
- **상수 열과 작은 배치** — 분산이 0이면 eps 덕분에 0으로 나누지 않는다. 해당 열의 학습 출력은 beta다. 이 구현에서 N이 1이면 모든 열이 그렇게 된다. 실제 PyTorch의 학습 모드는 채널당 값이 하나인 입력을 거부한다. 작은 배치에서는 통계의 변동도 커진다.
- **학습하는 값과 저장하는 값** — 모듈로 만들면 gamma와 beta는 `nn.Parameter`, 두 통계는 `register_buffer`로 등록한다. 기본 persistent buffer는 `state_dict()`에 포함되고 모델의 장치 이동을 따르며 optimizer에 넘기는 `parameters()`에서는 제외된다.
- **입력 축 확장** — CNN의 `(N, C, H, W)`는 채널별로 `dim=(0, 2, 3)`을 줄인다. 통계는 `(C,)`로 저장하고 정규화할 때 `(1, C, 1, 1)`로 바꾼다. gamma와 beta도 같은 방식으로 정렬한다.
- **비용** — 시간은 $O(ND)$, 저장하는 통계는 $O(D)$다. 이 구현에서는 출력과 정규화 중간 텐서가 $O(ND)$ 공간을 쓴다.

## 6. 영어 라이브 코딩 스크립트

### 문제를 받았을 때

> Let me check the input shape and the state updates first. I’m assuming each row is a sample and each column is a feature. Should I update the two running statistics in place and return just the output? Also, should I use the same variance estimate for normalization and for the running update?

> Great. I’ll use the population variance for both, as specified in this exercise.

### 학습 분기를 작성하면서

> I want one mean and one variance per feature, so I’ll reduce over dimension zero. Both results have shape D. When I subtract the mean, PyTorch lines it up with the last dimension of the input and broadcasts it across the batch.

> I’m setting unbiased to false because the denominator here is N. I’ll keep both statistics connected to the input so that backpropagation accounts for how the mean and variance change with x.

### 통계를 갱신하면서

> I need to do two things with those statistics. I’ll use them directly for the current output, and I’ll use detached values to update the running estimates. With momentum set to point one, I keep ninety percent of the old estimate and add ten percent of the new observation.

> The caller holds references to these tensors. I’ll use in-place multiply and add so the caller sees the updated values after the function returns.

### 추론 분기와 반환값을 작성하면서

> At evaluation time, I’ll read the stored statistics and leave them unchanged. Both branches now give me a mean and a variance, so I can share the normalization code. I’ll add epsilon inside the square root to handle zero variance, then scale by gamma and shift by beta.

### 검증하면서

> I’ll start with one feature and two values, one and three. The mean is two and the population variance is one. With an initial running mean of zero and momentum of point one, the caller should see point two after the call. I’ll also test a feature whose variance differs from the initial running variance, so I can tell whether that update happened.

> Next, I’ll shift the batch by ten. The training output should stay the same, but the running mean should move. Finally, I’ll check that evaluation leaves both buffers unchanged and that gradients reach the input, gamma, and beta.

### 2번 실패를 면접 중 발견했을 때

> The output comparison passed, so I’ll check the state update first. I see the issue. I assigned a new tensor to the local name, so the caller still has the original tensor. I’ll change that to an in-place update for both buffers. I’ll also drop keepdim so the batch statistics match the one-dimensional buffers. Then I’ll rerun the test and check the values after a second call.

## 7. 영어 실전 Q&A

**Q1. Why do we need running statistics at all?**

> During training, each example is normalized using the current batch. At inference time, I want a prediction to be independent of which other examples happen to be in the batch. The stored estimates give me fixed statistics, even for a single example.

**Q2. Would your original assignment ever be correct?**

> Yes. If the function returned the output and both updated statistics, the caller could keep the new tensors. This interface returns only the output, so I need to mutate the supplied buffers.

**Q3. Why does keepdim matter if broadcasting already works?**

> Subtraction can produce a new N-by-D result. An in-place update has to fit the existing D-element destination. A one-by-D source adds a leading dimension, so I reduce directly to a vector or squeeze dimension zero before the update.

**Q4. The buffer starts with requires_grad set to false. Why detach anything?**

> The batch mean depends on the input. If I add it directly, the update can give the buffer a gradient history and link successive batches. I detach the value used for bookkeeping so the buffer stays independent of that graph.

**Q5. What if you detach the mean before normalization?**

> The forward values stay the same, but the input gradient changes. For example, the sum of x minus its mean is always zero. Its gradient should be zero. If I detach the mean, autograd treats it as a constant and gives me a gradient of one for each element.

**Q6. Could you write the update without detach?**

> Yes. I’d wrap just the two updates in torch.no_grad and use lerp underscore. It moves the old estimate a fraction of the way toward the new value. I’d leave the batch statistics and the normalization outside that block.

**Q7. Does detach make a copy?**

> It shares storage with the original tensor. If I need an independent snapshot with no gradient history, I use detach followed by clone. That’s useful when I want to compare a buffer before and after an in-place update.

**Q8. Is this exactly what PyTorch BatchNorm does?**

> There’s one important difference in the variance update. For a batch of N examples per feature, PyTorch divides by N for the training output and by N minus one for the running variance estimate. This exercise asks me to divide by N in both places.

**Q9. Why did your debug output show a standard deviation of 1.069?**

> I normalized eight values using a denominator of eight. The default standard deviation calculation uses seven, so I’d expect roughly the square root of eight over seven. I’d use the same correction in both calculations before looking for a bug.

**Q10. Are eval mode and no_grad interchangeable?**

> They control different things. Eval mode tells BatchNorm to use its stored statistics under the default configuration. No_grad controls whether operations are recorded for backpropagation. A module in training mode can still update its running statistics inside no_grad.

**Q11. How would you compare BatchNorm and LayerNorm?**

> For this matrix, BatchNorm normalizes each column across examples. LayerNorm normalizes each row across features. LayerNorm can compute its statistics from a single example, so it doesn’t need running averages and doesn’t depend on the other examples in the batch.

**Q12. How would you test the backward pass more carefully?**

> I’d use gradcheck with small double-precision inputs and fresh running buffers for every call. I’d check the input, gamma, and beta. A gradient can exist and still be numerically wrong, especially if I detached a statistic too early.

**Q13. What happens at the two extremes of momentum?**

> At zero, the running estimates stay fixed. At one, the latest batch replaces them completely. In either case, the training output still uses the current batch statistics.

**Q14. Why do you detach the value you add but not the value you multiply by?**

> The running mean has no gradient history, and momentum is a fixed scalar. So the multiplication has no path back to the input. The batch mean does depend on the input, so I detach it before adding it to the buffer. If the multiplier came from the model, I’d detach that too for this bookkeeping update.

## Complexity & optimization · 영어로 말하기

훈련 시 시간·중간 공간 O(ND), feature별 통계 O(D).

**수식 읽기**　`O(ND)` → “big O of N times D” (빅 오 어브 엔 타임즈 디)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I visit every feature in every sample. | 아이 비짓 에브리 피처 / 인 에브리 샘플 |
| The normalized batch takes up as much space as the input. | 더 노멀라이즈드 배치 / 테익스 업 애즈 머치 스페이스 애즈 디 인풋 |
| At inference, I reuse the running statistics to skip the batch reductions. | 앳 인퍼런스 / 아이 리유즈 더 러닝 스터티스틱스 / 투 스킵 더 배치 리덕션즈 |

## 8. 면접 직전 20초 요약

**열별로 계산 → 학습 출력과 통계 저장 경로 분리 → 추론 시 저장값 사용 → 출력과 호출 후 상태를 각각 검증.**

> I normalize each feature across the batch. During training, I keep the batch statistics differentiable for the output and use detached values for the in-place running updates. During evaluation, I use the stored statistics. I test both the returned values and the state left behind.

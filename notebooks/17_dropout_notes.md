# 17 · Implement Dropout 면접 노트

[17번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/17_dropout.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/dropout.py)

**난수는 남길지 결정하고, 생존 확률은 남긴 값을 몇 배로 키울지 결정한다.** 비교식 `r >= p` 자체가 이미 bool 마스크다.

## 1. 한국어로 먼저 이해하기

면접에서 먼저 “`p`는 제거 확률인가요? 각 원소를 독립적으로 뽑나요? 평가 시 입력을 그대로 반환하나요?”라고 확인한다. 원문은 셋 다 그렇다. 입력은 실수 텐서로 가정하고, 출력은 입력과 같은 shape이다. `nn.Dropout`과 `F.dropout`은 사용할 수 없다.

### 왜 생존 확률로 나눌까?

입력이 딱 하나, `x = 10`이라고 하자. `p = 0.75`면 평균적으로 네 번 중 세 번은 0이 된다. 네 번의 출력 합이 평균 40이 되려면 살아남을 때 얼마를 내보내야 할까?

| 살아남았을 때 | 출력 기댓값 |
|---|---|
| 그대로 10 | 0.25 × 10 = 2.5 |
| 생존 확률을 곱해 2.5 | 0.25 × 2.5 = 0.625 |
| 생존 확률로 나눠 40 | 0.25 × 40 = 10 |

생존 확률은 기댓값 계산에 이미 한 번 들어간다. 남은 값에 곱할 배율을 $k$라고 하면, 모든 입력에 대해 다음 식이 성립해야 한다.

$$
E[y \mid x] = p \cdot 0 + (1-p)kx = x
\quad\Rightarrow\quad k = \frac{1}{1-p} \quad (p < 1).
$$

한 번 실행할 때 네 개 중 정확히 하나만 남는다는 보장은 없다. **각 원소를 반복해서 관찰했을 때의 평균**이 원래 값에 가까워진다. 학습 중에 이렇게 보정하는 방식을 inverted dropout이라고 한다.

## 2. 수식에서 코드로

`r`을 [0, 1)에서 균등하게 뽑으면 `r < p`인 구간의 길이가 `p`다. 이 구간을 제거하고 나머지를 남긴다.

```python
import torch
import torch.nn as nn

class MyDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            return x * 0
        mask = torch.rand_like(x) >= self.p
        return x * mask / (1 - self.p)
```

- `self.training`은 기본값이 `True`다. `.eval()`이면 `False`, `.train()`이면 다시 `True`다. `torch.no_grad()`는 이 값을 바꾸지 않는다.
- 입력이 `(B, D)`라면 난수, 마스크, 출력도 모두 `(B, D)`다. 배치 축이나 특징 축을 따라 마스크를 공유하지 않는다.
- 원소가 N개면 일반적인 학습 경로의 시간과 추가 공간은 각각 O(N)이다. 평가 시 입력을 바로 반환하므로 둘 다 O(1)이다.

**추가 경계값 처리** — 원문 채점은 `p=0.3`과 `0.5`를 사용한다. 위 풀이는 유효한 확률을 가정하고 양 끝도 처리했다. `p=0`이면 난수가 필요 없다. `p=1`이면 모두 제거하므로 기댓값 보정이 불가능하다. 유한한 입력에 `x * 0`을 쓰면 0으로 나누지 않고 역전파 경로도 유지한다.

## 3. 실제 실수 복기

처음에는 제거 비율 테스트는 통과했는데 스케일 테스트만 실패했다. 입력이 전부 1이고 `p=0.5`일 때 남은 값이 2여야 하는데, 출력에 `1.1794`, `1.7369`처럼 서로 다른 값이 보였다.

```python
prop = torch.tensor([0.8, 0.2, 0.7, 0.1])
p = 0.5
wrong = torch.where(prop > p, prop, 0)  # [0.8, 0, 0.7, 0]
fixed = wrong.bool()                    # [True, False, True, False]
direct = prop > p                       # fixed와 같은 결과

torch.testing.assert_close(wrong / (1 - p), torch.tensor([1.6, 0., 1.4, 0.]))
assert torch.equal(fixed, direct)
torch.testing.assert_close(direct / (1 - p), torch.tensor([2., 0., 2., 0.]))
```

첫 코드에서는 살아남은 입력에 난수까지 곱했다. 그래서 제거할 위치는 맞아도 남은 값의 크기가 달랐다.

### 지금처럼 `.bool()`을 붙여도 될까?

| 표현 | 판단 |
|---|---|
| `torch.where(prop > p, prop, 0).bool()` | 현재 풀이. 남긴 난수가 모두 양수라서 정확히 동작한다. |
| `torch.where(prop > p, 1, 0)` | 0과 1로도 곱셈이 가능하다. 정수 마스크를 따로 만든다. |
| `prop > p` | 현재 풀이와 같은 결과다. 비교 결과를 바로 쓴다. |
| `prop >= p` | 면접에서 추천한다. 제거 조건 `prop < p`의 정확한 반대다. |

`>`와 `>=`는 난수가 정확히 `p`일 때만 다르다. 예를 들어 `p=0`에서 난수 0도 남기려면 `>=`가 맞다. 위 풀이는 이 경우 입력을 바로 반환한다.

`prop.bool()`만 쓰면 0이 아닌 난수가 전부 참이 되어 `p`가 반영되지 않는다. 파이썬의 `bool(prop)`은 텐서 전체를 참·거짓 하나로 판단하려 하므로 원소가 여러 개면 오류가 난다.

## 4. 검증하기

위 코드 블록들을 순서대로 실행한다. 입력이 1이고 `p=0.5`라면 출력은 0 또는 2다. 합을 미분하면 제거된 위치의 기울기는 0, 남은 위치는 2다. `p=0.3`에서는 약 30%가 사라지고 평균은 1에 가까워야 한다.

```python
torch.manual_seed(42)
d = MyDropout(0.5)
x = torch.ones(1000, requires_grad=True)
y = d(x)
assert y.shape == x.shape
assert set(y.tolist()) == {0.0, 2.0}
y.sum().backward()
torch.testing.assert_close(x.grad, y.detach())  # 입력이 모두 1인 예제

d.eval()
assert torch.equal(d(x), x)
d.train()
torch.manual_seed(0)
z = MyDropout(0.3)(torch.ones(10000))
assert 0.25 < (z == 0).float().mean().item() < 0.35
assert abs(z.mean().item() - 1) < 0.05

assert torch.equal(MyDropout(0)(x), x)
assert torch.equal(MyDropout(1)(x), torch.zeros_like(x))
```

## 5. 영어 라이브 코딩 스크립트

> I’ll confirm that p is the probability of dropping each element independently.  
> In evaluation mode, I’ll return the input unchanged.  
> During training, I’ll draw one uniform random number per element.  
> I’ll keep each element whose draw is at least p. The comparison already gives me a Boolean mask.  
> Each element survives with probability one minus p, so I’ll divide by that probability to preserve its expected value.  
> If p is one, I’ll return zeros before dividing.  
> I’ll test with all ones and p equal to 0.5. I expect only zeros and twos.  
> I saw values like 1.18. I was multiplying by the random draws, so I’ll use the comparison directly.

## 6. 영어 꼬리 질문과 답변

**Why can the drop rate be correct while the scaling is wrong?**  
The drop rate only checks which outputs are zero. I also need to check the magnitude of each surviving output.

**Does dropout preserve the sum on every forward pass?**  
No. The number and positions of survivors vary. The expected sum stays the same for p below one.

**Could you use Bernoulli sampling instead?**  
Yes. I’d use `torch.bernoulli(torch.full_like(x, 1 - self.p))` because a one means keep.

**What does the backward pass do?**  
It multiplies the upstream gradient by the same mask and scale used in the forward pass. I don’t sample a new mask.

## Complexity & optimization · 영어로 말하기

일반 훈련 경로의 시간·중간 공간 O(N), 평가 시 둘 다 O(1).

**수식 읽기**　`O(1)` → “big O of one” (빅 오 어브 원)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| During training, I sample one mask value per element. | 듀어링 트레이닝 / 아이 샘플 원 매스크 밸류 퍼 엘러먼트 |
| That takes linear time and linear space. | 댓 테익스 리니어 타임 앤 리니어 스페이스 |
| At evaluation time, I just return the input, so both costs are constant. | 앳 이밸류에이션 타임 / 아이 저스트 리턴 디 인풋 / 소 보쓰 코스츠 아 콘스턴트 |

## 7. 면접 직전 20초 복습

- `p`는 제거 확률, `1-p`는 생존 확률. 학습 시 `x * (torch.rand_like(x) >= p) / (1-p)`.
- 입력, 마스크, 출력 shape은 같다. 비교 결과가 이미 bool이다.
- `eval()`이면 그대로 반환한다. 학습 시 `p=1`은 나누기 전에 처리한다.
- 입력이 1이고 `p=0.5`면 0 또는 2만 나온다.

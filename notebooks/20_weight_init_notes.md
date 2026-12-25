# 20 · Kaiming Initialization 면접 노트

[20번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/20_weight_init.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/weight_init.py)

**이미 난수가 담긴 텐서가 있으면 `copy_()`로 복사한다. 여기서는 난수를 새로 뽑으므로 `weight.normal_()`로 목적지에 바로 쓴다.** 이 한 번의 연산으로 초기화와 동일 객체 반환을 모두 해결한다.

## 1. 한국어로 먼저 이해하기

면접에서는 “가중치는 실수형이고, 두 번째 축이 입력 개수이며, 받은 객체를 그대로 반환하면 되나요?”라고 확인한다. 원문은 `fan_in = weight.shape[1]`로 지정한다. 아래에서는 입력 개수가 양수인 선형층을 예로 든다.

- 입력 `x`는 `(B, I)`, 가중치 `weight`는 `(O, I)`다. `x @ weight.T`의 결과는 `(B, O)`다.
- 출력 하나를 만들 때 가중치 한 행과 입력 벡터를 내적한다. 한 행에 항이 $I$개이므로 $\mathrm{fan\_in}=I$다.
- 함수가 반환하는 것은 초기화한 가중치 `(O, I)`다. 호출자가 반환값을 무시해도 원본이 바뀌어야 한다.

예를 들어 `torch.empty(3, 8)`이면 출력 하나에 입력 8개가 연결된다. 가중치 24개 각각의 목표 분산은 $2/8=0.25$, **표준편차는 $\sqrt{0.25}=0.5$**다. 따라서 `normal_()`의 두 번째 인자는 `0.5`다. 24개를 실제로 뽑은 표본의 표준편차는 이 값과 다를 수 있다.

### 심화 · 왜 분자에 2가 들어갈까?

편향이 없고 가중치들이 서로 독립이며 입력과도 독립이라고 하자. 각 입력의 제곱평균을 $q=\mathbb E[x_i^2]$, 평균이 0인 가중치의 분산을 $s^2$라 두면 내적을 제곱할 때 교차항의 기댓값이 0이 된다.

$$
z=\sum_{i=1}^{I}w_i x_i,\qquad
\mathbb E[z^2]=I s^2 q.
$$

$z$의 분포가 0을 중심으로 대칭이면 양수 쪽이 제곱평균의 절반을 담당한다. ReLU를 지난 뒤에도 제곱평균을 $q$로 유지하려면

$$
\mathbb E[\mathrm{ReLU}(z)^2]=\tfrac12 I s^2 q=q
\quad\Rightarrow\quad s=\sqrt{2/I}.
$$

위 예에서 $q=1$이면 내적 후에는 $8\times0.25=2$, ReLU 후에는 $2/2=1$이다. ReLU 출력은 평균이 보통 양수이므로 면접에서는 **제곱평균(second moment)**을 보존한다고 표현하는 게 정확하다.

## 2. 수식에서 코드로

```python
import math
import torch

@torch.no_grad()
def kaiming_init(weight: torch.Tensor) -> torch.Tensor:
    fan_in = weight.size(1)  # (out_features, in_features) -> in_features
    std = math.sqrt(2.0 / fan_in)
    return weight.normal_(mean=0.0, std=std)
```

`normal_`은 기존 값을 읽어 더하지 않고 각 위치를 정규분포 표본으로 덮어쓴다. 반환값은 `weight` 자신이다. 원본의 dtype과 device에서 바로 생성한다.

`@torch.no_grad()`는 학습용 `nn.Parameter`까지 고려한 선택이다. 초기화 연산을 기록하지 않아 gradient가 필요한 leaf 텐서에도 쓸 수 있다. 이후 학습에 필요한 `requires_grad` 설정은 유지된다.

**최적성** — 가중치의 원소 수 `weight.numel()`을 $N$이라 하자. 모든 원소를 적어도 한 번 써야 하므로 시간 하한은 $\Omega(N)$이다. 직접 채우면 시간 $\Theta(N)$, 입력 저장 공간과 난수 생성기 내부 상태를 제외한 추가 텐서 공간은 $O(1)$이다.

## 3. 실제 풀이 복기 · 왜 `copy_()`가 통했나?

노트북에서 통과한 코드는 다음과 같다.

```python
fan_in = weight.size(1)
weight.copy_(torch.normal(0, math.sqrt(2 / fan_in), size=weight.size()))
return weight
```

`torch.empty`가 이미 저장 공간을 확보했다. `copy_`는 그 공간에 새 값을 써 주므로 호출자가 가진 참조도 변경된 값을 본다. 노트북의 `(256, 512)` 실행 결과는 평균 `-0.0000`, 표준편차 `0.0624`로 목표 `0.0625`에 가까웠고 채점도 4/4 통과했다.

| 작성 방식 | 호출자가 가진 원본 | 추가 텐서 공간 |
|---|---|---|
| `weight = torch.normal(...)` | 그대로 남음. 함수 안의 이름만 새 객체를 가리킴 | $\Theta(N)$ |
| `weight.copy_(torch.normal(...))` | 임시 텐서에서 복사해 갱신 | $\Theta(N)$ |
| `return weight.normal_(0.0, std)` | 원본에 직접 생성하고 같은 객체 반환 | $O(1)$ |

현재 풀이에서 `size=weight.size()`는 모양만 지정한다. 기본 dtype이나 device가 원본과 다르면 복사 과정에 형 변환이나 장치 간 전송이 생길 수 있다. 직접 생성하면 이 비용도 피한다.

## 4. 검증하기

위 함수 정의를 실행한 뒤 아래 코드를 실행한다. `(3, 8)`에서는 같은 시드로 표준편차 `0.5`를 직접 지정한 결과와 비교한다. 분포는 큰 표본에서 따로 확인한다. `fan_in`이 16에서 256으로 16배가 되면 표준편차는 1/4이 되어야 한다.

```python
w = torch.nn.Parameter(torch.empty(3, 8, dtype=torch.float64))
torch.manual_seed(7)
out = kaiming_init(w)
assert out is w and w.requires_grad
torch.manual_seed(7)
expected = torch.empty_like(w).normal_(0.0, 0.5)
torch.testing.assert_close(w, expected)

torch.manual_seed(0)
for fan_in in (16, 256, 512):
    w = torch.empty(256, fan_in)
    kaiming_init(w)  # 반환값을 쓰지 않고 원본을 검사
    target = math.sqrt(2.0 / fan_in)
    assert abs(w.mean().item()) < 0.02
    assert abs(w.std().item() - target) < 0.005
    print(f"{fan_in=} mean={w.mean():.4f} std={w.std():.4f} target={target:.4f}")
```

직접 실행한 결과, 위 검증과 원문 채점 4개가 모두 통과했다. CPU에서 입력 수가 16, 256, 512일 때 표본 표준편차는 각각 `0.3512`, `0.0883`, `0.0626`이었다.

## 5. 영어 라이브 코딩 스크립트

> Can I assume the weights are laid out as output features by input features?  
> I need to update the original tensor and return that same object.  
> Each output uses one row, so I’ll take the second dimension as fan-in.  
> The target variance is two over fan-in. I’ll take the square root because the sampler expects a standard deviation.  
> My first version passed with `copy_`, but I noticed it allocated a temporary tensor. I can sample directly into the weights with `normal_`.  
> I’ll disable gradient tracking just for initialization.  
> I’ll check object identity first. Then I’ll use a large sample to check the mean and standard deviation.

## 6. 영어 꼬리 질문과 답변

**Why does He initialization use a factor of two?**  
For symmetric pre-activations, ReLU removes half the second moment. Doubling the weight variance compensates for that loss.

**Why check `out is w` if the values look correct?**  
A new tensor can have the right distribution while the caller’s tensor is still uninitialized. I check identity and measure the original tensor after the call.

**Can we do better than linear time?**  
Every weight needs a value, so I have to write all N elements. Sampling in place avoids a second pass to copy them.

**Would you use the same fan-in for a convolution?**  
For a standard convolutional kernel, I’d multiply the input channels per group by the kernel area. This task explicitly defines fan-in as the second dimension, so I follow that rule here.

## Complexity & optimization · 영어로 말하기

원소 N개를 직접 초기화하면 시간 O(N), 추가 공간 O(1).

**수식 읽기**　`O(N), O(1)` → “big O of N, big O of one” (빅 오 어브 엔 / 빅 오 어브 원)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I have to write every weight, so linear time is optimal. | 아이 해브 투 라이트 에브리 웨이트 / 소 리니어 타임 이즈 옵티멀 |
| I sample directly into the tensor, so extra space is constant. | 아이 샘플 다이렉틀리 인투 더 텐서 / 소 엑스트라 스페이스 이즈 콘스턴트 |
| That saves a full-size allocation and a copy. | 댓 세이브즈 어 풀 사이즈 앨러케이션 / 앤 어 카피 |

## 7. 면접 직전 20초 복습

- `(out, in)`에서 행 하나의 길이가 `fan_in = weight.size(1)`이다.
- 분산은 $2/I$, `std`는 $\sqrt{2/I}$다.
- `@torch.no_grad()` 아래에서 `return weight.normal_(0.0, std)`. 원본 유지, 시간 $\Theta(N)$, 추가 공간 $O(1)$.

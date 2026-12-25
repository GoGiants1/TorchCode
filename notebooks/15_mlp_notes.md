# 15 · SwiGLU MLP 면접 노트

[15번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/15_mlp.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/mlp.py)

**같은 토큰에서 만든 두 벡터를 같은 위치끼리 곱한다.** `SiLU(gate)`는 각 feature에 곱할 계수이고 `up`은 그 계수가 적용될 값이다. 곱한 뒤에도 feature가 전부 남아 있어야 `down_proj`가 이들을 서로 다른 가중치로 섞을 수 있다.

## 1. 한국어로 먼저 이해하기

면접에서는 “입력의 마지막 축만 변환하나요? 2차원 입력도 지원하나요? bias는 포함하나요?”부터 확인한다.

- 원문은 세 개의 `nn.Linear`와 SiLU를 지정한다. `D = d_model`, `H = d_ff`로 두자. 여기서 H는 중간층 너비다.
- 채점은 `(B, T, D)`와 `(N, D)`를 모두 확인한다. 배치 B와 토큰 위치 T는 유지된다. 각 토큰에 같은 가중치를 독립적으로 적용한다.
- 내 풀이는 `nn.Linear`의 기본값인 `bias=True`를 쓴다. 채점 코드는 bias 유무를 따로 검사하지 않는다.

### 한 토큰을 손으로 계산해 보기

`D=2, H=3`이고 두 projection의 **출력**이 각각 다음과 같다고 하자. 먼저 어느 좌표가 사라지고 어느 좌표의 부호가 바뀔지 예상해 보자.

$$
g=[0,1,-1],\qquad u=[3,2,2],\qquad
\operatorname{SiLU}(z)=z\sigma(z)=\frac{z}{1+e^{-z}}
$$

| 좌표 | gate | SiLU(gate) | up | 원소별 곱 |
|---|---:|---:|---:|---:|
| 1 | 0 | 0 | 3 | 0 |
| 2 | 1 | 0.7311 | 2 | 1.4621 |
| 3 | −1 | −0.2689 | 2 | −0.5379 |

같은 값 2가 들어온 두 좌표도 gate에 따라 결과가 달라진다. 또 SiLU(2)는 약 1.762라서 값을 키울 수도 있다. 따라서 gate를 확률로 해석하면 안 된다.

이제 bias가 0인 `down_proj`의 첫 행이 두 값을 더하고 둘째 행이 두 값을 뺀다고 하자.

$$
W_d=\begin{bmatrix}0&1&1\\0&1&-1\end{bmatrix},\qquad
y=W_d\begin{bmatrix}0\\1.4621\\-0.5379\end{bmatrix}
\approx\begin{bmatrix}0.9242\\2.0000\end{bmatrix}
$$

**왜 내적을 하면 안 될까?** 내적은 곱한 값들을 즉시 더해 0.9242 하나만 남긴다. 첫 출력은 우연히 맞아도 둘째 출력에 필요한 차이를 잃는다. 반면 원소별 곱은 세 좌표를 유지하므로 두 출력이 서로 다른 조합을 선택할 수 있다.

## 2. 수식에서 코드로

한 토큰을 열벡터로 쓰면 다음과 같다.

$$
g=W_gx+b_g,\quad u=W_ux+b_u,\quad
h=\operatorname{SiLU}(g)\odot u,\quad y=W_dh+b_d
$$

PyTorch는 각 토큰을 마지막 축에 놓고 `x @ weight.T + bias`를 계산한다. 그래서 `Linear(D, H)`의 weight shape은 `(H, D)`다.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff)
        self.up_proj = nn.Linear(d_model, d_ff)
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x):
        gate = self.gate_proj(x)   # (..., D) -> (..., H)
        up = self.up_proj(x)       # (..., D) -> (..., H)
        hidden = F.silu(gate) * up  # (..., H)
        return self.down_proj(hidden)  # (..., H) -> (..., D)
```

`...`는 `(B, T)` 또는 `(N,)`이다. 두 분기가 같은 x를 받으므로 서로 독립적으로 계산할 수 있다. 중간에 reshape이나 토큰 축에 대한 합산은 필요 없다.

토큰 수를 `N = B × T`로 두면 세 선형층이 각각 약 `NDH`번의 곱셈과 누산을 수행한다. SiLU와 원소별 곱은 `O(NH)`이므로 전체 시간은 **O(NDH)**다. 파라미터는 **O(DH)**, 입력과 출력을 제외한 중간 활성값은 **O(NH)** 공간을 쓴다.

## 3. 질문 복기와 채점 범위

“SiLU(gate)랑 up_proj랑 element-wise multiplication임?”이라고 확인했던 부분이다. 노트북에 저장된 아래 한 줄은 정확했고 5개 테스트를 모두 통과했다. 2절은 이 코드를 중간값별로 풀어 쓴 버전이다.

```text
return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

| 표현 | 한 토큰에서의 결과 | 의미 |
|---|---|---|
| `F.silu(g) * u` | 길이 H | 각 좌표를 조절한다 |
| `F.silu(g) @ u` | 스칼라 | 두 1차원 벡터의 내적을 구한다 |
| `F.silu(g * u)` | 길이 H | sigmoid의 입력까지 바뀌므로 값이 달라진다 |

마지막 경우에 `g=1, u=2`를 대입하면 정답은 `2σ(1) ≈ 1.4621`인데 SiLU(2)는 약 1.7616이다. shape 검사만으로는 이 차이를 잡을 수 없다. 배치 입력에서 `@`는 마지막 두 축을 행렬로 취급하므로 토큰별 내적과도 다르다.

**왜 Medium일까?** 저장소에는 난이도 표기만 있다. 원문이 수식과 레이어 구성을 모두 제공해서 구현은 짧다. 채점 항목은 weight shape, 3차원 출력 shape, 기준식과의 수치 일치, 2차원 입력, 입력과 모든 파라미터의 gradient 존재 여부다. 아래의 너비 설계와 최적화는 추가 면접 연습이다.

## 4. 검증하기

2절의 클래스를 실행한 뒤 이어서 실행한다. 입력을 `[1, 0]`으로 두면 각 weight의 첫 열만 선택된다. 따라서 1절의 두 벡터를 정확히 재현할 수 있다. 둘째 출력은 반올림 전에도 `2(σ(1) + σ(-1)) = 2`다.

```python
m = SwiGLUMLP(2, 3)
with torch.no_grad():
    m.gate_proj.weight.copy_(torch.tensor([[0., 0.], [1., 0.], [-1., 0.]]))
    m.up_proj.weight.copy_(torch.tensor([[3., 0.], [2., 0.], [2., 0.]]))
    m.down_proj.weight.copy_(torch.tensor([[0., 1., 1.], [0., 1., -1.]]))
    for layer in (m.gate_proj, m.up_proj, m.down_proj):
        layer.bias.zero_()

x = torch.tensor([[1., 0.]])
torch.testing.assert_close(m(x), torch.tensor([[0.9242343, 2.]]))

# 서로 다른 토큰을 한꺼번에 처리해도 각 토큰의 결과가 같아야 한다.
model = SwiGLUMLP(64, 128)
assert sum(p.numel() for p in model.parameters()) == 24896
tokens = torch.randn(2, 8, 64, requires_grad=True)
out = model(tokens)
assert out.shape == (2, 8, 64)
torch.testing.assert_close(out[:, 3], model(tokens[:, 3]))
out.square().mean().backward()
assert tokens.grad is not None
assert all(p.grad is not None for p in model.parameters())
```

## 5. 심화 면접 연습

### 왜 중간층 너비가 약 8D/3일까?

일반 FFN은 `D → 4D → D`로 두 번 투영한다. SwiGLU는 입력에서 값과 계수를 각각 학습하기 위해 입력 투영이 하나 더 있다. 같은 너비 4D를 유지하면 가중치 수가 8D²에서 12D²으로 50% 늘어난다.

| 구조 | bias 제외 가중치 수 | bias 수 |
|---|---:|---:|
| 일반 FFN, 너비 4D | D·4D + 4D·D = 8D² | 4D + D |
| SwiGLU, 너비 H | D·H + D·H + H·D = 3DH | 2H + D |

가중치 수를 맞추면 $3DH=8D^2$이므로 $H=8D/3$이다. 이 값은 비교 기준에서 나온 근사 설계값이다. 문제에서는 전달받은 `d_ff`를 그대로 사용한다.

**노트북에 왜 24,896개가 찍혔을까?** D=64, H=128이면 가중치가 3 × 64 × 128 = 24,576개다. bias 128 + 128 + 64 = 320개를 더하면 저장된 실행 결과와 일치한다.

### gate와 up을 한 번에 계산할 수 있을까?

두 층 모두 같은 x를 받는다. weight를 출력 축으로 쌓고 bias도 같은 순서로 붙이면 `Linear(D, 2H)` 한 번으로 두 결과를 얻는다. 기존 모델과 비교할 때는 같은 가중치를 복사해야 한다. 4절에 이어 다음 코드를 실행해 보자.

```python
packed = nn.Linear(64, 256)
with torch.no_grad():
    gate, up = model.gate_proj, model.up_proj
    packed.weight.copy_(torch.cat([gate.weight, up.weight], dim=0))
    packed.bias.copy_(torch.cat([gate.bias, up.bias], dim=0))
    g, u = packed(tokens).chunk(2, dim=-1)
    torch.testing.assert_close(model.down_proj(F.silu(g) * u), model(tokens))
```

weight의 출력 축은 0이고 활성값의 feature 축은 마지막이다. 파라미터 수와 이론적 곱셈 수는 그대로다. 행렬곱 호출 수가 줄어드는 효과는 실제 장치와 입력 크기에서 측정해야 한다. 제출할 때는 채점기가 두 속성에 직접 접근하므로 분리된 구현을 쓴다.

### gate가 0이면 학습도 멈출까?

한 좌표에서 $h=\operatorname{SiLU}(g)u$라 하자. 곱의 미분을 적용하면

$$
\frac{\partial h}{\partial u}=\operatorname{SiLU}(g),\qquad
\frac{\partial h}{\partial g}=u\,[\sigma(g)+g\sigma(g)(1-\sigma(g))].
$$

1절의 첫 좌표는 g=0, u=3이다. 출력 h는 0이고 u 쪽 미분도 0이지만 g 쪽 미분은 **1.5**다. 따라서 이 좌표로 역전파되는 상위 gradient가 0이 아니면 gate 쪽은 여전히 학습 신호를 받는다. 채점의 `grad is not None`은 모든 원소가 0이 아닌지까지 확인하지 않는다.

## 6. 영어 라이브 코딩 스크립트

> Should I support both a batch of vectors and a batch of sequences? I'll keep the leading dimensions intact and use the default bias here.
>
> I'll project the same input twice. One branch gives me the values, and the other gives me a scale for each feature.
>
> I'll apply SiLU only to the gate. I'll use a star for element-wise multiplication because I need all H features for the final projection.
>
> Now I'll project back to the model dimension. Each token goes through the same three layers independently.
>
> I'll check a small example with a negative gate. I expect one feature to flip sign. I'll also run backward to check that both branches receive gradients.

## 7. 영어 꼬리 질문과 답변

**Why use a separate gate projection?**  
It lets the model learn a value and an input-dependent scale from different linear combinations of the same input.

**Can I swap the two branches?**  
I can swap the operands of the multiplication. Moving SiLU to the other branch changes the function because SiLU is nonlinear.

**Why use SiLU instead of a sigmoid gate?**  
A sigmoid gate scales each value by a factor between zero and one. SiLU multiplies that sigmoid by the gate input, so it can reverse the sign or amplify the value. I'd compare them empirically to determine which works better.

**How would you match the parameter budget of a standard FFN?**  
Ignoring biases, a standard FFN with width four D has eight D squared weights. SwiGLU has three D times H, so I'd choose H close to eight D divided by three.

**Would combining the input projections halve the compute?**  
No. I'd still produce twice as many output features in that one call. It may reduce launch overhead, so I'd benchmark it on the target hardware.

## Complexity & optimization · 영어로 말하기

N = B × T. 시간 O(NDH), 중간 공간 O(NH), 파라미터 O(DH).

**수식 읽기**　`O(NDH)` → “big O of N times D times H” (빅 오 어브 엔 타임즈 디 타임즈 에이치)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Each projection needs about N times D times H multiplications. | 이치 프로젝션 니즈 어바웃 / 엔 타임즈 디 타임즈 에이치 멀티플리케이션즈 |
| I store H hidden values per token in each branch. | 아이 스토어 에이치 히든 밸류즈 / 퍼 토큰 인 이치 브랜치 |
| I’d fuse the activation and the multiplication to save a temporary tensor. | 아이드 퓨즈 디 액티베이션 앤 더 멀티플리케이션 / 투 세이브 어 템퍼레리 텐서 |

## 8. 면접 직전 20초 복습

- 같은 x에서 두 번 `D → H`. **gate에만 SiLU**, 같은 좌표끼리 `*`, 마지막에 `H → D`.
- `⊙`는 H개를 유지한다. 합산은 각 출력이 자기 가중치를 적용한 뒤에 한다.
- SiLU는 음수도 1 초과도 가능하다. shape이 맞아도 활성화 위치를 검증한다.
- 가중치 예산은 `3DH ≈ 8D²`. 실제 풀이의 bias는 `2H + D`개다.

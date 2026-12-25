# 19 · GELU Activation 면접 노트

[19번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/19_gelu.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/gelu.py) · [GELU 원 논문 §2](https://arxiv.org/pdf/1606.08415#page=2)

**한 줄로 풀리는 게 맞다.** 원문은 공식과 사용할 함수까지 준다. 채점 항목은 기준 출력과의 일치, 원점의 출력, shape 보존, 역전파 연결이다. 면접에서 한 걸음 더 나가려면 **왜 CDF를 곱하는지, 그 CDF가 증가하는데 왜 출력은 감소할 수 있는지**를 연결해서 설명해 보자.

## 1. 한국어로 먼저 이해하기

먼저 exact 버전이 필요한지, 입력이 임의 shape의 실수형 텐서인지 확인한다. 원문은 `torch.erf`를 사용하며 `F.gelu`, `nn.GELU`, `torch.nn.functional.gelu`를 풀이에 쓸 수 없다. 직접 backward를 작성하거나 근사식을 구현하는 건 심화 연습이다.

### 왜 CDF를 곱할까?

ReLU는 입력이 0보다 크면 그대로 통과시킨다. 이제 임계값을 표준정규분포에서 뽑는다고 생각하자. 입력 $x$를 고정하고 $Z\sim\mathcal N(0,1)$일 때 출력 $Y$는 임계값을 넘으면 $x$, 아니면 0이다.

$$
\mathbb E[Y\mid x]
= x P(Z < x) + 0 P(Z \ge x)
= x\Phi(x).
$$

$x=-1$이면 약 15.87%의 경우에 $-1$이 통과하고 나머지는 0이다. 평균은 $-0.1587$이다. **실제 GELU는 매번 이 평균을 반환한다.** 학습 중에도 임계값을 샘플링하지 않는다.

| 입력 $x$ | 통과 확률 $\Phi(x)$ | GELU | ReLU |
|---:|---:|---:|---:|
| −2 | 0.0228 | −0.0455 | 0 |
| −1 | 0.1587 | −0.1587 | 0 |
| 0 | 0.5000 | 0 | 0 |
| 1 | 0.8413 | 0.8413 | 1 |
| 2 | 0.9772 | 1.9545 | 2 |

**왜 PDF가 아닐까?** 통과 조건은 $Z<x$이므로 왼쪽 전체의 면적이 필요하다. 한 점의 밀도 $\phi(x)$는 양쪽 꼬리에서 모두 0으로 간다. 이를 곱하면 큰 양수까지 사라진다. CDF는 큰 양수에서 1에 접근하므로 출력이 입력에 가까워진다.

**왜 정규분포일까?** 0을 중심으로 대칭인 임계값을 택하면 0에서 절반이 통과한다. 정규분포는 이런 선택 중 하나다. 입력이 실제로 표준정규분포라면 $\Phi(x)$를 입력의 백분위로도 읽을 수 있다. LayerNorm은 정규분포를 보장하지 않으며, GELU 계산에 입력 분포 가정은 필요 없다.

### torch.erf와 √2는 어디서 나올까?

오차 함수는 가우시안 곡선의 0부터 입력까지 부호 있는 면적을 정규화한다.

$$
\operatorname{erf}(u)=\frac{2}{\sqrt\pi}\int_0^u e^{-t^2}\,dt.
$$

표준정규분포의 왼쪽 절반은 이미 $1/2$이다. 나머지 적분에 $t=z/\sqrt 2$를 대입하면 지수가 $-t^2$이 되고 $dz=\sqrt 2\,dt$가 된다.

$$
\Phi(x)=\frac12+\int_0^x\frac{e^{-z^2/2}}{\sqrt{2\pi}}\,dz
=\frac12+\frac1{\sqrt\pi}\int_0^{x/\sqrt2}e^{-t^2}\,dt
=\frac{1+\operatorname{erf}(x/\sqrt2)}2.
$$

예를 들어 $\operatorname{erf}(1/\sqrt2)\approx0.6827$이므로 $\Phi(1)\approx(1+0.6827)/2=0.84135$다.

## 2. 수식에서 코드로

현재 노트북 풀이 그대로다. 아래 Python 블록은 위에서부터 순서대로 실행한다.

```python
import math
import torch

def my_gelu(x: torch.Tensor):
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
```

Transformer MLP에서 입력이 `(B, T, 4D)`라면 배치, 토큰, 확장된 채널 각각의 값에 같은 함수를 적용한다. 나눗셈 → erf → CDF → 곱셈 내내 `(B, T, 4D)`다. 축을 따라 합치거나 확률의 합을 1로 맞추지 않는다.

원소 수 $N$에 대해 시간은 $O(N)$이다. eager 실행에서 중간 텐서에 $O(N)$의 추가 공간이 든다. 학습 파라미터는 없다.

## 3. 풀이 복기와 심화 backward

저장된 실행 결과에서 예제 5개가 기준값과 일치했고 채점도 4/4였다. 수정할 구현 실수는 없었다. 대화에서 나온 질문은 **공식을 옮긴 뒤 무엇을 더 설명할 수 있느냐**였다. 특히 채점의 Gradient flow는 `x.grad`의 존재와 shape만 확인한다.

### 게이트가 0.5면 기울기도 0.5일까?

원점에서는 맞는다. 일반적으로는 입력이 변하면 통과 비율도 변한다. 곱의 미분법으로 두 효과를 더한다.

$$
\phi(x)=\Phi'(x)=\frac{e^{-x^2/2}}{\sqrt{2\pi}},\qquad
f'(x)=\underbrace{\Phi(x)}_{\text{input term}}+
\underbrace{x\phi(x)}_{\text{gate term}}.
$$

- $x=0$이면 출력은 0이고 기울기는 $0.5+0=0.5$다.
- $x=-1$이면 $0.1587-0.2420=-0.0833$이다. 입력이 커지며 음수가 더 많이 통과해 출력이 오히려 작아진다. 위 표에서도 −2에서 −1로 갈 때 출력이 감소한다.
- $x=1$이면 $0.8413+0.2420=1.0833$이다. 통과 확률은 1 이하라도 기울기는 1을 넘을 수 있다.

**최솟값은 어디일까?** $f'(x)=0$을 수치적으로 풀면 $x\approx-0.7518$에서 $f(x)\approx-0.1700$이다. $\phi'(x)=-x\phi(x)$이므로 $f''(x)=(2-x^2)\phi(x)$다. 따라서 $f'$는 음의 무한대에서 0에 가까운 값으로 시작해 $-\sqrt2$까지 감소하고, 이후 0까지 증가하면서 한 번만 부호가 바뀐다. 양수에서는 두 항 모두 양수다.

### 직접 backward를 쓴다면?

각 출력은 같은 위치의 입력에만 의존하므로 야코비안은 대각행렬이다. 행렬을 만들 필요 없이 상류 기울기 $g_i=\partial L/\partial y_i$에 각 위치의 도함수를 곱한다.

```python
def gelu_backward(x, grad_out):
    cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    pdf = torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)
    return grad_out * (cdf + x * pdf)  # 모두 x와 같은 shape
```

입력 $x$를 저장해 두면 backward에서 CDF와 PDF를 다시 계산할 수 있다. 출력만 저장하면 비단조 구간 때문에 원래 입력을 유일하게 복원할 수 없다. 시간과 중간 텐서 공간은 각각 $O(N)$이다.

## 4. 검증하기

**먼저 예상한다.** $\Phi(-x)=1-\Phi(x)$이므로 $f(x)-f(-x)=x$다. 예를 들어 $0.8413-(-0.1587)=1$이다. 이 대칭성만으로는 ReLU도 통과하므로 음수의 실제 값도 확인한다.

```python
import torch.nn.functional as F

x = torch.tensor([-2., -1., 0., 1., 2.], dtype=torch.float64)
expected = x.new_tensor([-0.0455, -0.1587, 0., 0.8413, 1.9545])
torch.testing.assert_close(my_gelu(x), expected, atol=5e-5, rtol=0)
torch.testing.assert_close(my_gelu(x) - my_gelu(-x), x)
torch.testing.assert_close(my_gelu(x), F.gelu(x))
```

**상류 기울기를 바꾼다.** 출력의 합만 미분하면 모든 위치에 1이 들어와 `grad_out`을 빠뜨려도 모른다. 아래에서는 원점에 3을 넣으므로 입력 기울기가 1.5여야 한다.

```python
x = torch.tensor([[-1., 0., 1.]], dtype=torch.float64, requires_grad=True)
g = x.new_tensor([[2., 3., -1.]])
ref, = torch.autograd.grad(F.gelu(x), x, grad_outputs=g)
dx = gelu_backward(x, g)
torch.testing.assert_close(dx, ref)
torch.testing.assert_close(dx[0, 1], x.new_tensor(1.5))
assert torch.autograd.gradcheck(my_gelu, (x,))
```

`gradcheck`는 forward 식을 Autograd로 미분한 값과 유한차분을 비교한다. 직접 쓴 `gelu_backward`는 그 위의 `assert_close`로 별도 검증한다.

### 심화 실험 — tanh 근사도 채점을 통과할까?

채점 힌트에는 근사식도 있지만 원문은 exact를 요구한다. $x=2$에서 exact는 약 1.95450, 근사는 약 1.95460이다. 이를 포함한 구간에서 차이를 재 보자.

```python
def gelu_tanh(x):
    u = math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)
    return 0.5 * x * (1 + torch.tanh(u))

grid = torch.linspace(-5, 5, 10001, dtype=torch.float64)
torch.testing.assert_close(gelu_tanh(grid), F.gelu(grid, approximate="tanh"))
error = (gelu_tanh(grid) - my_gelu(grid)).abs()
print(error.max().item(), grid[error.argmax()].abs().item())
```

최대 절대오차는 이 격자에서 약 $4.73\times10^{-4}$이고 $|x|\approx2.7$ 근처다. 이 정도면 채점의 `atol=1e-4`와 기본 상대 허용오차를 합쳐도 벗어날 수 있다. 속도는 대상 장치와 커널에서 측정한다.

**실행 결과** — PyTorch 2.16.0 CPU에서 위 예제와 직접 작성한 backward 비교, `gradcheck`가 모두 통과했다. 같은 채점 코드로 exact는 4/4, tanh 근사는 3/4였다. 근사식은 `Matches F.gelu`에서만 실패했다.

## 5. 영어 라이브 코딩 스크립트

> Do you want the exact version using erf? Can I assume a floating-point tensor of any shape?
>
> I’ll treat each value independently. For a fixed input x, the probability of clearing a standard normal threshold is Phi of x. Multiplying x by that probability gives the expected output.
>
> I’ll divide x by the square root of two, apply erf, then shift and scale the result to get the CDF. Finally, I’ll multiply by the original input.
>
> I expect about negative 0.159 at negative one, zero at zero, and about 0.841 at one. I’ll compare those values with the reference.
>
> For backward, I’ll apply the product rule because the gate also depends on x. I’ll test with a nonuniform upstream gradient so I can catch a missing chain-rule factor.

## 6. 영어 꼬리 질문과 답변

**Why use a CDF? Could you use a PDF instead?**  
The gate represents the probability that a random threshold falls below x. A CDF gives exactly that probability. A Gaussian density would suppress even large positive inputs.

**Does GELU assume normally distributed activations? Does LayerNorm guarantee that?**  
No. The Gaussian describes the threshold in this interpretation. LayerNorm controls the mean and variance before its affine transform, but it does not determine the distribution’s shape.

**Is this like dropout?**  
The random gate is a way to derive the formula. GELU evaluates the expectation in both training and inference. Standard dropout samples a mask during training with a fixed keep probability and rescales the retained values.

**How do ReLU, GELU and SiLU differ?**  
ReLU uses a hard sign gate. GELU uses the standard normal CDF, and SiLU uses the logistic sigmoid. Both smooth gates retain some negative input. The Gaussian gate approaches zero and one faster in the tails.

**Why might you choose GELU in a Transformer MLP?**  
It gives a smooth transition around zero and lets small negative inputs affect the next projection. ReLU gives zero gradient throughout the negative half-line. GELU can still have tiny gradients far to the left. I’d compare validation quality and throughput under the same training setup.

**Is GELU monotone? Can its slope exceed one?**  
The gate increases, but the product can decrease. The derivative is the CDF plus x times the density. It’s about −0.083 at −1 and 1.083 at 1. The output reaches its minimum near −0.752.

**What if I detach the CDF before multiplying?**  
The forward values stay the same. Autograd still sees the direct path through x, so a gradient exists, but it loses the x times PDF term. At −1, even the sign is wrong.

**How would you differentiate the tanh approximation?**  
I’d differentiate the approximation used in the forward pass. With $a=\sqrt{2/\pi}$, $b=0.044715$ and $u=a(x+bx^3)$, the derivative is
$$
\tfrac12(1+\tanh u)+\tfrac{x}{2}(1-\tanh^2 u)\,a(1+3bx^2).
$$

**Does “exact” mean free of floating-point error?**  
No. For a large negative input, erf can round to −1, so adding 1 loses the small tail probability. The equivalent expression $\Phi(x)=\tfrac12\operatorname{erfc}(-x/\sqrt2)$ avoids that subtraction. I’d check the target dtype against a higher-precision reference.

## Complexity & optimization · 영어로 말하기

시간 O(N), eager 실행의 중간 공간 O(N).

**수식 읽기**　`O(N)` → “big O of N” (빅 오 어브 엔)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I do a fixed amount of work per element, so time is linear. | 아이 두 어 픽스트 어마운트 어브 워크 퍼 엘러먼트 / 소 타임 이즈 리니어 |
| The intermediate tensors are as large as the input. | 디 인터미디엇 텐서즈 / 아 애즈 라지 애즈 디 인풋 |
| I’d fuse the operations into one kernel to reduce memory traffic. | 아이드 퓨즈 디 오퍼레이션즈 / 인투 원 커널 / 투 리듀스 메머리 트래픽 |

## 7. 면접 직전 20초 복습

- **Forward** — $x\Phi(x)=0.5x(1+\operatorname{erf}(x/\sqrt2))$. 임계값을 넘을 확률을 곱한다.
- **Shape** — 원소별 연산이라 모든 축이 유지된다. 시간 $O(N)$.
- **Backward** — $g\odot(\Phi(x)+x\phi(x))$. 게이트도 미분하고 상류 기울기를 곱한다.
- **검산** — $f(0)=0$, $f'(0)=0.5$, $f'(-1)<0$. 근사식과 exact를 구분한다.

# 01 · ReLU 면접 노트

[01번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/01_relu.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/relu.py)

**출력이 모두 같아도 역전파는 다를 수 있다.** `torch.maximum(0, x)`와 `torch.relu(x)`는 유한한 입력에서 같은 값을 낸다. 차이는 x가 정확히 0일 때의 기울기에서만 난다. 그래서 출력과 **경계점의 기울기**를 둘 다 확인한다.

## 1. 한국어로 먼저 이해하기

면접에서는 “입력 shape은 아무거나 되나요? PyTorch의 ReLU와 역전파까지 같아야 하나요?”를 먼저 확인한다. 원문은 `torch.relu`, `F.relu`, `torch.clamp`와 내장 활성화 함수를 금지하고 autograd 지원을 요구한다.

ReLU는 원소마다 따로 계산한다. 각 출력은 같은 위치의 입력에만 의존하고 shape은 그대로다.

$$
\mathrm{ReLU}(x)=\max(0,x)
$$

작은 예제로 출력과 기울기를 함께 적어 보자.

| 입력 x | 출력 | `torch.relu`의 기울기 | `torch.maximum(0, x)`의 기울기 |
|---:|---:|---:|---:|
| −1 | 0 | 0 | 0 |
| **0** | 0 | **0** | **0.5** |
| 1 | 1 | 1 | 1 |

### 왜 0에서만 다를까?

0의 왼쪽은 기울기 0, 오른쪽은 기울기 1이다. 꺾이는 점에서는 미분이 정의되지 않고, 0과 1 사이의 어떤 값도 subgradient로 쓸 수 있다. 라이브러리가 그중 하나를 고른다.

- `torch.relu`는 0을 쓴다.
- `torch.maximum(a, b)`는 두 입력이 같으면 들어온 기울기를 **절반씩** 나눈다. x = 0이면 0과 x가 비기므로 x가 0.5를 받는다.

## 2. 수식에서 코드로

```python
import torch

def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, torch.zeros_like(x))
```

- `x > 0`은 x와 같은 shape의 bool 마스크다. `torch.where`는 True인 칸에서 x, False인 칸에서 0을 고른다.
- **부등호가 `>`인 이유** — x = 0이면 상수 0을 고르므로 그 위치에서 x로 기울기가 흐르지 않는다. `>=`로 바꾸면 출력은 같지만 0에서 기울기가 1이 된다.
- `zeros_like`는 x의 shape, dtype, device를 그대로 따른다.

원소 수를 $N$이라 하면 시간은 $O(N)$이다. 출력과 0 텐서가 각각 N칸이라 추가 공간도 $O(N)$이다.

## 3. 실제 실수 복기 · 출력은 맞는데 Gradient check 실패

노트북에 주석으로 남아 있는 첫 풀이다.

```text
zero_v = torch.zeros_like(x)
return torch.maximum(zero_v, x)      # gradient check 실패
```

이 코드를 채점하면 출력 테스트 두 개와 성능 테스트는 통과하고 하나만 실패한다.

```text
AssertionError: grad at x=0 should be 0 or 1, got 0.5
```

원인을 찾는 순서는 이렇다. 출력은 전부 맞으니 역전파를 본다. −1, 1, 2에서는 기울기가 맞으니 0만 본다. 0에서는 두 인자가 비긴다. **비길 때 상수를 고르도록** `x > 0`으로 직접 정하면 해결된다.

### 노트북에 쓰다 만 주석 마저 정리하기

> torch.maximum 의 경우엔 torch.autograd.gradcheck은 중앙 차분으로 수치…

`gradcheck`는 입력을 양쪽으로 조금씩 움직여 기울기를 잰다. 0에서는 꺾인 점의 양쪽을 하나씩 밟는다.

$$
\frac{\mathrm{ReLU}(h)-\mathrm{ReLU}(-h)}{2h}=\frac{h-0}{2h}=0.5
$$

그래서 x = 0에서 `gradcheck`는 기울기가 0.5인 `torch.maximum`을 **통과**시키고, 기울기가 0인 `torch.relu`를 **거부**한다. 둘 중 하나가 고장 난 게 아니다. 미분할 수 없는 점에 쓸 도구가 아닐 뿐이다. 0에서는 `torch.relu`와 직접 비교하고, `gradcheck`는 0에서 떨어진 입력에만 쓴다.

## 4. 검증하기

예상값부터 말한다. 입력 `[-1, 0, 1]`에서 출력은 `[0, 0, 1]`, 기울기도 `[0, 0, 1]`이어야 한다. ReLU는 출력마다 같은 위치의 입력 하나에만 의존하므로 `y.sum()`을 미분하면 위치별 기울기가 그대로 나온다.

```python
x = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)

y = relu(x)
ref = torch.relu(x)
torch.testing.assert_close(y, ref)

grad, = torch.autograd.grad(y.sum(), x)
ref_grad, = torch.autograd.grad(ref.sum(), x)
torch.testing.assert_close(grad, ref_grad)
print(grad)  # tensor([0., 0., 1.])
```

첫 풀이와 `gradcheck`의 동작도 확인해 본다.

```python
def relu_max(x):
    return torch.maximum(torch.zeros_like(x), x)

y = relu_max(x)
torch.testing.assert_close(y, ref)                       # 출력은 같다
grad, = torch.autograd.grad(y.sum(), x)
assert grad.tolist() == [0.0, 0.5, 1.0]                  # 0에서만 다르다

zero = torch.zeros(1, dtype=torch.float64, requires_grad=True)
check = torch.autograd.gradcheck
assert check(relu_max, (zero,), raise_exception=False)
assert not check(torch.relu, (zero,), raise_exception=False)

away = torch.tensor([-1.0, 1.0], dtype=torch.float64, requires_grad=True)
assert check(relu, (away,))                              # 0에서 떨어지면 통과
```

위 코드와 채점 4개(기본값, 2-D, 기울기, 성능)를 모두 통과했다. 채점은 0에서 기울기 0과 1을 둘 다 허용하므로 `x >= 0`도 통과한다. PyTorch와 같은지는 위의 직접 비교로 확인해야 한다.

`y.sum()`을 쓰는 방법은 softmax에는 통하지 않는다. 출력의 합이 항상 1이라 기울기가 0이 된다. [02번 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/02_softmax_notes.md)의 가중합을 쓴다.

## 5. 영어 라이브 코딩 스크립트

**Start with the behavior you want.**

> ReLU returns x when x is positive and zero otherwise. I also want to match PyTorch’s backward behavior, which gives a zero gradient at x equals zero.

**While coding**

> My first idea is `torch.maximum` of zero and x. The outputs are right, so let me check the gradients too.

> At zero I get a half. The two inputs tie there, so `torch.maximum` splits the incoming gradient between them.

> I’ll use `torch.where` with a strict greater-than instead. At zero it selects the constant branch, so no gradient flows back to x at that position.

**Verify the boundary case.**

> Summing the outputs gives each position an incoming gradient of one. I expect zero, zero, one, and I’ll compare it directly with `torch.relu`.

> I’m using a direct comparison at zero because a central difference would straddle the kink and give a half.

## 6. 영어 꼬리 질문과 답변

**Two versions return the same outputs. Why would they train differently?**  
Backpropagation uses the gradient each operation defines, and that can differ at boundary points. Here the only difference is at exactly zero, where one version passes back half the gradient and the other passes back nothing.

**What is the derivative of ReLU at zero?**  
It isn’t defined there. Any slope between zero and one is a valid subgradient. PyTorch uses zero, so I match that.

**Does an input of exactly zero ever happen in practice?**  
With random weights it’s rare. It does happen when both the weights and the bias start at zero, or when a padded row of zeros goes through a layer with zero bias.

**Could you use gradcheck here?**  
Away from zero, yes. At zero, gradcheck measures one step to each side and gets a half, so it would reject `torch.relu` itself. I compare with the reference at that point.

**What does your version do with NaN?**  
NaN greater than zero is false, so I return zero, while `torch.relu` returns NaN. If I need to keep NaN visible, I can flip the test to `torch.where(x <= 0, torch.zeros_like(x), x)`. The gradient at zero is still zero.

## Complexity & optimization · 영어로 말하기

원소 N개: 시간 O(N), 추가 공간 O(N).

**수식 읽기**　`O(N)` → “big O of N” (빅 오 어브 엔)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I touch each element once, so time is linear. | 아이 터치 이치 엘러먼트 원스 / 소 타임 이즈 리니얼 |
| The output and the zeros tensor each take linear space. | 디 아웃풋 앤 더 지로우즈 텐서 / 이치 테이크 리니얼 스페이스 |
| I could pass a scalar zero to avoid that extra tensor. | 아이 쿠드 패스 어 스케일러 지로우 / 투 어보이드 댓 엑스트라 텐서 |

## 7. 면접 직전 20초 복습

- `torch.where(x > 0, x, torch.zeros_like(x))`. shape 유지, 시간 $O(N)$.
- 부등호는 `>`. 0에서 상수를 골라 기울기가 0이 된다.
- `torch.maximum`은 비길 때 절반씩 나눠 0에서 0.5가 나온다.
- 검증 입력은 `[-1, 0, 1]`, 기대 기울기는 `[0, 0, 1]`. **출력과 경계점의 역전파를 둘 다 본다.**

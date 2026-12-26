# 03 · Simple Linear Layer 면접 노트

[03번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/03_linear.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/linear.py)

**가중치의 한 행이 출력 뉴런 하나다. 스케일링을 먼저 끝내고, 그 결과에 `requires_grad_()`를 호출한다.** 순서를 바꾸면 저장한 weight가 계산 결과(non-leaf)가 되어 `weight.grad`가 `None`으로 남는다.

## 1. 한국어로 먼저 이해하기

면접에서는 “weight shape은 `(out_features, in_features)`인가요? 초기화 규칙이 정해져 있나요? `nn.Module`로 만들어야 하나요?”를 확인한다. 원문은 `randn * (1/√in_features)`로 초기화한 weight, 0으로 초기화한 bias, 둘 다 `requires_grad=True`를 요구한다. `torch.nn.Linear`는 쓸 수 없고, 일반 클래스로 작성한다.

$$
y = xW^\top + b
$$

| 텐서 | Shape | 의미 |
|---|---|---|
| `x` | `(batch_size, in_features)` | 한 행이 입력 샘플 하나 |
| `weight` | `(out_features, in_features)` | 한 행이 출력 뉴런 하나의 가중치 |
| `bias` | `(out_features,)` | 출력 뉴런마다 하나씩 |
| `y` | `(batch_size, out_features)` | 한 행이 샘플 하나의 출력 |

입력 특성 2개, 출력 3개인 예제를 손으로 풀어 보자. x = `[1, 2]`, bias = `[0, 10, 1]`이다.

| 출력 j | `weight[j]` | 내적 + bias | 결과 |
|---:|---|---|---:|
| 0 | `[1, 0]` | 1·1 + 2·0 + 0 | 1 |
| 1 | `[0, 1]` | 1·0 + 2·1 + 10 | 12 |
| 2 | `[3, −1]` | 1·3 + 2·(−1) + 1 | 2 |

- **왜 `weight.T`를 쓰나?** `weight[j]`는 j번째 출력을 만드는 가중치 벡터다. 입력 샘플이 x의 행에 있으므로 `x @ weight.T`로 곱하면 모든 샘플과 모든 출력 뉴런의 내적을 한 번에 계산한다. `(B, I) @ (I, O) → (B, O)`다.
- **`@`와 내적은 어떤 관계인가?** `@`는 행렬곱이고 결과의 원소 하나가 내적 하나다. `y[b, j] = (x[b] * weight[j]).sum() + bias[j]`로 볼 수 있다. `torch.dot`은 1차원 벡터 두 개에만 쓴다. 여기서는 `@`나 `torch.matmul`을 쓴다.
- **왜 bias에 배치 차원이 없나?** 모든 샘플이 같은 bias를 공유한다. `(B, O)`에 `(O,)`를 더하면 각 행에 같은 벡터가 더해진다.

### 왜 √in_features로 나눌까?

출력 하나는 입력 I개의 곱을 더한 값이다. 입력과 가중치가 서로 독립이고 평균 0, 분산 1이면 합의 분산은 I, 표준편차는 $\sqrt I$다. 가중치를 $\sqrt I$로 나누면 출력의 표준편차가 다시 1 근처가 된다. 입력이 512개일 때 스케일링이 없으면 출력의 표준편차는 $\sqrt{512}\approx22.6$이다. ReLU까지 고려해 분산에 2를 곱하는 초기화는 [20번 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/20_weight_init_notes.md)에서 다룬다.

## 2. 수식에서 코드로

```python
import math
import torch

class SimpleLinear:
    def __init__(self, in_features: int, out_features: int):
        self.weight = torch.randn(out_features, in_features) / math.sqrt(in_features)
        self.weight.requires_grad_()                          # 스케일링이 끝난 뒤
        self.bias = torch.zeros(out_features, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T + self.bias   # (B, I) @ (I, O) + (O,) -> (B, O)
```

출력 B·O개마다 곱셈이 I번이라 forward 시간은 $O(BIO)$다. 출력은 $O(BO)$, 파라미터는 $IO+O$개다. `weight.T`는 데이터를 복사하지 않는 view다.

**이 과제에 `nn.Parameter`가 필요한가?** 일반 클래스에서는 `requires_grad_()`로 요구사항을 충족한다. 실제 `nn.Module`을 만든다면 `nn.Parameter`로 감싸야 `model.parameters()`에 자동으로 등록된다.

## 3. 실제 실수 복기 · 왜 `weight.grad`가 `None`이었나?

문제가 된 초기화는 추적을 켠 뒤 스케일을 곱하는 형태였다. 노트북에는 고친 코드만 남아 있어서, 당시 정리해 둔 설명을 바탕으로 다시 적는다.

```text
# 이전: 추적을 켠 뒤 곱한다
self.weight = torch.randn(out_features, in_features, requires_grad=True) * (1 / math.sqrt(in_features))

# 수정: 곱셈을 끝낸 뒤 추적을 켠다
self.weight = torch.randn(out_features, in_features) / math.sqrt(in_features)
self.weight.requires_grad_()
```

이전 코드에서는 `torch.randn`이 만든 텐서가 leaf다. autograd는 그 뒤의 곱셈을 기록하고, `self.weight`에는 **곱셈의 결과인 non-leaf 텐서**가 들어간다. PyTorch는 기본적으로 leaf에만 `.grad`를 채운다. 기울기는 이름을 잃어버린 원래 텐서에 쌓인다.

뒤에 `.requires_grad_()`를 다시 붙여도 이미 기록된 곱셈은 그대로라 해결되지 않는다.

| 확인 항목 | 이전 코드 | 수정 코드 |
|---|---|---|
| `weight.shape` | `(4, 8)` | `(4, 8)` |
| `weight.requires_grad` | `True` | `True` |
| `weight.is_leaf` | **`False`** | `True` |
| `weight.grad_fn` | `MulBackward0` | `None` |
| `backward()` 후 `weight.grad` | **`None`** | 텐서 |

shape과 `requires_grad`만 보면 둘을 구분할 수 없다. 이전 코드를 채점하면 앞의 두 테스트는 통과하고 `Gradient flow`에서 `weight.grad is None`으로 실패한다. **`is_leaf`나 `grad_fn`을 찍어 보면 바로 드러난다.**

## 4. 검증하기

예상값부터 정한다. 1절의 손계산에서 출력은 `[1, 12, 2]`다. `y.sum()`을 미분하면 `weight.grad`의 모든 행은 x의 열별 합이고, `bias.grad`는 배치 크기다. x가 `[[1, 2], [3, 4]]`이면 각각 `[4, 6]`과 2가 되어야 한다.

```python
layer = SimpleLinear(2, 3)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [3., -1.]]))
    layer.bias.copy_(torch.tensor([0., 10., 1.]))

x = torch.tensor([[1., 2.], [3., 4.]])
y = layer.forward(x)
torch.testing.assert_close(y[0], torch.tensor([1., 12., 2.]))
torch.testing.assert_close(y, torch.nn.functional.linear(x, layer.weight, layer.bias))

y.sum().backward()
torch.testing.assert_close(layer.weight.grad, torch.tensor([[4., 6.]] * 3))
torch.testing.assert_close(layer.bias.grad, torch.full((3,), 2.0))
```

shape과 leaf 여부, 초기화 크기도 확인한다.

```python
layer = SimpleLinear(8, 4)
assert layer.weight.shape == (4, 8) and layer.bias.shape == (4,)
assert layer.weight.is_leaf and layer.weight.requires_grad
assert layer.forward(torch.randn(2, 8)).shape == (2, 4)

torch.manual_seed(0)
out = SimpleLinear(512, 1024).forward(torch.randn(256, 512))
assert 0.9 < out.std().item() < 1.1          # 스케일링이 없으면 약 22.6
```

위 코드와 채점 3개(shape, forward, gradient 연결)를 모두 통과했다. 채점은 초기화한 값을 읽지 않고, 기울기는 존재하는지만 본다. 초기화 크기와 기울기 값은 위처럼 직접 확인해야 한다.

## 5. 영어 라이브 코딩 스크립트

**문제 이해와 shape 설명**

> I’ll implement a linear layer from scratch. For a batch of inputs, the output should have one row per sample and one column per output feature.

> I’ll store the weight as out features by in features. Each row contains the weights for one output neuron. The bias is a one-dimensional tensor with one value per output feature.

**초기화를 구현하면서**

> I’ll initialize the weight from a standard normal distribution and scale it by one over the square root of in features, as specified. I’ll initialize the bias to zeros.

> I’ll enable gradient tracking on the weight after scaling it. That makes the stored weight a leaf tensor, so its `.grad` gets populated when I call `backward()`.

**forward 설명**

> The input has shape batch size by in features, and the transposed weight has shape in features by out features. Multiplying them gives me batch size by out features.

> Each entry is the dot product of one input sample and one row of the original weight matrix. Adding the bias broadcasts the same bias vector across all samples.

**검증하면서**

> I’ll try a batch of two samples with eight input features and four output features. I expect the weight to have shape four by eight, the bias to have shape four, and the output to have shape two by four.

> Then I’ll sum the outputs to get a scalar and call `backward()`. I’ll check that both the weight and the bias have gradients.

**`weight.grad`가 `None`인 것을 발견했을 때**

> The shapes are right, but the weight’s gradient is None. Let me check `is_leaf`. It’s False.

> I enabled tracking before scaling, so the weight I stored is the result of a tracked multiplication. I’ll scale first and turn on tracking afterward.

## 6. 영어 꼬리 질문과 답변

**Why is `weight.grad` None if you enable tracking before scaling?**  
The stored weight is then the result of a tracked multiplication. It’s a non-leaf tensor, so PyTorch doesn’t populate its `.grad` by default. By scaling first and enabling gradient tracking afterward, I make the stored weight itself a leaf tensor.

**Would `retain_grad()` fix it?**  
It would fill in the gradient, but the weight would still depend on the multiplication from the constructor. A second backward pass would try to go through that same graph again and fail. I’d rather make the weight a leaf.

**Why divide by the square root of in features?**  
Each output sums one product per input feature. For independent, zero-mean, unit-variance terms, the standard deviation of that sum grows like the square root of the count. Dividing by it keeps the output scale close to the input scale.

**If you forget the transpose, do you always get an error?**  
No. If in features and out features are equal, the shapes still match and the numbers are wrong. That’s why I test with different sizes.

**How would you write this as a real module?**  
I’d subclass `nn.Module` and wrap the scaled tensor in `nn.Parameter`. A parameter created that way is a leaf, and the module returns it from `parameters()`.

## Complexity & optimization · 영어로 말하기

배치 B, 입력 I, 출력 O: 시간 O(BIO), 출력 O(BO), 파라미터 IO + O개.

**수식 읽기**　`O(BIO)` → “big O of B times I times O” (빅 오 어브 비 타임즈 아이 타임즈 오)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Each output is a dot product over the input features. | 이치 아웃풋 이즈 어 닷 프러덕트 / 오버 디 인풋 피처즈 |
| So the time is batch size times inputs times outputs. | 소 더 타임 이즈 / 배치 사이즈 타임즈 인풋츠 타임즈 아웃풋츠 |
| The transpose is a view, so it doesn’t copy the weights. | 더 트랜스포즈 이즈 어 뷰 / 소 잇 더즌트 카피 더 웨이츠 |

## 7. 면접 직전 20초 복습

- weight `(out, in)`, bias `(out,)`. `x @ weight.T + bias` → `(B, in) @ (in, out)` → `(B, out)`.
- **스케일링 → `requires_grad_()` 순서.** 반대로 하면 non-leaf라 `.grad`가 `None`이다.
- 의심되면 `weight.is_leaf`와 `weight.grad_fn`을 찍는다.
- `y.sum()`을 미분하면 `weight.grad`의 모든 행은 x의 열별 합, `bias.grad`는 배치 크기다.

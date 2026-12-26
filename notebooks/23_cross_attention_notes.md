# 23 · Multi-Head Cross-Attention 면접 노트

[23번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/23_cross_attention.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/cross_attention.py)

**Query 하나를 고정하면 Key마다 점수 하나가 남는다.** Softmax는 그 점수 10개를 가중치 10개로 바꾼다. 그다음에야 Value 벡터 10개를 가중합해서 출력 벡터 하나를 만든다.

## 1. 한국어로 먼저 이해하기

면접에서는 Q와 K/V의 출처, 두 시퀀스의 길이, 마스크 유무부터 확인한다. 이 문제에서 디코더의 각 위치는 인코더의 **모든** 위치를 볼 수 있다. causal mask는 적용하지 않는다. 모델 차원 `D`는 헤드 수 `H`로 나누어떨어진다고 가정한다.

| 텐서 | 일반 shape | 노트북 Debug 예제 |
|---|---|---|
| 디코더 입력 `x_q` | `(B, L_q, D)` | `(2, 6, 64)` |
| 인코더 입력 `x_kv` | `(B, L_kv, D)` | `(2, 10, 64)` |
| 출력 | `(B, L_q, D)` | `(2, 6, 64)` |

### 손계산으로 보는 Query 하나의 출력

한 헤드에서 `d_k = 1`이고 Query가 `[1]`, Key 두 개가 `[0]`, `[ln 3]`이라고 하자. 각 Key에 대응하는 Value는 `[2]`, `[6]`이다.

1. Query와 각 Key를 내적하고 $\sqrt{1}$로 나누면 점수는 $[0, \ln 3]$이다.
2. 지수함수를 적용하면 $[1, 3]$이다. 합 4로 각각 나누면 가중치는 $[1/4, 3/4]$이다.
3. 출력은 $[2 \times 1/4 + 6 \times 3/4] = [5]$이다.

Query를 하나 더 추가하고 값을 `[0]`으로 두면 두 점수가 모두 0이다. 가중치는 반반이므로 두 번째 출력은 `[4]`다. **같은 K와 V를 읽어도 Query마다 가중치가 다르다.**

## 2. 수식에서 코드로

배치와 헤드를 하나씩 고정하고 Query 위치를 $i$, 인코더 위치를 $j$라고 쓰자.

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}},\qquad
a_{ij}=\frac{\exp(s_{ij})}{\sum_{t=1}^{L_{kv}}\exp(s_{it})},\qquad
o_i=\sum_{j=1}^{L_{kv}}a_{ij}v_j
$$

가중치 $a_{ij}$에는 여전히 $j$가 남아 있다. 출력 $o_i$에서만 $j$가 사라진다. 어떤 Value에 어떤 가중치를 곱할지 생각하면 두 연산의 차이가 보인다.

### 4차원에서 `dim`을 정하는 방법

`scores.shape == (2, 4, 6, 10)`에서 정수 인덱스를 하나씩 넣어 보자. 인덱스는 0부터 센다.

| 표현 | 남는 shape | 의미 |
|---|---|---|
| `scores[0]` | `(4, 6, 10)` | 첫 배치 |
| `scores[0, 1]` | `(6, 10)` | 그중 두 번째 헤드 |
| `scores[0, 1, 2, :]` | `(10,)` | 세 번째 Query가 본 Key별 점수 |
| `scores[0, 1, 2, 3]` | `()` | 그중 네 번째 Key의 점수 하나 |

단일 축 Softmax에서는 **같이 비교할 원소가 있는 자리에 `:`을 쓰고 나머지를 고정한다.** 고정한 인덱스의 조합이 바뀔 때마다 별도의 벡터가 생긴다.

| 축 | 벡터 하나 | 길이 × 벡터 개수 | 합이 1이 되는 방향 |
|---|---|---|---|
| `dim=-1` | `scores[b, h, i, :]` | 10 × 48 | Query마다 Key 전체 |
| `dim=-2` | `scores[b, h, :, j]` | 6 × 80 | Key마다 Query 전체 |

첫 줄에서 벡터 개수는 $2 \times 4 \times 6 = 48$이다. 한 벡터만 꺼내면 축이 하나라서 원래의 3번 축이 0번 축이 된다. 그래서 아래 두 결과가 같다.

```python
import torch

scores = torch.randn(2, 4, 6, 10)
weights = torch.softmax(scores, dim=-1)
row = scores[0, 1, 2, :]
torch.testing.assert_close(weights[0, 1, 2, :], torch.softmax(row, dim=0))
torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 4, 6))
```

### 두 번의 행렬곱에서 각각 무엇이 사라질까?

`H = 4`, `d_k = 64 // 4 = 16`이다. 앞의 두 축 `(B, H)`에 대해 같은 계산을 독립적으로 수행한다.

```text
Q @ Kᵀ       (6, 16) @ (16, 10) → (6, 10)   특징 16개를 곱해 더한다
softmax                             (6, 10)   행마다 가중치 10개를 유지한다
weights @ V  (6, 10) @ (10, 16) → (6, 16)   위치 10개의 기여를 더한다
```

### 면접에서 작성할 풀이

```python
import math
import torch
import torch.nn as nn


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x_q, x_kv):
        B, L_q, D = x_q.shape
        L_kv = x_kv.size(1)
        H, d_k = self.num_heads, self.d_k

        Q = self.W_q(x_q)    # (B, L_q, D)
        K = self.W_k(x_kv)   # (B, L_kv, D)
        V = self.W_v(x_kv)   # (B, L_kv, D)

        Q = Q.view(B, L_q, H, d_k).transpose(1, 2)   # (B, H, L_q, d_k)
        K = K.view(B, L_kv, H, d_k).transpose(1, 2)  # (B, H, L_kv, d_k)
        V = V.view(B, L_kv, H, d_k).transpose(1, 2)  # (B, H, L_kv, d_k)

        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
        weights = torch.softmax(scores, dim=-1)  # (B, H, L_q, L_kv)
        o = weights @ V                          # (B, H, L_q, d_k)
        o = o.transpose(1, 2).contiguous().view(B, L_q, D)
        return self.W_o(o)
```

마지막에 `transpose(1, 2)`로 `(B, L_q, H, d_k)`를 만들어 같은 Query의 헤드들을 나란히 놓는다. `contiguous()`로 이 순서에 맞게 메모리를 정리하면 `view`로 마지막 두 축을 합칠 수 있다. `W_o`는 합친 헤드의 정보를 섞는다.

- **시간** — Q, K, V, 출력의 선형 변환은 $O(B(L_q+L_{kv})D^2)$, 두 행렬곱은 $O(BL_qL_{kv}D)$이다. 헤드별 비용을 합치면 $H d_k = D$가 된다.
- **공간** — 파라미터를 제외한 중간 텐서는 $O(B(L_q+L_{kv})D + BH L_q L_{kv})$이다. 두 번째 항은 점수와 가중치 행렬에서 나온다.

## 3. 실제 실수 복기

현재 노트북에는 아래 두 부분이 모두 수정돼 있다.

### K와 V를 만들 때 Q를 다시 사용했다

```python
# 초안
K = Q.view(B, L_kv, self.num_heads, self.d_k).transpose(1, 2)
V = Q.view(B, L_kv, self.num_heads, self.d_k).transpose(1, 2)

# 수정
K = K.view(B, L_kv, self.num_heads, self.d_k).transpose(1, 2)
V = V.view(B, L_kv, self.num_heads, self.d_k).transpose(1, 2)
```

Debug 입력에서 Q의 원소는 `2 × 6 × 64 = 768`개인데 K와 V에는 각각 `2 × 10 × 64 = 1280`개가 필요하다. `view`는 원소 수를 바꿀 수 없다. 길이가 같아도 Q를 재사용하면 인코더 입력이 결과에 반영되지 않는다.

### Softmax 뒤에 Key 축이 사라진다고 주석을 달았다

```python
# 초안의 주석
attn_weight = torch.softmax(attn_score, dim=-1)  # (B, H, L_q)
o = attn_weight @ V                             # (B, H, L)

# 수정한 주석
attn_weight = torch.softmax(attn_score, dim=-1)  # (B, H, L_q, L_kv)
o = attn_weight @ V                             # (B, H, L_q, d_k)
```

연산 자체는 맞았다. `dim`은 어떤 원소끼리 계산할지를 정한다. 출력에 축이 남는지는 연산에 달려 있다.

| 연산 | 결과 shape |
|---|---|
| `scores.sum(dim=-1)` | `(2, 4, 6)` |
| `scores.sum(dim=-1, keepdim=True)` | `(2, 4, 6, 1)` |
| `scores.softmax(dim=-1)` | `(2, 4, 6, 10)` |

### 추가 연습 · 점수 하나는 왜 스칼라일까?

Python에서 `(768)`은 정수이고 `(768,)`은 원소가 하나인 튜플이다. shape이 `(768,)`이면 길이 768인 1차원 벡터다. 두 벡터를 내적하면 스칼라가 나온다. 행과 열을 명시해 행렬곱을 하면 같은 값이 1×1 행렬에 담긴다.

```python
a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])
x = a @ b
y = a.unsqueeze(0) @ b.unsqueeze(1)
assert x.shape == () and y.shape == (1, 1)
assert x.item() == y.item() == 32
```

마찬가지로 `Q[b, h, i, :] @ K[b, h, j, :]`는 스칼라다. 모든 위치 쌍의 내적을 한 번에 구한 `Q[b, h] @ K[b, h].T`는 `(L_q, L_kv)` 행렬이다.

## 4. 검증하기

### 손계산과 축 검증

1절의 예제에서 두 출력은 5와 4다. 잘못된 축으로 정규화하면 첫 번째 열은 반반, 두 번째 열은 3 대 1로 나뉜다. 출력은 각각 $0.5 \times 2 + 0.75 \times 6 = 5.5$와 $0.5 \times 2 + 0.25 \times 6 = 2.5$가 된다. **두 경우 모두 shape은 같다.**

```python
q = torch.tensor([[1.], [0.]])
k = torch.tensor([[0.], [math.log(3)]])
v = torch.tensor([[2.], [6.]])
s = q @ k.T  # sqrt(d_k) = 1
torch.testing.assert_close(s.softmax(-1) @ v, torch.tensor([[5.], [4.]]))
torch.testing.assert_close(s.softmax(-2) @ v, torch.tensor([[5.5], [2.5]]))
```

### 추가 검증 · 전체 모듈을 PyTorch 기준 구현과 비교

채점에서는 기준 출력과의 수치 비교가 빠져 있다. 같은 가중치를 `nn.MultiheadAttention`에 복사하면 서로 다른 길이의 입력에서도 모든 출력 원소가 허용 오차 안에서 일치해야 한다.

```python
torch.manual_seed(23)
model = MultiHeadCrossAttention(64, 4)
ref = nn.MultiheadAttention(64, 4, batch_first=True)
layers = [model.W_q, model.W_k, model.W_v]
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([m.weight for m in layers]))
    ref.in_proj_bias.copy_(torch.cat([m.bias for m in layers]))
    ref.out_proj.load_state_dict(model.W_o.state_dict())

x_q = torch.randn(2, 6, 64)
x_kv = torch.randn(2, 10, 64)
expected, _ = ref(x_q, x_kv, x_kv)
actual = model(x_q, x_kv)
assert actual.shape == (2, 6, 64)
torch.testing.assert_close(actual, expected)
```

노트북에 저장된 Debug 출력은 `(2, 6, 64)`이며 채점 결과는 4/4다. 채점은 기본 출력 shape, 길이 3과 20의 조합, 마지막 인코더 토큰을 바꿨을 때 첫 Query 출력의 변화, 두 입력의 gradient 생성을 확인한다.

## 5. 영어 라이브 코딩 스크립트

> Can I assume the model dimension is divisible by the number of heads? Can every query attend to every encoder position?
>
> I'll keep the two sequence lengths separate. I'll project queries from the decoder and both keys and values from the encoder.
>
> I'll split each embedding into heads. For one head, six queries and ten keys give me a six-by-ten score matrix.
>
> I'll scale the dot products by the square root of the head dimension. For each query, I'll apply softmax across its ten keys.
>
> I dropped the key axis too early in my shape comment. I still need all ten weights to compute the weighted sum of the values.
>
> I'll merge the heads, apply the output projection, and check that I get six output tokens. I'll also compare the values against PyTorch with the same weights.

## 6. 영어 꼬리 질문과 답변

**Why divide by the square root of the head dimension?**  
If the components are independent, centered, and have unit variance, the dot product has variance $d_k$. Scaling keeps the scores from growing too large and saturating softmax.

**How would you catch a softmax bug if the shape looks right?**  
I'd fix one batch, head, and query and check that its weights sum to one across keys. I'd also use unequal scores so a uniform distribution can't hide the bug.

**Why does the output follow the query length?**  
Each query produces one weighted sum of the value vectors. More keys give each query more choices, but the number of queries stays the same.

**What happens if the encoder length doubles?**  
With a fixed query length, the score matrix doubles in size. The two attention matrix products also take about twice as much work.

## 7. 면접 직전 20초 복습

- Q는 디코더, K/V는 인코더에서 가져온다. 각자 자신의 텐서를 reshape한다. causal mask는 없다.
- `Q @ Kᵀ / √d_k` → `(6, 16) @ (16, 10) → (6, 10)`.
- `scores[b, h, i, :]` → Key 10개에 `softmax(-1)`. 길이 10을 유지한다.
- `weights @ V` → `(6, 10) @ (10, 16) → (6, 16)`. 헤드를 합치면 `(2, 6, 64)`다.

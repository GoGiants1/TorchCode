# 05 · Softmax Attention 면접 노트

[05번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/05_attention.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/attention.py) · [Multi-Head Attention 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/06_multihead_attention_notes.md) · [Causal Attention 노트](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/09_causal_attention_notes.md)

**query마다 모든 key와 내적해서 점수를 내고, key 방향 softmax로 비율을 만든 뒤, 그 비율로 value를 섞는다.** K의 두 축은 `permute(0, 2, 1)`로 **바꿔야** 한다. `view`는 shape만 맞추고 숫자를 엉뚱하게 묶는다.

## 1. 한국어로 먼저 이해하기

면접에서는 “query와 key의 길이가 달라도 되나요? 마스크와 dropout이 필요한가요?”를 확인한다. 원문은 `F.scaled_dot_product_attention`을 금지하고 `torch.softmax`와 `torch.bmm`은 허용한다. cross-attention(query 길이 ≠ key 길이)과 autograd를 지원해야 한다. Q, K, V는 이미 주어지므로 이 함수 안에 projection은 없다.

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

- Q는 어떤 정보를 찾는지, K는 각 위치가 그 질문에 얼마나 맞는지, V는 그 위치가 실제로 내놓는 내용이다.
- 같은 위치의 K와 V가 한 쌍이라 두 길이는 같아야 한다. Q의 길이는 달라도 된다.

| 텐서 | Shape | 설명할 포인트 |
|---|---|---|
| `Q` | `(B, Lq, dk)` | query마다 출력 하나 |
| `K` | `(B, Lk, dk)` | Q와 마지막 차원이 같아야 내적할 수 있다 |
| `K.permute(0, 2, 1)` | `(B, dk, Lk)` | 배치는 그대로, 뒤의 두 축만 교환 |
| `scores`, `weights` | `(B, Lq, Lk)` | 행은 query, 열은 key |
| `V` | `(B, Lk, dv)` | dv는 dk와 달라도 된다 |
| 출력 | `(B, Lq, dv)` | query마다 value의 가중합 |

### 손으로 계산하기

query 하나 `[1]`, 똑같은 key 두 개 `[3]`, `[3]`, value `[2]`, `[6]`을 쓰자. 두 점수가 3으로 같으므로 가중치는 `[0.5, 0.5]`이고 출력은 0.5 × 2 + 0.5 × 6 = **4**다.

### 왜 √dk로 나눌까?

q와 k의 성분이 독립이고 평균 0, 분산 1이면 곱 한 항의 분산은 1이다. dk개를 더한 내적의 분산은 dk, 표준편차는 $\sqrt{d_k}$다. $\sqrt{d_k}$로 나누면 dk가 커져도 점수의 크기가 비슷하게 유지된다. 나누지 않으면 점수 차이가 커져 softmax가 거의 one-hot이 되고 기울기가 아주 작아진다.

무작위 q, k와 key 8개로 재 보면 dk = 1024일 때 가장 큰 가중치의 중앙값은 나누지 않으면 약 1.00, 나누면 약 0.34였다.

## 2. 수식에서 코드로

```python
import math
import torch

def scaled_dot_product_attention(
    Q: torch.Tensor,  # (B, Lq, dk)
    K: torch.Tensor,  # (B, Lk, dk)
    V: torch.Tensor,  # (B, Lk, dv)
) -> torch.Tensor:    # (B, Lq, dv)
    d_k = Q.size(-1)
    scores = Q.bmm(K.permute(0, 2, 1)) / math.sqrt(d_k)  # (B, Lq, Lk)
    weights = torch.softmax(scores, dim=-1)              # key 방향으로 합이 1
    return weights @ V                                   # (B, Lq, dv)
```

- **`dim=-1`인 이유** — 마지막 축이 key다. query마다 모든 key에 대한 가중치의 합이 1이어야 한다.
- **`weights @ V`** — 3차원 텐서에서 `@`는 배치 행렬곱이다. 배치마다 `(Lq, Lk) @ (Lk, dv) → (Lq, dv)`를 계산한다.
- **`math.sqrt`와 autograd** — `d_k`는 shape에서 나온 상수다. 텐서 연산만 추적하면 되므로 Q, K, V로 기울기가 정상적으로 흐른다.

점수 계산은 $O(BL_qL_kd_k)$, value 합산은 $O(BL_qL_kd_v)$라서 시간은 $O(BL_qL_k(d_k+d_v))$다. 점수와 가중치가 $O(BL_qL_k)$ 공간을 쓴다.

## 3. 실제 실수 복기 · 처음 떠올린 건 `view`였다

노트북에 남긴 메모다.

> 처음에 view 생각이 났음. 그러나 원하는건 transpose 인데, 고차원에서는 permute! 내가 원하는것도 permute 였음

`view`도 shape은 `(B, dk, Lk)`로 맞출 수 있다. 그래서 에러 없이 틀린다. key 두 개가 `[1, 2, 3]`과 `[4, 5, 6]`이라고 하자. 행렬곱에 넣을 때는 **열 하나가 key 하나**여야 한다.

| | `K.view(1, 3, 2)` | `K.permute(0, 2, 1)` |
|---|---|---|
| 1행 | 1, 2 | 1, 4 |
| 2행 | 3, 4 | 2, 5 |
| 3행 | 5, 6 | 3, 6 |
| 첫 번째 열 | 1, 3, 5 (두 key가 섞임) | 1, 2, 3 (key 0) |

query가 `[1, 0, 0]`이면 각 key의 첫 성분을 읽으므로 점수는 `[1, 4]`여야 한다. `view`를 쓰면 `[1, 2]`가 나온다.

`view`는 원소의 순서를 그대로 두고 줄만 다시 나눈다. `permute`는 축의 순서를 바꿔서 `K[b, j, d]`를 `[b, d, j]` 위치로 옮긴다. `view` 버전을 채점하면 shape, gradient, cross-attention 테스트는 통과하고 **`Numerical correctness` 하나만 실패한다.** shape만 확인하면 놓친다.

메모에서 하나만 고치자면, `transpose`도 고차원에서 쓸 수 있다. `K.transpose(1, 2)`는 지정한 두 축을 바꾸고 `K.permute(0, 2, 1)`은 모든 축의 순서를 적는다. 여기서는 결과가 같다.

## 4. 검증하기

예상값을 먼저 정한 테스트 세 개다.

1. 1절의 손계산: 출력은 4다. 실수로 `dim=1`을 쓰면 query가 하나뿐이라 가중치가 모두 1이 되어 8이 나온다.
2. 스케일 확인: dk = 2에서 원점수를 `[√2, 0]`으로 만들면 나눈 뒤 `[1, 0]`이다. value가 `[1, 0]`이면 출력은 첫 가중치 $e/(e+1)$이다.
3. 축 확인: 위의 key 두 개로 점수가 `[1, 4] / √3`인지 본다.

```python
Q = torch.tensor([[[1.0]]])
K = torch.tensor([[[3.0], [3.0]]])
V = torch.tensor([[[2.0], [6.0]]])
out = scaled_dot_product_attention(Q, K, V)
torch.testing.assert_close(out, torch.tensor([[[4.0]]]))

Q = torch.tensor([[[1.0, 0.0]]])
K = torch.tensor([[[math.sqrt(2.0), 0.0], [0.0, 0.0]]])
V = torch.tensor([[[1.0], [0.0]]])
out = scaled_dot_product_attention(Q, K, V)
torch.testing.assert_close(out, torch.tensor([[[math.e / (math.e + 1.0)]]]))

Q = torch.tensor([[[1.0, 0.0, 0.0]]])
K = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
weights = scaled_dot_product_attention(Q, K, torch.eye(2)[None])  # V가 단위행렬이면 출력 = 가중치
expected = torch.softmax(torch.tensor([[[1.0, 4.0]]]) / math.sqrt(3.0), dim=-1)
torch.testing.assert_close(weights, expected)
assert Q.bmm(K.view(1, 3, 2)).tolist() == [[[1.0, 2.0]]]          # view는 다른 점수를 만든다
```

길이와 차원이 모두 다른 cross-attention에서 기준 구현과 비교하고, 기울기는 `gradcheck`로 확인한다.

```python
torch.manual_seed(42)
Q = torch.randn(2, 3, 16, requires_grad=True)
K = torch.randn(2, 5, 16, requires_grad=True)
V = torch.randn(2, 5, 32, requires_grad=True)

out = scaled_dot_product_attention(Q, K, V)
assert out.shape == (2, 3, 32)
torch.testing.assert_close(out, torch.nn.functional.scaled_dot_product_attention(Q, K, V))

out.square().mean().backward()
for tensor in (Q, K, V):
    assert tensor.grad is not None
    assert torch.isfinite(tensor.grad).all()

small = [torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True) for _ in range(3)]
assert torch.autograd.gradcheck(scaled_dot_product_attention, small)
```

위 코드와 채점 4개(shape, 수치, gradient, cross-attention)를 모두 통과했다. 채점의 cross-attention 테스트는 shape만 보고, 수치 테스트는 dk와 dv가 둘 다 8이다. `d_k`를 V에서 잘못 읽어도 통과하므로 위처럼 **dk ≠ dv인 입력으로 값을 비교**해야 한다.

## 5. 영어 라이브 코딩 스크립트 · 모의 면접

### 조건 확인

**Interviewer:** Implement scaled dot-product attention in PyTorch. You can use `torch.bmm` and `torch.softmax`, but you can’t call `F.scaled_dot_product_attention`.

**Candidate:** Let me confirm the shapes. Q is batch, query length, d_k. K is batch, key length, d_k. V is batch, key length, d_v. For each query, we return a weighted sum of the values, so the output is batch, query length, d_v. Can the two lengths differ?

**Interviewer:** Yes. The function should handle cross-attention and support autograd.

**Candidate:** Got it. I’ll assume the inputs have compatible shapes. Are masking and dropout in scope?

**Interviewer:** You can leave both out.

### 이론과 shape 설명

**Interviewer:** Walk me through the computation before you write the code.

**Candidate:** A query represents what a position is looking for. A key determines how well its position matches that query, and the corresponding value is what that position contributes. I’ll compute one dot product per query–key pair, scale the scores, and apply softmax over the keys. Then I’ll use those weights to sum the values.

**Candidate:** To compute Q times K transpose for each batch item, I need K in batch, d_k, key length order. I’ll use `K.permute(0, 2, 1)` to keep the batch axis first and swap the sequence and feature axes.

**Interviewer:** Why divide by the square root of d_k?

**Candidate:** If the query and key components are independent with mean zero and variance one, their dot product is a sum of d_k terms with variance one. Its standard deviation is therefore the square root of d_k. Dividing by that keeps the scale of the scores roughly consistent as d_k grows. Without it, large gaps between scores can make softmax nearly one-hot and its gradients small.

**Interviewer:** Why is the softmax on the last dimension?

**Candidate:** The last dimension indexes the keys. For each query, I want the weights over all keys to sum to one.

### 코드 작성

**Candidate:** I’ll start by permuting K, then use `bmm` for the scores. After softmax, I’ll multiply the weights by V to get the output.

*[2절 코드를 입력한다.]*

**Interviewer:** What exactly does `permute(0, 2, 1)` do?

**Candidate:** The arguments give the order of the original axes in the result. Axis 0 stays first, axis 2 moves to the middle, and axis 1 moves to the end. So the element at b, j, d in the original tensor ends up at b, d, j.

**Interviewer:** Could `view(B, dk, Lk)` do the same thing?

**Candidate:** That was my first thought, but no. `view` reshapes the tensor using its existing element order. I need to swap the axes so each key index and feature index still refer to the same element. `permute` changes the axis order and gives me that mapping.

**Interviewer:** What does `weights @ V` do here?

**Candidate:** With these three-dimensional tensors, `@` performs a batched matrix multiplication. For each batch item, it multiplies a query-length by key-length matrix by a key-length by d_v matrix and produces query length by d_v.

**Interviewer:** Does `math.sqrt` affect gradient flow?

**Candidate:** d_k comes from the shape, so the scale is constant with respect to the input values. Autograd can still propagate through the permutation, matrix multiplications, division, and softmax to all three inputs.

### 검증하면서 말하기

**Candidate:** I’ll start with one query and two identical keys. The two logits are equal, so the weights should both be 0.5. If the values are 2 and 6, the output should be 4.

**Interviewer:** What bug would this catch?

**Candidate:** If I accidentally use `dim=1`, I normalize across queries. There’s only one query here, so each weight becomes 1 and the output becomes 8.

**Interviewer:** How would you catch a missing scale factor?

**Candidate:** I’d use d_k equal to 2 and construct raw logits of root two and zero. After scaling, they should be one and zero. With values of one and zero, the output should equal the first softmax weight, e over e plus one.

**Candidate:** Next I’ll use different query and key lengths, and a different value dimension. I’ll check the output shape and run backward from a scalar output.

**Interviewer:** What does the backward test tell you?

**Candidate:** It confirms that all three inputs receive finite gradients for this example. To verify the gradient values numerically, I’d use `torch.autograd.gradcheck` with small double-precision inputs.

## 6. 영어 꼬리 질문과 답변

**What’s the time and space complexity?**  
The score multiplication takes B times L_q times L_k times d_k, and the value multiplication takes B times L_q times L_k times d_v. Softmax only touches each score once. The scores and weights each have B times L_q times L_k entries. For self-attention, that memory grows quadratically with the sequence length.

**How would you add a causal mask?**  
In causal self-attention, query i can attend to keys at positions j up to and including i. I’d set the scores for later positions to negative infinity before softmax. That gives future positions zero weight and normalizes over the allowed keys.

**How would you implement a numerically stable softmax from scratch?**  
For each query, I’d subtract its maximum score from all its scores, exponentiate, and divide by the sum of the exponentials over the keys. Subtracting the same constant preserves the probabilities and keeps the exponentials from overflowing on large positive scores.

**How does this extend to multi-head attention?**  
Each head runs the same computation independently. The scores have shape batch, heads, query length, key length. I’d still apply softmax along the last axis and scale by the square root of the key dimension per head. Then I’d concatenate the head outputs and apply the output projection.

**What happens if you shuffle the keys and values together?**  
The output stays the same, because attention is a weighted sum over pairs and a sum has no order. That’s why Transformers need position information from somewhere else.

**Give me a 20-second recap.**  
I use `K.permute(0, 2, 1)` to move the key feature axis into position for batched matrix multiplication. Then I compute query–key scores, scale by the square root of d_k, and normalize over the keys. Multiplying those weights by V gives one d_v-dimensional output per query. The same code handles unequal sequence lengths and supports autograd.

## Complexity & optimization · 영어로 말하기

시간 O(B·Lq·Lk·(dk + dv)), 점수·가중치 공간 O(B·Lq·Lk). self-attention에서 길이가 N이면 둘 다 N²에 비례한다.

**수식 읽기**　`O(N²)` → “big O of N squared” (빅 오 어브 엔 스퀘어드)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Every query scores every key, so time is quadratic in length. | 에브리 쿼리 스코어즈 에브리 키 / 소 타임 이즈 콰드래틱 인 렝쓰 |
| The score matrix also takes quadratic space. | 더 스코어 메이트릭스 / 올소 테이크스 콰드래틱 스페이스 |
| I can process queries in blocks to lower peak memory at inference. | 아이 캔 프로세스 쿼리즈 인 블락스 / 투 로우어 피크 메머리 앳 인퍼런스 |

## 7. 면접 직전 20초 복습

- `Q.bmm(K.permute(0, 2, 1)) / √dk → softmax(dim=-1) → @ V`.
- `(B, Lq, dk) @ (B, dk, Lk) → (B, Lq, Lk)`, `@ (B, Lk, dv) → (B, Lq, dv)`.
- **축 교환은 `permute`나 `transpose`. `view`는 shape만 맞고 값이 섞인다.**
- softmax는 key 축. query마다 합이 1.
- 검산: 같은 key 두 개, value 2와 6 → 4. `dim=1`이면 8.

# 09 · Causal Self-Attention 면접 노트

## 1. 한국어로 먼저 이해하기

**한 문장으로 설명해 보자.** 각 토큰은 자기 위치까지의 Key와 비교해서 가중치를 정하고, 그 가중치로 Value를 섞는다. 미래 위치는 softmax 전에 점수를 음의 무한대로 바꿔서 가중치가 0이 되게 한다.

### 왜 위쪽 삼각형을 막을까?

문장이 ‘나는 오늘 밥을 먹었다’라고 하자. 행은 **누가 보는지**(Query), 열은 **어디를 보는지**(Key)다. ‘오늘’ 행을 왼쪽부터 읽어 보자.

| Query ↓ / Key → | 나는 (0) | 오늘 (1) | 밥을 (2) | 먹었다 (3) |
|---|---:|---:|---:|---:|
| 나는 (0) | 허용 | 차단 | 차단 | 차단 |
| 오늘 (1) | 허용 | 허용 | 차단 | 차단 |
| 밥을 (2) | 허용 | 허용 | 허용 | 차단 |
| 먹었다 (3) | 허용 | 허용 | 허용 | 허용 |

‘오늘’은 행 번호가 i=1이다. 미래인 ‘밥을’, ‘먹었다’는 열 번호가 j=2, 3이다. **j > i**인 칸은 대각선 오른쪽에 있고, 이 칸들을 모으면 위쪽 삼각형이 된다.

- `triu(..., diagonal=1)`은 주대각선 바로 위부터 선택한다. `masked_fill`은 True인 칸을 덮어쓴다.
- `diagonal=0`이면 자기 자신도 막는다. 첫 행 전체가 −∞가 되어 일반적인 softmax에서 NaN이 나온다.
- `tril(..., diagonal=0)`로 허용 위치를 만들었다면 `masked_fill(~allowed, ...)`로 뒤집어 쓴다.

**자기 자신을 보면 정답이 새지 않을까?** 다음 토큰 예측에서 ‘오늘’ 위치의 입력은 ‘오늘’이고 정답은 ‘밥을’이다. 학습할 때는 문장 전체가 입력에 있으므로 ‘밥을’ 이후를 가려야 한다.

### 손으로 계산하기

‘오늘’ 행의 스케일링된 점수가 [0, 0, 8, 9]이고 각 Value가 숫자 하나씩 [2, 6, 50, 100]이라고 하자.

```text
마스킹 후 점수     [0,   0,   -∞, -∞]
softmax 가중치    [0.5, 0.5,  0,  0]
출력              0.5 × 2 + 0.5 × 6 = 4
```

미래 점수를 0으로 바꾸면 네 점수가 모두 0이라 각 가중치가 0.25가 된다. 이미 softmax를 적용한 뒤 미래 가중치만 지우면 앞의 두 가중치도 미래 점수의 영향을 받은 상태다. 이 예시에서 두 가중치의 합은 1보다 훨씬 작다.

### 코드를 쓰기 전에 외울 shape

B는 배치 크기, T는 토큰 수, D는 Query와 Key의 차원, Dv는 Value의 차원이다. 이 문제는 단일 헤드이고 Q, K, V가 이미 주어진다.

| 계산 | 결과 shape | 설명할 포인트 |
|---|---|---|
| Q @ K.transpose(1, 2) | (B, T, T) | 배치마다 모든 Query와 Key의 내적 |
| scores / √D | (B, T, T) | 내적에 더해지는 항은 D개다. T로 나누지 않는다. |
| masked_fill | (B, T, T) | (T, T) 마스크 하나를 배치 차원으로 브로드캐스트한다. |
| softmax(dim=-1) | (B, T, T) | 각 Query마다 Key 방향으로 가중치 합이 1이다. |
| weights @ V | (B, T, Dv) | 각 행에서 T개의 Value 벡터를 가중합한다. |

**왜 √D인가?** 각 성분이 독립이고 평균 0, 분산 1이라고 단순화하면 곱 한 항의 분산은 1이다. D개를 더하면 분산은 D, 표준편차는 √D다. √D로 나누면 점수의 크기가 안정되고 softmax가 지나치게 뾰족해지는 현상을 줄일 수 있다.

## 2. 면접에서 작성할 코드와 검증

09번 조건에 따라 `F.scaled_dot_product_attention` 없이 구현한다. 현재 노트북처럼 마스킹 후 양수 √D로 나눠도 −∞는 그대로다. 아래에서는 수식 순서대로 스케일링부터 한다. GPU 입력에서도 동작하도록 마스크는 Q와 같은 장치에 만든다.

```python
import math
import torch

def causal_attention(Q, K, V):
    _, T, D = Q.shape
    scores = Q.bmm(K.transpose(1, 2)) / math.sqrt(D)
    future = torch.triu(
        torch.ones(T, T, dtype=torch.bool, device=Q.device), diagonal=1
    )
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ V
```

### 라이브로 보여줄 테스트

점수를 전부 같게 만들면 허용된 위치끼리 균등하게 섞인다. 따라서 각 출력은 그 위치까지의 누적 평균이다. 두 번째 테스트에서는 미래의 K와 V를 바꿔도 과거 출력이 그대로인지 확인한다.

```python
Q = K = torch.zeros(1, 4, 2)
V = torch.tensor([2., 6., 7., 9.]).view(1, 4, 1)
out = causal_attention(Q, K, V)
torch.testing.assert_close(out.flatten(), torch.tensor([2., 4., 5., 6.]))

Q = torch.randn(2, 4, 8)
K = torch.randn_like(Q)
V = torch.randn(2, 4, 3)
out = causal_attention(Q, K, V)
assert out.shape == (2, 4, 3)
torch.testing.assert_close(out[:, 0], V[:, 0])

K2, V2 = K.clone(), V.clone()
K2[:, 2:] = torch.randn_like(K2[:, 2:])
V2[:, 2:] += 100
changed = causal_attention(Q, K2, V2)
torch.testing.assert_close(out[:, :2], changed[:, :2])
```

## 3. English live coding script

각 단계에서 먼저 말하고 해당 코드를 작성한다. 시간이 짧으면 ①, ④, ⑥을 중심으로 연습한다.

### ① Clarify the task

**Interviewer** — Could you implement causal self-attention from scratch?

**You** — Sure. Let me check my understanding. Each token can attend to itself and all earlier tokens. Are Q, K, and V already projected? And can I use PyTorch’s softmax?

**Interviewer** — Yes to both. Please implement the attention computation yourself.

**You** — Great. I’ll assume a single head and the same sequence length for all three inputs. I’ll let the value dimension differ from the query and key dimension.

### ② Walk through a small example

**You** — Let me draw a four-by-four grid. Each row is a query and each column is a key. Take the second row. It can use the first two columns, so I need to block the last two. In general, I’ll block a column whenever its index is greater than the row index.

### ③ Compute the scores

**You** — I’ll unpack the sequence length and the feature dimension from Q. Then I’ll transpose the last two dimensions of K, keeping the batch dimension in place. A batched matrix multiply gives me one T-by-T score matrix per example.

**You** — I’ll divide by the square root of D. As D grows, the dot products tend to spread out, and that can make softmax put almost all the weight on one key.

### ④ Build and apply the mask

**You** — The positions I want to block form the upper triangle above the main diagonal. I’ll use torch dot triu with diagonal set to one. That keeps the diagonal visible, so each token can still see itself.

**You** — I’ll create a boolean mask on the same device as Q. The pattern is the same for every example, so a two-dimensional mask is enough. Wherever the mask is true, I’ll replace the score with negative infinity before softmax.

### ⑤ Normalize and return

**You** — For each query, I want a probability distribution over keys. That’s the last dimension, so I’ll apply softmax along that axis. Now I can multiply the weights by V. The result has one vector per token, and its last dimension comes from V.

### ⑥ Test the implementation

**You** — I’ll start with a case I can check by hand. If Q and K are all zeros, all visible keys get equal weight. With values two, six, seven, and nine, I expect two, four, five, and six. Those are the running averages.

**You** — Next, I’ll change only the last two keys and values. The first two outputs should stay the same. I’ll also use a different value dimension to check the output shape.

### ⑦ Discuss complexity and wrap up

**You** — The two matrix multiplications dominate the cost. If the query and value dimensions are both D, the time complexity is O of B times T squared times D. The score and weight matrices take O of B times T squared extra space.

**You** — The mask controls which tokens contribute, but this implementation still computes every pair of scores. If you’d like, I can walk through how I’d extend it to multiple heads.

## 4. English follow-up Q&A

### Masking and correctness

**Q1. Why the upper triangle? Could you use the lower triangle instead?**

Yes. With queries on rows and keys on columns, the upper triangle marks future keys. I could use the lower triangle including the diagonal to mark allowed keys, then invert that mask before calling masked_fill.

**Q2. What would happen if you used diagonal zero?**

I’d block the current token too. The first query would have no valid keys, so softmax over that row would produce NaNs.

**Q3. Why use negative infinity? Why not zero?**

A score of zero still contributes e to the power of zero, which is one. Negative infinity contributes zero, so future keys get no probability mass.

**Q4. Could you mask after softmax?**

Simply zeroing the future weights leaves the denominator dependent on future scores. I’d have to renormalize the remaining weights, and they might already have underflowed to zero. Masking first avoids that problem.

**Q5. If the model can see the current token, isn’t that cheating?**

The target is shifted by one position. At position i, the model uses tokens through i to predict token i plus one.

**Q6. Why does the first output equal the first value?**

There’s only one visible key, so its weight is exactly one regardless of its score. This gives me a quick check for an inverted mask.

### Shapes, scaling, and gradients

**Q7. What happens if you use dim=1 for softmax?**

For these three-dimensional scores, that would normalize each column across queries. I want each row to sum to one because each query chooses how to distribute its weight across keys.

**Q8. Why divide by the square root of D instead of D?**

Under independent, zero-mean, unit-variance assumptions, the dot product has variance D. Its standard deviation is the square root of D. Dividing by D would shrink the variance to one over D and push the weights toward a uniform distribution as D grows.

**Q9. Does masking stop gradients from reaching future tokens?**

For a loss on one output row, the masked scores have zero gradient and the blocked values get zero weight. Those same keys and values can still receive gradients from later output rows where they’re visible.

**Q10. What if the sequence length is one?**

The only score is on the diagonal. Softmax gives it a weight of one, so the output is V. The gradients with respect to Q and K are zero in this case.

### Extensions

**Q11. How would you handle multiple heads?**

I’d use tensors shaped B by H by T by D per head, with D representing the head dimension. I’d use Q @ K.transpose(-2, -1) because bmm expects three-dimensional inputs. The same T-by-T mask broadcasts across batches and heads.

**Q12. How would you add a padding mask?**

I’d reshape a blocked-key mask from B by T to B by one by T and combine it with the future mask using logical OR. If a padded query has no valid keys, I’d handle that row separately so softmax never sees a fully masked row.

**Q13. Do you need the same triangular mask during generation with a KV cache?**

If I’m decoding one token and the cache contains only past and current keys, every key is already allowed. For a chunk of new queries, I’d compare absolute positions so the mask accounts for the cached prefix.

**Q14. Does the triangular mask cut computation in half?**

No. Here I compute the full score matrix before applying the mask. A specialized causal kernel can skip blocks that fall entirely in the future.

**Q15. What if the value dimension differs from D?**

The score computation costs O(B T² D), and the weighted sum costs O(B T² Dv). The output shape is B by T by Dv.

## Complexity & optimization · 영어로 말하기

시간 O(BT²(D + Dᵥ)), 점수 공간 O(BT²). B·D·Dᵥ 고정.

**수식 읽기**　`O(T²)` → “big O of T squared” (빅 오 어브 티 스퀘어드)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I compute every pair before masking, so time is quadratic in T. | 아이 컴퓨트 에브리 페어 비포어 매스킹 / 소 타임 이즈 콰드래틱 인 티 |
| The scores also take quadratic space. | 더 스코어즈 올소 테이크 / 콰드래틱 스페이스 |
| I’d skip blocks above the diagonal. That saves work, but time is still quadratic. | 아이드 스킵 블락스 어버브 더 다이애거널 / 댓 세이브즈 워크 / 벗 타임 이즈 스틸 콰드래틱 |

## 5. 막혔을 때 바로 쓰는 영어

| 상황 | 말하면서 복구하기 |
|---|---|
| 마스크 방향이 헷갈림 | Let me check the first row. Only the first column should be visible, so everything to its right must be masked. |
| NaN 발생 | I’ll check whether I accidentally masked the entire first row. Did I include the diagonal? |
| shape 오류 | Let me write down the two inner dimensions. They need to match for matrix multiplication. |
| GPU에서 오류 | I created the mask on the CPU. I’ll put it on the same device as Q. |
| 시간 부족 | I’ll verify the first position and the no-leakage property before discussing optimizations. |

### 면접 직전 20초 복습

> Rows are queries, and columns are keys. A key is in the future if its column index exceeds the row index. I mask those scores with negative infinity, apply softmax over keys, and take a weighted sum of the values. Changing future values must leave earlier outputs unchanged.

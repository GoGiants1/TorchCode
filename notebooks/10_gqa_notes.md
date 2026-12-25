# 10 · Grouped Query Attention (GQA) 면접 노트

## 1. 한국어로 먼저 이해하기

**Query 헤드 8개가 K/V 2쌍을 어떻게 나눠 쓸까?** 앞의 네 헤드는 첫 번째 쌍을, 뒤의 네 헤드는 두 번째 쌍을 쓴다. 같은 K와 V를 보더라도 각자 Q가 다르므로 어떤 토큰에 얼마나 집중할지는 달라질 수 있다.

```text
Query     Q0  Q1  Q2  Q3  |  Q4  Q5  Q6  Q7
Key       K0  K0  K0  K0  |  K1  K1  K1  K1
Value     V0  V0  V0  V0  |  V1  V1  V1  V1
```

### 코딩 전에 나눗셈 두 개부터 적기

입력은 (B, L, D) = (2, 6, 32)다. B는 배치 크기, L은 토큰 수, D는 토큰 하나의 전체 너비다. H는 Query 헤드 수, G는 KV 헤드 수다. 이 문제에서는 두 나눗셈이 모두 나누어떨어진다고 가정한다.

| 먼저 답할 질문 | 계산 | 어디에 쓰나? |
|---|---|---|
| 헤드 하나에 숫자가 몇 개 들어가나? | d_k = D / H = 32 / 8 = 4 | Q, K, V의 마지막 차원과 점수 스케일링 |
| KV 한 쌍을 Query 몇 개가 공유하나? | r = H / G = 8 / 2 = 4 | K, V의 반복 횟수 |

**둘 다 4인 건 우연이다.** D만 64로 바꾸면 헤드 너비는 8이 되지만 여전히 네 헤드가 KV 한 쌍을 공유한다.

### ① Linear의 출력 크기부터 정하기

토큰 하나만 보자. Q는 8개 × 4칸이라 32칸, K와 V는 각각 2개 × 4칸이라 8칸이 필요하다. Q와 K를 내적하려면 둘의 헤드 너비가 같아야 한다. 그래서 K의 너비도 4다.

- Q와 최종 출력은 `nn.Linear(32, 32)`를 쓴다.
- K와 V는 각각 `nn.Linear(32, 8)`을 쓴다. 가중치는 (출력, 입력) 순서라 `W_k.weight.shape`은 (8, 32)다.

### ② view 오류가 나면 토큰 하나만 세기

```text
RuntimeError: shape '[2, 6, 8, 32]' is invalid for input of size 384

현재 Q     (2, 6, 32)       토큰당 32개       총 384개
실패한 view (2, 6, 8, 32)    토큰당 8×32개     총 3072개
올바른 view (2, 6, 8, 4)     토큰당 8×4개      총 384개
```

`view`는 이미 있는 숫자를 묶어 보는 연산이다. **D를 두 축 H와 d_k로 쪼갠다.** K와 V도 같은 방식으로 마지막 8칸을 (2, 4)로 쪼갠다. 실제로 K와 V의 원소 수가 늘어나는 시점은 다음 단계다.

### ③ repeat_interleave의 dim은 현재 헤드 축에서 찾기

```python
import torch

ids = torch.tensor([0, 1])
ids.repeat_interleave(4)  # [0, 0, 0, 0, 1, 1, 1, 1]
ids.repeat(4)             # [0, 1, 0, 1, 0, 1, 0, 1]
```

두 결과 모두 길이가 8이라 shape 검사만으로는 잘못된 그룹을 잡을 수 없다. 맨 위 그림에서 Q1이 K0을 받는지 확인하자.

| 반복 직전 K의 모양 | 헤드 축 | 호출 |
|---|---|---|
| (B, L, G, d_k) | 2 | `repeat_interleave(r, dim=2)` |
| 먼저 transpose한 (B, G, L, d_k) | 1 | `repeat_interleave(r, dim=1)` |

노트북은 첫 번째 순서다. 여기서 `dim=1`을 쓰면 토큰 수가 6에서 24로 늘어난다. Q는 이미 8개라 그대로 둔다.

### ④ 이제 헤드 하나에서 계산하고 다시 합치기

| 단계 | 예시 shape | 생각할 것 |
|---|---|---|
| 헤드 축을 앞으로 이동한 Q, K, V | (2, 8, 6, 4) | 배치마다 헤드 8개가 각자 계산한다. |
| Q @ K.transpose(-2, -1) | (2, 8, 6, 6) | 헤드 하나에서 (6, 4) @ (4, 6)이다. |
| √d_k로 나눈 뒤 softmax | (2, 8, 6, 6) | 내적 길이는 4다. 행마다 Key 6개에 대한 가중치 합이 1이다. |
| weights @ V | (2, 8, 6, 4) | 토큰마다 4칸짜리 벡터가 나온다. |
| transpose(1, 2) | (2, 6, 8, 4) | 같은 토큰의 헤드들을 나란히 놓는다. |
| contiguous().view 후 W_o | (2, 6, 32) | 마지막 두 축을 합치고 헤드 정보를 섞는다. |

마지막에 transpose를 건너뛰고 바로 (2, 6, 32)로 바꿔도 원소 수는 맞는다. 하지만 헤드 하나의 여러 토큰이 한 벡터에 섞인다. **합치기 직전에는 반드시 토큰 축이 헤드 축보다 앞에 있는지 확인한다.**

## 2. 면접에서 작성할 코드와 검증

10번은 마스크가 없는 self-attention이다. 노트북과 같은 순서로 풀되, 중간 shape을 확인하기 쉽도록 연산을 나눴다.

```python
import math
import torch
import torch.nn as nn

class GroupQueryAttention:
    def __init__(self, d_model, num_heads, num_kv_heads):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        H, G, d_k = self.num_heads, self.num_kv_heads, self.d_k
        r = H // G

        Q = self.W_q(x).view(B, L, H, d_k)
        K = self.W_k(x).view(B, L, G, d_k)
        V = self.W_v(x).view(B, L, G, d_k)

        Q = Q.transpose(1, 2)
        K = K.repeat_interleave(r, dim=2).transpose(1, 2)
        V = V.repeat_interleave(r, dim=2).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
        weights = torch.softmax(scores, dim=-1)
        out = weights @ V

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.W_o(out)
```

### 라이브로 보여줄 테스트

먼저 오류가 났던 입력을 다시 넣는다. 그다음 **토큰이 하나면 가중치는 무조건 1**이라는 성질로 실제 출력에서 V의 공유 순서를 확인한다. 출력층을 항등 변환으로 두면 헤드별 값이 그대로 보인다.

```python
gqa = GroupQueryAttention(32, 8, 2)
x = torch.randn(2, 6, 32)
assert gqa.forward(x).shape == x.shape

# D=4, H=4, G=2이므로 d_k=1, r=2
tiny = GroupQueryAttention(4, 4, 2)
with torch.no_grad():
    tiny.W_v.bias.copy_(torch.tensor([3., 7.]))
    tiny.W_o.weight.copy_(torch.eye(4))
    tiny.W_o.bias.zero_()

# 입력이 0이라 V에는 bias만 남는다.
out = tiny.forward(torch.zeros(1, 1, 4))
torch.testing.assert_close(out, torch.tensor([[[3., 3., 7., 7.]]]))
```

이 테스트에서 [3, 7, 3, 7]이 나오면 반복 순서를 확인한다. 토큰이 하나라 K가 점수에 미치는 영향은 검증할 수 없다. 시간이 더 있으면 여러 토큰으로 각 Query 헤드 h에 KV 헤드 `h // r`를 직접 연결한 결과와 비교한다.

## 3. English live coding script

### ① Clarify the task

**Interviewer** — Could you implement grouped query attention?

**You** — Sure. Are we doing self-attention with a single input? Should every token be able to attend to every other token?

**Interviewer** — Yes. You can assume the heads divide evenly into groups.

**You** — Great. I’ll keep the input and output shapes the same. Let me draw one group before I write the projections.

### ② Work out the two numbers

**You** — Say each token has 32 features and we have eight query heads. That gives me four features per head. With two KV heads, the first four queries share one key and value pair, and the next four share the other pair.

**You** — Both numbers happen to be four here. One tells me the width of a head. The other tells me how many times to repeat each KV head.

### ③ Project and split

**You** — For each token, I need eight query vectors of width four, so the query projection produces 32 numbers. I only need two key vectors of the same width, so the key projection produces eight numbers. The same goes for values.

**You** — I’ll split the last dimension into the head count and the head width. As a quick check, eight times four gives me the original 32 features.

### ④ Match the heads

**You** — Right now the axes are batch, sequence, heads, and features. Heads are on axis two, so I’ll use repeat_interleave on that axis for both K and V. Now I’ll move heads before sequence so each head gets its own attention matrix.

### ⑤ Compute attention and merge

**You** — Looking at one head, I have six queries and six keys. I’ll transpose the last two axes of K to get a six-by-six score matrix after multiplication. Each dot product has four terms, so I’ll divide the scores by two.

**You** — I’ll apply softmax across keys and multiply by V. Then I’ll put the sequence axis back in front of the heads, flatten the eight heads into 32 features per token, and apply the output projection.

### ⑥ Test the grouping

**You** — The output shape looks right. I also want to check which value each head actually gets. With a single token, the attention weight has to be one. If I set the two values to three and seven and make the output projection an identity, I expect three, three, seven, seven for four query heads.

## 4. English follow-up Q&A

### Shapes and correctness

**Q1. Why do you divide the model dimension by the number of query heads?**

The query heads together span the model dimension. Each key needs the same width as a query for the dot product. Using fewer key heads reduces the total width of the key projection.

**Q2. Could you transpose before repeating?**

Yes. After the transpose, the head axis moves from index two to index one. I’d change the repeat dimension accordingly.

**Q3. Why use repeat_interleave instead of repeat?**

I want adjacent queries to share a KV pair. Repeating the whole sequence of heads would give me alternating groups. Both versions pass a shape check.

**Q4. If two heads share K and V, will they produce identical outputs?**

They can produce different outputs. Each has its own query projection, so they can assign different weights to the same values.

**Q5. Why use two different transposes?**

Swapping axes one and two puts each head’s tokens together. Transposing the last two axes of K lines up the feature dimensions for the dot product.

**Q6. Why call contiguous before view?**

Transposing changes the strides. The head and feature axes may no longer be compatible with a single flattened view. I can make the layout contiguous first, or use reshape and let PyTorch copy if necessary.

**Q7. How would you verify the keys are shared correctly?**

I’d use multiple tokens and compute each query head separately. For head h, I’d select key and value head h divided by the group size, rounded down. Then I’d concatenate the results, apply the same output projection, and compare outputs.

### Design and cost

**Q8. How does GQA relate to MHA and MQA?**

With one KV pair per query head, the repeat factor is one and we get multi-head attention. With a single KV pair shared across all queries, we get multi-query attention.

**Q9. How much KV cache memory do we save here?**

For each token in one layer, MHA stores eight keys and eight values of width four. That’s 64 numbers. GQA stores two keys and two values of width four, or 16 numbers. At the same precision, the compact cache uses one quarter of the space.

**Q10. Does this code actually save that much memory?**

This exercise has no cache. It explicitly expands K and V for attention. During decoding I’d cache the compact tensors and use a kernel that can read shared KV heads directly to avoid those temporary copies.

**Q11. Is attention four times faster with two KV heads instead of eight?**

There are still eight query heads computing scores. The two attention matrix multiplications still cost O(B H L² d_k), and the scores take O(B H L²) space. The smaller K and V projections do less work. Actual speed depends on the implementation and memory traffic.

**Q12. Would you need a causal mask for a decoder?**

For full-sequence autoregressive training, yes. I’d mask future positions before softmax. Grouping determines which heads share K and V. Causality determines which tokens each query can see.

## Complexity & optimization · 영어로 말하기

D = H × dₖ. 투영 포함 시간 O(BLD² + BL²D), 중간 공간 O(BLD + BHL²).

**수식 읽기**　`O(BHL²)` → “big O of B times H times L squared” (빅 오 어브 비 타임즈 에이치 타임즈 엘 스퀘어드)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Sharing keys and values reduces projection work. | 셰어링 키즈 앤 밸류즈 / 리듀시즈 프로젝션 워크 |
| Each query head still builds its own score matrix, so time and space stay quadratic in L. | 이치 쿼리 헤드 스틸 빌즈 잇츠 오운 스코어 메이트릭스 / 소 타임 앤 스페이스 스테이 콰드래틱 인 엘 |
| I’d let each group read the same keys and values without making copies. | 아이드 렛 이치 그룹 / 리드 더 세임 키즈 앤 밸류즈 / 위다웃 메이킹 카피즈 |

## 5. 막혔을 때 바로 쓰는 영어

| 상황 | 말하면서 복구하기 |
|---|---|
| 384개를 view하다 실패 | Let me count features for one token. I used 32 for each head, but 32 is the total. Each head gets four. |
| 두 나눗셈이 헷갈림 | How wide is one head? That’s D over H. How many queries share a KV pair? That’s H over G. |
| 반복 축이 헷갈림 | Let me label the axes before I repeat anything. Which axis holds the two KV heads right now? |
| shape은 맞는데 값이 다름 | I’ll check which key the second query head gets. It should still use key head zero. |
| 마지막 view에서 오류 | I’ve moved the sequence axis back. I’ll make the tensor contiguous before merging the heads. |

### 면접 직전 20초 복습

> I split the model width across query heads. Keys and values have the same head width but fewer heads. I repeat each KV pair for its group, run attention per query head, then bring the heads for each token back together and project the result.

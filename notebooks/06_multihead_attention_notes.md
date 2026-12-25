# 06 · Multi-Head Attention 면접 노트

**한 문장으로 기억하기** — 각 토큰의 projection 결과를 여러 head로 나누고, 각 head에서 query마다 value의 가중합을 구한 뒤, 같은 query에 속한 head 출력을 이어 붙여 선형 변환한다.

## 1. 문제를 읽고 먼저 정할 것

입력은 batch-first다. B는 배치 크기, L은 query 길이, S는 key/value 길이, D는 모델 차원, H는 head 수다. 각 head의 차원은 d = D / H이고 D는 H로 나누어떨어져야 한다. 이 문제에서는 Q, K, V의 입력 차원과 출력 차원이 모두 D다.

- Q는 어떤 정보를 찾을지 나타낸다. 각 query 위치마다 출력 하나가 생긴다.
- K는 query와 비교할 특징이고 V는 실제로 합산할 정보다. 같은 위치의 K와 V가 한 쌍이므로 두 길이가 같아야 한다.
- Self-attention에서는 같은 입력으로 Q, K, V를 만든다. 서로 다른 projection을 거치므로 결과는 달라질 수 있다.
- Cross-attention에서는 예를 들어 디코더가 Q를, 인코더가 K와 V를 제공한다. L과 S가 달라도 된다.
- 이 과제는 마스크와 dropout 없이 구현한다. 면접에서는 입력 축 순서, cross-attention 지원 여부, 마스크 요구사항을 먼저 확인한다.

## 2. 종이에 먼저 적을 shape

예시는 B=2, L=6, S=7, D=32, H=4, d=8이다. 두 길이를 다르게 두면 어느 축이 사라지는지 잘 보인다.

| 단계 | 일반형 | 예시 |
|---|---|---|
| W_q(Q) | B × L × D | 2 × 6 × 32 |
| W_k(K), W_v(V) 각각 | B × S × D | 2 × 7 × 32 |
| q의 마지막 축 분리 | B × L × H × d | 2 × 6 × 4 × 8 |
| q의 head 축 이동 | B × H × L × d | 2 × 4 × 6 × 8 |
| k, v 각각 | B × H × S × d | 2 × 4 × 7 × 8 |
| q @ kᵀ 및 softmax 결과 | B × H × L × S | 2 × 4 × 6 × 7 |
| weights @ v | B × H × L × d | 2 × 4 × 6 × 8 |
| head 축을 원위치로 이동 | B × L × H × d | 2 × 6 × 4 × 8 |
| concat 및 W_o 출력 | B × L × D | 2 × 6 × 32 |

행렬곱은 마지막 두 축에서 일어난다. 배치와 head를 고정하면 **[6, 8] @ [8, 7] → [6, 7]**, 이어서 **[6, 7] @ [7, 8] → [6, 8]**이다. 각 query가 7개 위치를 얼마나 참고할지 결정하고, 그 비율로 7개 value를 더해서 8차원 벡터를 얻는다.

## 3. 이전 구현에서 놓친 부분

현재 노트북의 수정된 split과 기존 concat은 서로 역순이다. 이전 코드의 오류는 projection 직후 첫 view에서 생겼다.

~~~python
# 이전 코드
q = q.view(B, H, -1, d)

# 수정한 코드
q = q.view(B, -1, H, d).transpose(1, 2)
~~~

둘 다 [B, H, L, d]가 된다. 무엇이 맞는지 판별하려면 원본에서 **특정 토큰의 특정 head가 가져야 할 값**을 한 번 찍어 보면 된다.

~~~python
import torch

x = torch.arange(12).reshape(1, 3, 4)
wrong = x.view(1, 2, 3, 2)
right = x.view(1, 3, 2, 2).transpose(1, 2)

print(x[0, 0])         # [0, 1, 2, 3]
print(wrong[0, 1, 0])  # [6, 7]
print(right[0, 1, 0])  # [2, 3]
~~~

| 토큰 | 원본 | 이전 head 0 / head 1 | 올바른 head 0 / head 1 |
|---|---|---|---|
| 0 | 0 1 2 3 | 0 1 / 6 7 | 0 1 / 2 3 |
| 1 | 4 5 6 7 | 2 3 / 8 9 | 4 5 / 6 7 |
| 2 | 8 9 10 11 | 4 5 / 10 11 | 8 9 / 10 11 |

원본에서 토큰 0은 처음 네 칸이다. 이 네 칸을 두 덩어리로 자르면 head 1은 [2, 3]을 받는다. 이전 view는 전체 12칸을 먼저 head별로 6칸씩 나눠서 head 1이 [6, 7]부터 시작한다. 이 상태로 attention을 계산하면 서로 다른 토큰의 일부를 같은 위치로 해석한다. 마지막 concat으로는 이미 계산한 attention 가중치를 복구할 수 없다.

정확한 인덱스 관계는 `q[b, h, t, i] == projected_q[b, t, h*d + i]`다. K와 V에도 같은 규칙을 적용한다.

## 4. 면접에서 작성할 코드

노트북의 연산 순서를 따랐다. 아래 예시는 일반적인 PyTorch 모델에 넣을 수 있도록 nn.Module을 상속하고 생성자에서 head 수를 검증한다. 노트북의 일반 클래스도 과제에서 직접 forward를 호출하는 방식으로 동작한다.

~~~python
import math
import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("num_heads must be positive and divide d_model")

        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V):
        B, L, _ = Q.shape
        S = K.size(1)
        H, d = self.num_heads, self.d_k

        q = self.W_q(Q).view(B, L, H, d).transpose(1, 2)
        k = self.W_k(K).view(B, S, H, d).transpose(1, 2)
        v = self.W_v(V).view(B, S, H, d).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        weights = torch.softmax(scores, dim=-1)
        heads = weights @ v
        concat = heads.transpose(1, 2).flatten(2)
        return self.W_o(concat)
~~~

### 연산별로 설명하기

1. **Projection** — Linear는 마지막 축에 작용한다. D → D 한 번으로 모든 head의 출력을 만든다. 각 head는 가중치 행렬에서 서로 다른 출력 행을 사용하고, 각 행은 입력 D개 전체를 볼 수 있다. 기본 bias를 사용하면 네 층의 파라미터 수는 4D² + 4D다. bias 사용 여부는 모델 설계에 따라 달라진다.
2. **두 종류의 transpose** — transpose(1, 2)는 토큰과 head의 위치를 바꾼다. k.transpose(-2, -1)는 각 head 안에서 [S, d]를 [d, S]로 바꿔 모든 query와 key의 내적을 만든다.
3. **Scaling** — q와 k의 각 성분이 독립이고 평균 0, 분산 1이라고 근사하면 내적은 분산 1인 항 d개의 합이다. 분산은 d, 표준편차는 √d다. √d로 나누면 점수의 크기가 안정돼 softmax가 지나치게 뾰족해지고 기울기가 작아지는 현상을 줄인다.
4. **Softmax** — 각 query가 참고할 key들의 비율을 구하므로 마지막 S축에 적용한다. 마스크와 dropout이 없는 여기서는 각 행의 합이 약 1이다. 가중치가 [0.25, 0.75]이고 두 value가 [2, 0], [0, 4]이면 결과는 [0.5, 3]이다.
5. **Concat** — [2, 4, 6, 8]에서 transpose(1, 2)를 하면 [2, 6, 4, 8]이다. flatten(2)는 0부터 센 2번 축부터 끝까지 합쳐 [2, 6, 32]를 만든다. 각 토큰에서 head 0의 8개, head 1의 8개 순으로 이어진다. 기존 permute(0, 2, 1, 3)도 같은 변환이다.
6. **Output projection** — concat만으로 이미 D차원이다. W_o는 각 토큰에서 여러 head의 특징을 학습 가능한 방식으로 섞는다. 토큰 간 정보 교환은 앞의 attention에서 일어난다.

### Concat을 구현하는 네 가지 방법

입력은 `heads = weights @ v`이고 shape은 [B, H, L, d]다. 네 방법 모두 [B, L, H*d]를 만든다. **L은 query 길이**다. Cross-attention에서 여기에 key 길이 S를 넣으면 안 된다.

~~~python
B, H, L, d = heads.shape

# 1. 메모리 배치를 명시하고 view로 합치기
by_token = heads.transpose(1, 2)  # [B, L, H, d]
out_view = by_token.contiguous().view(B, L, H * d)

# 2. 원하는 출력 shape을 직접 지정하기
out_reshape = by_token.reshape(B, L, H * d)

# 3. 2번 축부터 끝까지 합치기 (현재 노트북 방식)
out_flatten = by_token.flatten(2)

# 4. 원래 텐서에서 head를 하나씩 꺼내 마지막 축으로 연결하기
per_head = heads.unbind(dim=1)  # [B, L, d] 텐서 H개가 담긴 튜플
out_cat = torch.cat(per_head, dim=-1)
~~~

실제 풀이에서는 한 가지만 선택한다. 1~3번은 `by_token`을 공유하고, 4번은 원래 `heads`에서 바로 시작한다. 마지막에는 선택한 결과를 `self.W_o`에 넣는다.

| 면접에서 설명할 내용 | 선택 | 이유 |
|---|---|---|
| transpose 후 view가 실패하는 이유 | contiguous + view | 메모리 배치를 정리하는 시점이 코드에 드러난다. |
| 출력 shape | reshape | B, L을 유지하고 H와 d를 곱하는 게 보인다. |
| 어떤 축을 합치는지 | flatten | 앞의 두 축을 두고 나머지를 합친다. |
| 수식의 Concat | unbind + cat | head별 출력을 직접 이어 붙인다. |

**4번은 왜 transpose가 필요 없을까?** `unbind(dim=1)`은 head 축을 따라 텐서를 꺼내면서 그 축을 제거한다. H=2라면 아래와 같다.

~~~python
head0, head1 = heads.unbind(dim=1)
concat = torch.cat([head0, head1], dim=-1)
# concat[b, t] = [head0[b, t]의 모든 값, head1[b, t]의 모든 값]
~~~

예를 들어 같은 query에서 두 head가 각각 [1, 2]와 [7, 8]을 출력하면 결과는 [1, 2, 7, 8]이다. `torch.stack([head0, head1], dim=2)`는 새 축을 만들어 [B, L, 2, d]가 된다. 이 경우에는 다시 마지막 두 축을 합쳐야 한다.

**직접 검산하기** — 어느 방법을 쓰든 `concat[b, t, h*d:(h+1)*d]`가 `heads[b, h, t]`와 같아야 한다. 예를 들어 H=4, d=8이면 두 번째 head는 각 토큰의 8~15번 칸에 들어간다. `heads.reshape(B, L, H*d)`처럼 축 이동을 생략하면 3절에서 본 split 오류가 병합 단계에서 다시 생긴다.

### 메모리와 stride

연속적인 [2, 4, 6, 8] 텐서의 stride는 (192, 48, 8, 1)이다. transpose 후에는 (192, 8, 48, 1)이 된다. 같은 토큰에서 다음 head로 가려면 48칸을 이동해야 한다. head 안에서는 1칸씩 이동하므로 이 두 축을 일정한 간격의 한 축으로 바로 볼 수 없다.

- view는 기존 stride로 표현할 수 있는 shape만 허용한다. 비연속 텐서도 일부 view는 가능하다.
- transpose와 permute는 저장소를 공유하면서 축과 stride를 바꾼다.
- flatten과 reshape는 가능하면 저장소를 공유하고 필요하면 복사한다. 위 stride 예시에서 flatten(2)는 복사한다.
- `heads.transpose(1, 2).contiguous().view(B, L, H*d)`도 같은 값이다. contiguous()는 필요할 때 현재 논리적 순서대로 데이터를 연속 배치한다.

## 5. 검증과 추가 질문 대비

- **분리와 병합만 검사** — 위 숫자 예시에서 `torch.equal(right.transpose(1, 2).flatten(2), x)`가 True여야 한다. 중간에 attention을 넣으면 값이 달라진다.
- **수치 검사** — Q와 K를 projection 이후 모두 0으로 두면 모든 점수가 0이다. 각 head 출력은 모든 query에서 해당 head의 V 평균이어야 한다. 입력만 0으로 만들면 Linear의 bias가 남을 수 있다.
- **Cross-attention** — Q 길이 3, K/V 길이 7이면 점수는 [B, H, 3, 7], 출력은 [B, 3, D]다. 길이를 명시하면 같은 길이를 잘못 재사용하는 실수를 찾기 쉽다.
- **학습 가능성** — loss.backward() 후 입력과 projection 가중치에 gradient가 생기는지 확인한다. nn.Module을 상속하면 하위 레이어가 등록되어 parameters(), state_dict(), to()를 사용할 수 있다.
- **마스크 확장** — softmax 전에 허용하지 않는 점수를 음의 무한대로 채운다. 일반적인 causal self-attention은 미래 위치를 가린다. 패딩 마스크는 배치별 무효 key를 가린다. 한 행 전체가 가려지면 일반 softmax에서 NaN이 생길 수 있어 출력 규칙을 정해야 한다.
- **복잡도** — 두 attention 행렬곱의 시간은 O(BLSD), 점수 텐서는 O(BHLS) 공간이다. 네 projection 시간은 O(B(L+S)D²)이다. L=S=N이면 attention 시간은 O(BN²D)다. D가 고정이면 H가 늘 때 d가 줄어 행렬곱의 총 연산량은 비슷하지만, 이 구현에서 저장하는 점수 개수는 H에 비례한다.

## 6. 영어 라이브 코딩 스크립트

### 시작할 때

> Before I start, can I confirm that the inputs are batch-first and that queries can have a different sequence length from keys and values? Do we need masking or dropout?

> I’ll use L for the query length and S for the key length. Each query produces one output vector, so I expect the result to have shape batch by L by D.

### 생성자와 head 분리

> I’ll check that the model dimension is divisible by the number of heads. Then I’ll define four linear layers. The first three produce queries, keys, and values. The last one mixes the head outputs.

> Let me walk through one token. With a model dimension of 32 and four heads, I split its 32 projected features into four groups of eight. That gives me batch, sequence, heads, and head dimension. Now I swap the middle axes so I can process all heads in parallel.

### Attention 계산

> For a single head, Q has shape L by d and K has shape S by d. I transpose K and multiply to get an L by S matrix. Each row contains one query’s scores against all keys.

> I divide by the square root of the head dimension to keep the scores on a stable scale. Then I apply softmax across the keys. Multiplying those weights by V gives me one weighted sum per query.

### 병합과 검증

> I have four eight-dimensional vectors per query. I want one 32-dimensional vector, so I’ll swap the head and query axes and flatten the last two dimensions. Then I’ll apply the output projection.

다른 방식으로 구현할 때는 위 설명을 다음 중 하나로 바꿔 말하면 된다.

- **contiguous + view** — “I’ll move the head axis next to the feature axis. The strides after this transpose don’t let me merge those axes with view directly, so I’ll call contiguous first. Then I’ll use view to get one vector per query.”
- **reshape** — “After the transpose, I’ll reshape the tensor to keep the batch and query dimensions and merge the last two. Reshape will copy the data if the strides require it.”
- **unbind + cat** — “I can also take the heads apart with unbind. Each tensor now has one vector per query. I’ll concatenate those tensors along the feature axis and pass the result through the output projection.”

> I’ll test this with three queries and seven keys. I expect a three-by-seven score matrix per head and three output vectors per example. I’ll also check a small example with consecutive integers, since a wrong reshape can still give me the expected shape.

### 실수를 발견했을 때

> I see the issue. I reshaped directly into heads first, so the second head starts halfway through the sequence. For token zero, I expected the second head to get two and three, but it got six and seven. I’ll split the feature dimension first, then transpose the sequence and head axes. Let me rerun that example.

## 7. 영어 실전 Q&A

**Q. Why use multiple heads?**

> Each head learns its own projections and computes its own attention weights. That lets the same query draw information from different positions in different feature spaces.

**Q. Does each head only see eight input features?**

> Each head produces eight features in this example. Every one of those features can depend on all 32 input features because we apply a dense projection before splitting.

**Q. Why can’t you just reshape directly to B, H, L, d?**

> The projected features for one token are adjacent in memory. I need to split that block into heads first. A direct reshape would group consecutive chunks of the sequence into heads and change which features belong to each token.

**Q. Why divide by the square root of d instead of D?**

> A single dot product sums d terms. Under the usual independence and unit-variance assumptions, its standard deviation grows like the square root of d. Scaling by that amount helps keep softmax from saturating.

**Q. Why softmax over the last dimension?**

> The last dimension indexes keys. For each query, I want a distribution over the positions it can attend to. Normalizing over queries would make different queries compete for each key.

**Q. Why does the output follow the query length?**

> Each row of the attention matrix corresponds to one query. Multiplying by V sums over the key positions and preserves the query rows.

**Q. What’s the difference between attention weights and the attention output?**

> The weights tell me how much each position contributes. The output is the actual vector I get by combining the values with those weights.

**Q. Could you concatenate the heads without a transpose?**

> Yes. I can unbind along the head axis and concatenate the resulting tensors along the last axis. Each tensor already has shape B by L by d, so corresponding query positions line up.

**Q. Why use cat instead of stack here?**

> Cat extends the existing feature dimension. Stack introduces a new axis, so I’d still have to merge the head and feature dimensions afterward.

**Q. Can I skip the transpose if I use reshape?**

> In the heads-first layout, a direct reshape would put features from different queries into the same output vector. I need to put the axes in the right order first. Reshape can handle the memory layout, but it can’t infer which axis represents a query.

**Q. Which version would you choose in an interview?**

> I’d use transpose followed by flatten here because it shows exactly which axes I’m merging. If you’d like to see how the memory layout matters, I can write the same operation with contiguous and view.

**Q. Does flatten always copy the tensor?**

> It depends on the strides. If the merged dimensions can be represented as a view, flatten can share storage. Otherwise it copies. In this layout, moving the heads back usually makes a copy necessary.

**Q. Why do we need an output projection if concatenation already gives us D features?**

> Concatenation places the head outputs side by side. The output projection learns how to combine features across heads at each position.

**Q. Would you include biases?**

> I’d follow the model specification. Here I’m using the default bias in Linear. If the target architecture uses bias-free projections, I’d set bias to false.

**Q. How would you add a causal mask?**

> For standard self-attention, I’d mask positions above the diagonal before softmax by setting their scores to negative infinity. I’d also check whether any query can have all its keys masked.

**Q. How would you test numerical correctness without a reference implementation?**

> I’d set the projected queries and keys to zero. That makes the weights uniform, so every query should return the mean of the projected values in each head before the output projection.

**Q. What’s the bottleneck for long sequences?**

> In this implementation, each head materializes an N-by-N score matrix for self-attention. Doubling the sequence length quadruples the number of scores. A memory-efficient attention kernel can avoid storing the full matrix.

## Complexity & optimization · 영어로 말하기

L = S = N, B·H·D 고정. 투영 O(BND²), attention O(BN²D), 중간 공간 O(BND + BHN²).

**수식 읽기**　`O(N²)` → “big O of N squared” (빅 오 어브 엔 스퀘어드)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Time is quadratic in sequence length. | 타임 이즈 / 콰드래틱 인 시퀀스 렝쓰 |
| Each head stores a square matrix of scores. | 이치 헤드 스토어즈 / 어 스퀘어 메이트릭스 어브 스코어즈 |
| I’d process scores in blocks to cut peak memory. | 아이드 프로세스 스코어즈 인 블락스 / 투 컷 피크 메머리 |

## 8. 면접 직전 20초 요약

> I project Q, K, and V, split each token’s features into heads, and move the head axis forward. Each query scores all keys, then takes a weighted sum of values. Finally, I move the heads back, concatenate them per query, and apply the output projection.

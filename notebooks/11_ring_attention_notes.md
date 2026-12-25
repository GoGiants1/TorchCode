# 11 심화 · Ring Attention 면접 노트

[Sliding Window](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/11_sliding_window_notes.md)에서 **어떤 토큰을 볼 수 있는가**를 정했다. Ring Attention에서 풀 문제는 **다른 GPU에 있는 토큰까지 어떻게 계산에 참여시킬 것인가**다. 링에서 마지막 장치와 첫 장치가 연결되어도 문장의 끝과 시작이 이웃이 되지는 않는다.

| 면접관이 묻는 것 | 결정할 것 | 예시 |
|---|---|---|
| Which keys can a query see? | 허용 위치 | 양방향 전체, causal, sliding window |
| How do you avoid storing all the scores? | 장치 내부의 타일 계산과 정규화 | [FlashAttention](https://arxiv.org/abs/2205.14135) |
| How do you split a long sequence across GPUs? | 토큰 배치와 장치 간 통신 | [Ring Attention](https://arxiv.org/pdf/2310.01889) |

세 가지를 함께 쓸 수 있다. 아래는 직접 만든 영어 모의 면접 세 문제다. 먼저 질문만 읽고 풀어 본 뒤 스크립트와 비교하자. 4절에는 관련 공개 문제와 추가 연습을 모았다.

## 1. Warm-up · Merge two attention blocks

**Prompt (10 minutes)**

> A single query attends to two disjoint KV blocks. Each block returns a normalized output vector and the log-sum-exp of its scaled logits. Implement a numerically stable merge without reading the logits again. Explain why averaging the outputs fails. Assume each block has at least one valid key.

### 손으로 풀기

한 행에서 블록 A의 점수는 [0, 0], V는 [2, 4]다. 블록 B의 점수는 [ln 6], V는 [7]이다.

| 블록 | exp(점수)의 합 Z | 가중합 분자 | 블록 출력 |
|---|---:|---:|---:|
| A | 2 | 6 | 3 |
| B | 6 | 42 | 7 |
| 전체 | 8 | 48 | **6** |

단순 평균은 5다. 토큰 수로 가중해도 13/3이 된다. 필요한 가중치는 **각 블록이 전체 softmax 분모에서 차지하는 비율**이다.

블록 출력이 O이고 L = log Z라면 합친 로그 분모는 L = log(exp(Lₐ) + exp(Lᵦ))이다. 각 출력에 exp(Lₐ − L), exp(Lᵦ − L)를 곱하면 원래 분모가 약분된다. [Online normalizer](https://arxiv.org/abs/1805.02867)의 재스케일링을 로그 공간에서 표현한 방식이다.

```python
import torch

def merge_attention(out_a, lse_a, out_b, lse_b):
    # out: (..., Dv), lse: (..., 1)
    lse = torch.logaddexp(lse_a, lse_b)
    out = (lse_a - lse).exp() * out_a + (lse_b - lse).exp() * out_b
    return out, lse
```

**English script**

> Each local softmax sums to one, so the two outputs alone don’t tell me how much weight each block deserves. I’ll keep one extra number per query per block, the log of its softmax denominator. I combine the two logs with logaddexp. Then I subtract the combined log from each local log and exponentiate. Those two weights sum to one. In this example the second block has three quarters of the mass, so the answer is six.

**Follow-up — What if a block has no valid keys?**

> I’d skip an empty block. For a partially empty tile I’d handle empty rows separately. A softmax over only negative infinities can produce NaNs, and multiplying a NaN by zero won’t fix it.

## 2. Coding · Simulate Ring Attention in PyTorch

**Prompt (30 minutes)**

> Implement `ring_attention(q, k, v, p, causal=False)` on one device. Simulate p ranks with equal contiguous sequence shards. Q and K have shape (B, N, D), and V has shape (B, N, Dv). Assume positive dimensions, N divisible by p, finite float32 inputs with finite scores, and no dropout.
>
> Keep each query shard stationary. Each rank sends its current KV shard to its next neighbor and receives from its previous neighbor. Process one shard pair at a time. Do not gather all keys, concatenate score tiles, or call a fused attention API. Return outputs in the original token order. Match dense attention for both bidirectional and causal masks.

### 손으로 한 바퀴 돌리기

N=8, P=4, 장치당 토큰 수 S=N/P=2다. 장치 번호를 rank라고 부른다. 아래 숫자는 **현재 K/V의 원래 소유자**다. Q의 소유자는 열마다 고정된다.

| Step | Rank 0 · Q[0,1] | Rank 1 · Q[2,3] | Rank 2 · Q[4,5] | Rank 3 · Q[6,7] |
|---|---:|---:|---:|---:|
| 0 | 0 | 1 | 2 | 3 |
| 1 | 3 | 0 | 1 | 2 |
| 2 | 2 | 3 | 0 | 1 |
| 3 | 1 | 2 | 3 | 0 |

rank r이 step t에서 받는 블록은 `(r - t) % P`다. 각 열에 모든 번호가 정확히 한 번씩 등장한다. 첫 블록은 이미 있으므로 forward에서 원본 복귀가 필요 없다면 **P번 계산 기회, P−1번 교환**이다.

**Causal이면 rank 1의 열을 읽어 보자.** 첫 블록에서는 query 2가 key 2만, query 3이 key 2와 3을 본다. 다음 블록 [0,1]은 둘 다 전부 본다. 나머지 [6,7], [4,5]는 전부 미래다. 모든 블록에 똑같이 하삼각 마스크를 씌우면 query 2가 과거 key 1을 잃는다.

### 풀이 A · 면접에서 짧게 작성하기

1번의 `merge_attention`을 먼저 실행한다. 아래 코드는 rank를 순차 실행하며 인덱싱으로 통신을 모사한다. 실제 통신이나 병렬 실행은 없다. causal 분기는 시간순으로 같은 크기의 연속 블록을 배치했을 때 성립한다.

```python
import math
import torch

def ring_attention(q, k, v, p, causal=False):
    _, n, d = q.shape
    size = n // p
    qs, ks, vs = (x.split(size, dim=1) for x in (q, k, v))
    outputs = []
    for rank, qr in enumerate(qs):
        for step in range(p):
            owner = (rank - step) % p
            if causal and owner > rank:
                continue
            scores = (qr @ ks[owner].transpose(-2, -1)) / math.sqrt(d)
            if causal and owner == rank:
                future = torch.ones(size, size, device=q.device, dtype=torch.bool).triu(1)
                scores = scores.masked_fill(future, -torch.inf)

            block_lse = torch.logsumexp(scores, dim=-1, keepdim=True)
            block_out = scores.softmax(dim=-1) @ vs[owner]
            if step == 0:
                out, lse = block_out, block_lse
            else:
                out, lse = merge_attention(out, lse, block_out, block_lse)
        outputs.append(out)
    return torch.cat(outputs, dim=1)
```

첫 단계는 자기 블록이다. 자기 자신을 허용하므로 모든 행에 유효한 Key가 있다. 마지막 `cat`은 서로 다른 Query의 **완성된 출력**을 원래 순서대로 붙인다. 한 Query의 여러 부분 출력은 반드시 분모를 고려해 합친다.

### 풀이 B · 면접관이 softmax까지 직접 구현하라고 하면

[25번 Flash Attention](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/25_flash_attention.ipynb)과 연결되는 부분이다. 지금까지 처리한 한 행의 최대 점수 m, 분모 ℓ, 정규화 전 벡터 a를 유지한다. 아래 s는 새 블록의 점수 행이다.

```text
m_new = max(m, max(s))
alpha = exp(m - m_new)
w     = exp(s - m_new)
ℓ_new = alpha * ℓ + sum(w)
a_new = alpha * a + w @ V_block
output = a_final / ℓ_final
```

이전 항 하나를 다시 쓰면 exp(x − m_new) = exp(x − m) × exp(m − m_new)다. 그래서 **분자와 분모 양쪽**에 alpha가 붙는다. 첫 유효 블록 전에는 m=−∞, ℓ=0, a=0으로 두고 비어 있는 행은 건너뛴다. 풀이 A와의 관계는 LSE = m + log ℓ, O = a / ℓ이다. 저정밀 입력을 쓸 때는 이 누적 상태를 FP32로 유지하는 편이 안전하다.

### 정답 검증

아래 코드는 위 두 Python 블록에 이어서 실행한다. 검증용 기준 구현에서만 전체 attention API를 사용한다. 같은 임의의 upstream gradient로 Q, K, V의 미분값까지 비교한다.

```python
from torch.nn.functional import scaled_dot_product_attention

torch.manual_seed(11)
q, k, v = [torch.randn(2, 12, d, requires_grad=True) for d in (8, 8, 5)]
g = torch.randn_like(v)
for causal in (False, True):
    ref = scaled_dot_product_attention(q, k, v, is_causal=causal)
    expected = torch.autograd.grad(ref, (q, k, v), g)
    for p in (1, 2, 3, 4, 12):
        actual = ring_attention(q, k, v, p, causal)
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
        grads = torch.autograd.grad(actual, (q, k, v), g)
        for got, want in zip(grads, expected):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
```

**English script**

> I’ll start with one rank. Its queries stay local. At step zero it processes its own keys and values. At each subsequent step it receives a block from the previous rank. After P steps, each query has seen every eligible key exactly once.
>
> For every block I keep the output and a log normalizer per query. I merge them using the fraction of total softmax mass contributed by each block. That gives the same mathematical result as dense attention, up to floating-point rounding.
>
> For causal attention, I compare the original block positions. Earlier blocks are fully visible, the local block needs a triangular mask, and later blocks contribute nothing. In a real ring I’d still forward those blocks because another rank may need them.
>
> I’ll compare both outputs and gradients against dense attention. One rank checks the base case. One token per rank makes indexing errors easy to spot.

## 3. Systems design · Move from the simulator to GPUs

**Prompt (20 minutes)**

> Design the forward and backward passes for a long sequence distributed over P GPUs. Describe buffer ownership, communication overlap, per-rank memory and traffic, and the effect of causal masking. What would you measure before claiming that communication is hidden?

### 통신 순서와 버퍼 수명

[원 논문 §2–3](https://arxiv.org/pdf/2310.01889)과 [공개 구현의 forward/backward](https://github.com/zhuzilin/ring-flash-attention/blob/main/ring_flash_attn/ring_flash_attn.py)를 함께 읽자. 다음은 전체 장치가 동일한 순서로 수행할 의사 코드다.

```text
current = local KV
for step in 0 .. P-1:
    if step < P-1:
        post receive from previous rank into next buffer
        post send of current buffer to next rank
    compute eligible attention tiles using current
    if step < P-1:
        wait for receive before reading next
        wait for send and local reads before reusing current storage
        swap current and next
```

- **왜 버퍼가 두 개인가?** 지금 계산 중인 KV를 다음 수신이 덮어쓰지 않게 한다. 실제 비동기 실행에서는 스트림 간 완료 이벤트도 맞춰야 한다.
- **왜 미래 블록도 전송하나?** 계산 생략과 통신 생략은 별개의 결정이다. 한쪽만 송수신을 생략하면 상대 rank가 기다릴 수 있다.
- **Backward는 누가 합치나?** 각 Q 소유자가 모든 블록의 dQ 기여를 합친다. 같은 KV를 여러 rank가 사용하므로 dK, dV는 각 rank의 기여를 누적해 원래 KV 소유자에게 돌려준다. 메모리를 줄이려면 저장한 전역 행별 LSE로 타일 확률 exp(scores − LSE)를 재계산한다. 위 시뮬레이터의 autograd는 이 분산 통신을 검증하지 않는다.

### 비용을 숫자로 설명하기

단일 헤드, Dv=D, 원소당 b바이트, 양방향 forward 기준이다. S=N/P다.

| 항목 | Rank당 비용 | 이유 |
|---|---|---|
| 두 행렬곱 | 약 4 B S N D FLOPs | multiply-add를 2 FLOPs로 계산 |
| KV 송신 | 2 B S D b (P−1) bytes | 수신도 같은 양이며 별도 계산 |
| 로컬 Q/K/V, 출력과 KV 버퍼 | O(B S D) | 버퍼 개수는 상수 |
| 풀이 A의 한 점수 블록 | O(B S²) | 더 작은 타일로 쪼개면 임시 공간 감소 |

예를 들어 B=1, N=8192, P=4, D=128, b=2이면 S=2048이다. 한 번 보내는 K와 V는 합쳐서 1 MiB다. rank당 총 3 MiB를 보내고 3 MiB를 받는다. 전체 연산량은 여전히 O(B N² D)다. 시뮬레이터는 모든 입력을 한 장치에 보유하고 autograd가 중간값을 저장할 수 있어 위 분산 메모리 수치를 그대로 기대할 수 없다.

**통신이 가려지는 조건**은 한 단계 계산 시간과 전송 시간을 비교하면 보인다. 실제로 동시 실행되고 계산이 전송보다 길어야 전송 대기의 대부분을 숨길 수 있다. N을 고정하고 P를 늘리면 한 단계의 연산량은 S²에, 메시지 크기는 S에 비례한다. 작은 블록에서는 통신 지연이 더 두드러진다. 프로파일러에서 가장 느린 rank의 타임라인, 송수신 대기 시간, 동시 실행 여부를 확인한다.

### Causal 부하 불균형

N=8, P=4일 때 순서대로 두 토큰씩 배정하면 유효한 query-key 쌍은 rank별로 3, 7, 11, 15개다. 양끝을 묶어 [0,7], [1,6], [2,5], [3,4]로 나누면 각각 9개다. 실제 커널 시간은 타일 모양과 전송에도 좌우된다. [Zigzag 배치 논의](https://github.com/zhuzilin/ring-flash-attention/issues/2)와 [Striped Attention 논문](https://arxiv.org/abs/2311.09431)은 서로 다른 배치로 이 문제를 다룬다. 재배치 후에는 rank 번호만으로 과거와 미래를 판정할 수 없다. 원래 위치를 보존해야 한다.

**English script**

> I’d shard the sequence evenly and use two KV buffers per rank. While the attention kernel reads the current buffer, I’d send that block forward and receive the next one into separate storage. I’d wait before reading the new buffer or overwriting the old one.
>
> The main trade-off is that each rank stores a fraction of the context but still processes the full key sequence for dense attention. With a fixed sequence length, adding ranks shrinks compute per step faster than it shrinks the message. I’d check a timeline for exposed communication on the slowest rank.
>
> In backward, each rank accumulates its own query gradients. Key and value gradients need contributions from all the ranks that used them. I’d accumulate those contributions and return them to the original owner.
>
> For causal training, late queries have more work. I’d try pairing early and late chunks, preserve their global positions, and benchmark the busiest rank again.

## Complexity & optimization · 영어로 말하기

분산 순전파, S = N/P. rank당 연산 O(BNSD), 로컬 공간 O(BSD + BS²), 전체 연산 O(BN²D).

**수식 읽기**　`O(N²/P)` → “big O of N squared over P” (빅 오 어브 엔 스퀘어드 오버 피)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| With P ranks, each rank handles N squared over P pairs per sample. | 위드 피 랭크스 / 이치 랭크 핸들즈 엔 스퀘어드 오버 피 페어즈 / 퍼 샘플 |
| I keep one score block in memory at a time. | 아이 킵 원 스코어 블락 / 인 메머리 앳 어 타임 |
| I’d transfer the next block while computing on the current one. | 아이드 트랜스퍼 더 넥스트 블락 / 와일 컴퓨팅 온 더 커런트 원 |

## 4. 관련 공개 문제와 추가 연습

### 실제 공개 과제와 저장소 문제

아래 영어 문장은 연습용으로 다시 쓴 문제 요약이다. 출처는 공개 과제의 테스트와 이 저장소의 노트북이다. 기업 면접 기출 여부는 확인되지 않았다.

| 순서 | 출처 | Practice prompt | 확인할 기준 |
|---|---|---|---|
| 1 | [Stanford CS336 A1 · attention tests](https://github.com/stanford-cs336/assignment1-basics/blob/main/tests/test_model.py#L52-L69) | Implement masked scaled dot-product attention with arbitrary leading dimensions. | 3D와 4D에서 마지막 축 정규화 |
| 2 | [TorchCode 11](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/11_sliding_window.ipynb) | Restrict attention to a symmetric radius without changing the output shape. | w=0, 양끝, 큰 w |
| 3 | [TorchCode 25](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/25_flash_attention.ipynb) | Stream KV tiles and match dense attention even when the last tile is shorter. | N=7, tile=3과 타일 크기 불변성 |
| 4 | [Stanford CS336 A2 · FlashAttention tests](https://github.com/stanford-cs336/assignment2-systems/blob/main/tests/test_attention.py#L56-L96) | Implement a tiled forward pass and verify the backward pass against a reference. | PyTorch와 Triton 테스트 구분, 출력과 미분 |
| 5 | [TorchCode 14](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/14_kv_cache.ipynb) | Reuse past keys and values during autoregressive decoding. | 과거 KV 재사용과 rank 간 KV 이동의 차이 |
| 6 | [TorchCode 10](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/10_gqa.ipynb) | Share KV heads across groups of query heads. | KV를 전송 전에 반복하면 통신량이 어떻게 달라지는가? |

커널 구현까지 공부하려면 [Triton Fused Attention 튜토리얼](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)에서 타일별 최대값과 분모를 갱신하는 부분을 풀이 B와 비교하자.

### 추가 모의 면접 · 영어 질문과 답변

**Q1. Combine causal sliding windows with the ring. Which KV blocks can you skip?**

> For a query block spanning inclusive positions a through b, the union of visible keys runs from max of zero and a minus w through b. I can skip computation for a KV block entirely outside that interval. Inside it, I still check each pair using global positions. I’d keep the original communication schedule until I have a coordinated alternative.

손으로 검증할 사례는 Q=[4,5], w=1이다. K=[2,3]에서 key 3은 query 4만 볼 수 있다. 이 타일의 query 5 행은 비어 있으므로 풀이 A의 블록별 softmax를 그대로 쓰면 NaN이 생긴다.

**Q2. The sequence has ten tokens and three ranks. How would you handle it?**

> I could pad to twelve and send four slots per rank. I’d exclude padded keys from normalization and discard padded query outputs. I’d also guard any fully masked rows. Another option is to exchange exact block lengths and use matching receive buffers.

**Q3. What changes if the model uses grouped-query attention?**

> I’d send the compact key and value heads. With 32 query heads and 8 KV heads of equal width, that payload is one quarter of the expanded version. Each query head still computes its own scores.

**Q4. Why not all-gather K and V once?**

> An all-gather gives every rank the full KV sequence and makes the local attention call straightforward. If that fits, I’d benchmark it. The ring lets me consume blocks as they arrive and bound the live KV buffers. Both approaches can move similar amounts of data.

**Q5. How does Ring Attention differ from DeepSpeed-Ulysses?**

> In the ring, local queries consume a stream of KV blocks. Ulysses uses all-to-all communication to turn sequence shards into head shards. Each rank then handles the full sequence for a subset of heads. I’d check the available head count and the network topology before choosing.

[DeepSpeed-Ulysses 논문](https://arxiv.org/abs/2309.14509)에서 attention 전후의 all-to-all을 확인할 수 있다.

**Q6. Suppose you have a single decoding query and a sharded KV cache. Would you rotate the whole cache?**

> I’d consider sending the small query to the cache shards instead. Each shard can compute a local output and log normalizer. I can merge those summaries using the same rule as in the warm-up. I’d measure the reduction latency for the actual batch size.

### 면접 직전 20초 복습

> I keep queries local, circulate keys and values, and merge each block using its share of the softmax denominator. For causal attention, I use original token positions. The ring distributes memory and work, but exact dense attention still has quadratic total compute.

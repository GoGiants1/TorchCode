# 14 · KV Cache Attention 면접 노트

[14번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/14_kv_cache.ipynb) · [저장소 모범 풀이](https://github.com/GoGiants1/TorchCode/blob/master/solutions/14_kv_cache_solution.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/kv_cache.py)

**Q는 이번에 답을 구할 토큰만, K와 V는 그 토큰이 참고할 전체 이력을 담는다.** 그래서 K와 V만 각각 시간 순서로 이어 붙인다. 한 토큰씩 생성할 때는 전체 causal attention의 마지막 행만 계산한다.

## 1. 한국어로 먼저 이해하기

면접에서는 먼저 “캐시가 있을 때도 여러 토큰이 한꺼번에 들어올 수 있나요?”라고 확인한다. 원문에서 `x`는 새 토큰 묶음이다. 채점은 캐시가 있을 때 한 토큰씩만 넣는다. 저장소 모범 풀이는 여러 토큰도 처리한다.

배치 크기 `B`, 헤드 수 `H`, 모델 차원 `D`, 헤드 차원 `d_k = D // H`로 두고 `D % H == 0`을 가정한다. 과거 길이는 `P`, 새 길이는 `S`, 전체 길이는 `T = P + S`다.

| 텐서 | 일반 shape | 과거 4개에 새 토큰 1개, B=1, H=4, D=64 |
|---|---|---|
| 입력 x와 출력 | (B, S, D) | (1, 1, 64) |
| Q, K_new, V_new 각각 | (B, H, S, d_k) | (1, 4, 1, 16) |
| K_past, V_past 각각 | (B, H, P, d_k) | (1, 4, 4, 16) |
| 반환할 K_all, V_all 각각 | (B, H, T, d_k) | (1, 4, 5, 16) |
| scores와 weights | (B, H, S, T) | (1, 4, 1, 5) |

### 한 행을 손으로 계산해 보기

헤드 하나에서 `d_k=1`이고 과거 두 토큰의 K는 `[1, 2]`, V는 `[3, 6]`이다. 새 토큰의 Q가 0, K가 4, V가 9라면 다음과 같다.

```text
K_all = [1, 2, 4]       V_all = [3, 6, 9]
scores = 0 × [1, 2, 4] / √1 = [0, 0, 0]
weights = softmax(scores) = [1/3, 1/3, 1/3]
헤드 출력 = (3 + 6 + 9) / 3 = 6
```

새 V까지 포함해야 자기 자신도 볼 수 있다. 과거 Q는 이미 계산한 두 행에만 쓰였으므로 다시 가져올 필요가 없다. 과거 행은 causal mask 덕분에 미래 토큰을 추가해도 결과가 바뀌지 않는다.

### 마스크를 언제 생략할 수 있을까?

행은 새 query, 열은 전체 key다. 아래에서 ○는 허용, ×는 차단이다.

```text
prefill (P=0, S=3)       decode (P=2, S=1)       추가 연습 (P=2, S=2)
      t0 t1 t2                 t0 t1 t2                t0 t1 t2 t3
t0     ○  ×  ×           t2     ○  ○  ○          t2     ○  ○  ○  ×
t1     ○  ○  ×                                   t3     ○  ○  ○  ○
t2     ○  ○  ○
```

가운데는 왼쪽의 마지막 행과 같다. 미래 key가 없으므로 마스크를 생략한다. 오른쪽은 캐시가 있어도 t2가 t3을 보면 안 된다.

새 묶음의 로컬 행 번호 `i`는 전체 위치 `P+i`다. 따라서 열 `j > P+i`를 가린다. 첫 차단 열은 `i+P+1`이므로 `triu(diagonal=P+1)`이다. Prefill에서는 자연스럽게 `triu(1)`이 된다. 캐시가 있을 때 무조건 `triu(1)`을 쓰면 첫 행이 t0만 볼 수 있다.

## 2. concat에서 헷갈린 부분

**이어 붙인 뒤 어느 숫자가 늘어야 하는가?** 헤드로 나눈 뒤에는 세 번째 숫자인 토큰 수만 늘어난다.

```text
축 번호         0   1    2    3
음수 번호      -4  -3   -2   -1
의미            B   H    S   d_k

cached_K       (1,  4,   4,  16)
K_new          (1,  4,   1,  16)
K_all          (1,  4,   5,  16)
```

| 표현 | 의미 |
|---|---|
| `torch.concat((cached_K, K), dim=-2)` | 내 풀이. 뒤에서 두 번째 축을 늘린다. |
| `torch.cat([cache[0], k], dim=2)` | 모범 풀이. 앞에서 세 번째 축으로 같은 연산을 한다. |
| `torch.concatenate([cached_K, K], dim=-2)` | 같은 연산의 또 다른 이름이다. |
| `torch.stack([cached_K, K], dim=2)` | 두 입력의 길이가 4와 1이면 실패한다. 길이가 같아도 새 축이 생겨 5차원이 된다. |
| `torch.cat([out1, out2, out3], dim=1)` | 디버그 셀의 출력은 이미 (B, S, D)다. 여기서 시간 축은 1이다. |

[torch.cat](https://docs.pytorch.org/docs/2.9/generated/torch.cat.html)은 지정한 축을 제외한 크기가 같아야 한다. 첫 인자로 텐서들을 담은 리스트나 튜플 하나를 준다. [torch.stack](https://docs.pytorch.org/docs/2.9/generated/torch.stack.html)은 새 축을 만든다. `dim=-1`로 K를 붙이면 헤드 차원을 늘리려 하므로 길이가 다른 위 예시에서는 오류가 난다.

K와 V는 각각 **과거 → 현재** 순서로 붙인다. K의 j번째 열에서 얻은 가중치가 V의 j번째 값에 곱해진다. 순서를 한쪽만 바꾸면 shape은 맞아도 엉뚱한 값을 읽는다.

### 심화 연습 · 매번 전체를 복사하지 않으려면?

생성할 최대 길이를 알면 [고정 크기 캐시](https://huggingface.co/docs/transformers/en/kv_cache)를 미리 할당하고 새 구간에만 쓸 수 있다. 아래는 추론용 예제다. 실제로는 버퍼와 현재 길이를 호출 사이에 유지하고 V에도 같은 처리를 한다. 원문은 K/V 튜플만 반환하므로 면접 풀이에는 `cat`이 간단하다.

```python
import torch

past = torch.tensor([1., 2.]).view(1, 1, 2, 1)
new = torch.tensor([4.]).view(1, 1, 1, 1)
expected = torch.tensor([1., 2., 4.]).view(1, 1, 3, 1)
for join in (torch.cat, torch.concat, torch.concatenate):
    torch.testing.assert_close(join((past, new), dim=-2), expected)

buf = past.new_empty(1, 1, 8, 1)  # 최대 8개, 처음 한 번만 할당
P, S = past.size(2), new.size(2)
buf[:, :, :P] = past
buf[:, :, P:P+S] = new
used = buf[:, :, :P+S]           # 비어 있는 뒤쪽은 읽지 않는다
torch.testing.assert_close(used, expected)
```

## 3. 수식에서 코드로

`scores = Q @ K_all.transpose(-2, -1) / √d_k`에서 마지막 두 축은 `(S, d_k) @ (d_k, T) → (S, T)`다. 차단할 점수를 음의 무한대로 바꾼 뒤 key 축에 softmax를 적용한다. `weights @ V_all`은 `(S, T) @ (T, d_k) → (S, d_k)`다. 헤드를 합치고 출력 투영을 적용한다.

아래 두 클래스는 각 노트북에서 가져왔다. 같은 이름을 쓰므로 비교 테스트를 위해 정의 직후 별칭을 저장한다.

### 내 풀이 · 채점 5/5

```python
import math
import torch
import torch.nn as nn

class KVCacheAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # Initialize W_q, W_k, W_v, W_o
        self.W_q, self.W_k, self.W_v, self.W_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model), nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor, cache=None):
        # 1. Project Q, K, V from x
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x) # (B, L, D)
        b, l, d = Q.size()
        d_k = d // self.num_heads

        # 2. Reshape to multi-head: (B, num_heads, S, d_k)
        Q = Q.view(b, -1, self.num_heads, d_k).transpose(1, 2)
        K = K.view(b, -1, self.num_heads, d_k).transpose(1, 2)
        V = V.view(b, -1, self.num_heads, d_k).transpose(1, 2)

        # 3. If cache exists, concat new K/V with cached K/V
        if cache:
            # (B, num_heads, L_past, d_k)
            cached_K, cached_V = cache
            K = torch.concat((cached_K, K), dim=-2)
            V = torch.concat((cached_V, V), dim=-2)

        # 4. Compute attention (causal mask needed during prefill)
        attn_score = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
        if cache is None:
            causal_mask = torch.ones(l,l).triu(1).bool()
            attn_score = attn_score.masked_fill(causal_mask, float('-inf'))
        attn_weight = torch.softmax(attn_score, dim=-1)
        O = attn_weight @ V # (B, H, L, D)
        # O = O.transpose(1, 2).flatten(2)
        O = O.transpose(1, 2).reshape(b, l, self.num_heads * d_k)
        output = self.W_o(O)

        # 5. Return (output, (K_all, V_all))
        return (output,(K, V))

MyAttention = KVCacheAttention
```

### 모범 풀이 · 새 토큰이 여러 개여도 처리

```python
import math
import torch
import torch.nn as nn

class KVCacheAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, cache=None):
        B, S_new, _ = x.shape

        q = self.W_q(x).view(B, S_new, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, S_new, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, S_new, self.num_heads, self.d_k).transpose(1, 2)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        new_cache = (k, v)
        S_total = k.shape[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if S_new > 1:
            # Causal mask for prefill: each query position can only attend to
            # positions up to itself in the full sequence
            S_past = S_total - S_new
            mask = torch.triu(
                torch.ones(S_new, S_total, device=x.device, dtype=torch.bool),
                diagonal=S_past + 1,
            )
            scores = scores.masked_fill(mask, float('-inf'))

        weights = torch.softmax(scores, dim=-1)
        attn = torch.matmul(weights, v)
        out = self.W_o(attn.transpose(1, 2).contiguous().view(B, S_new, -1))
        return out, new_cache

ReferenceAttention = KVCacheAttention
```

### 비용을 어떻게 설명할까?

한 층, 한 번의 호출 기준이다. Q/K/V와 출력 투영은 O(BSD²), 두 행렬곱은 합쳐서 O(BSTD)다. K/V 캐시는 총 `2BTD`개 원소를 저장하고, 위 구현의 점수와 가중치는 각각 `BHST`개 원소를 쓴다.

- Prefill에서는 S=T이므로 attention 계산량은 O(BT²D)다.
- 한 토큰 decode에서는 S=1이므로 attention 계산량은 O(BTD)다. 과거 K/V 투영을 재사용해도 새 Q와 과거 K의 내적은 매번 필요하다.
- 매번 `cat`하면 한 단계에 O(BTD)만큼 복사한다. 빈 캐시에서 길이 N까지 한 토큰씩 늘리면 누적 복사량은 O(BN²D)다. 미리 할당하면 단계별 쓰기는 O(BD)로 줄지만 최대 길이만큼 메모리를 확보해야 한다.

## 4. 실제 풀이 복기

노트북에 저장된 결과는 전체 출력 `(1, 6, 64)`, 첫 캐시 K `(1, 4, 4, 16)`, `Match: True`다. **내 concat은 맞았다.** 확인할 부분은 마스크 생략 조건과 주석이다.

```diff
- if cache is None:
-     causal_mask = torch.ones(l,l).triu(1).bool()
+ if l > 1:
+     past = K.size(-2) - l  # concat 이후의 길이에서 새 길이를 뺀다
+     causal_mask = torch.ones(l, K.size(-2), device=x.device,
+                              dtype=torch.bool).triu(past + 1)
      attn_score = attn_score.masked_fill(causal_mask, float('-inf'))
- O = attn_weight @ V # (B, H, L, D)
+ O = attn_weight @ V # (B, H, L, d_k)
```

채점의 한 토큰 decode에서는 두 조건 모두 마스크를 생략한다. 위 변경은 **여러 토큰을 받는 확장**과 입력 장치에 맞춘 마스크 생성까지 고려한다. 원래 코드의 `torch.ones`는 기본 장치에 생성되므로 GPU 입력과 장치가 다를 수 있다. 마지막 줄은 주석만 수정한다. `reshape`해야 비로소 마지막 차원이 D가 된다.

## 5. 검증하기

위 두 클래스 블록을 순서대로 실행한다. 먼저 같은 가중치로 전체 6개와 4+1+1의 출력 및 최종 캐시를 비교한다. 이어서 Q를 항상 0으로 두고 V와 출력 투영을 항등 함수로 만들면 허용된 값의 평균을 손으로 검산할 수 있다.

입력이 `[3, 6, 9, 12]`라면 세 번째 출력은 6, 네 번째는 7.5여야 한다. 2+2로 나누면 내 풀이의 세 번째 query가 12까지 읽어 7.5가 된다. 이 경우는 채점 밖의 추가 실험이다.

```python
torch.manual_seed(0)
x = torch.randn(1, 6, 64)
mine = MyAttention(64, 4)
ref = ReferenceAttention(64, 4)
ref.load_state_dict(mine.state_dict())
full, full_cache = ref(x)
for model in (mine, ref):
    a, cache = model(x[:, :4])
    b, cache = model(x[:, 4:5], cache)
    c, cache = model(x[:, 5:], cache)
    torch.testing.assert_close(torch.cat([a, b, c], dim=1), full, atol=1e-5, rtol=1e-5)
    for actual, expected in zip(cache, full_cache):
        torch.testing.assert_close(actual, expected)

values = torch.tensor([3., 6., 9., 12.]).view(1, 4, 1)
with torch.no_grad():
    for cls in (MyAttention, ReferenceAttention):
        model = cls(1, 1)
        for layer in (model.W_q, model.W_k, model.W_v, model.W_o):
            layer.weight.fill_(0 if layer is model.W_q else 1)
            layer.bias.zero_()
        full, _ = model(values)
        torch.testing.assert_close(full.flatten(), torch.tensor([3., 4.5, 6., 7.5]))
        _, cache = model(values[:, :2])
        pair, _ = model(values[:, 2:], cache)
        print("내 풀이" if cls is MyAttention else "모범 풀이", pair.flatten().tolist())
        if cls is ReferenceAttention:
            torch.testing.assert_close(pair, full[:, 2:])
```

CPU에서 두 풀이 모두 채점 5/5를 통과했다. 위 예제의 4+1+1 출력과 K/V도 일치했다. 2+2의 마지막 두 출력은 내 풀이가 `[7.5, 7.5]`, 모범 풀이가 `[6.0, 7.5]`였다. GPU 실행은 확인하지 않았다.

## 6. 영어 라이브 코딩 스크립트

> Can I assume the model dimension is divisible by the number of heads? Can a decode call include more than one new token?
>
> I’ll project only the new tokens and split the projections into heads. I’ll keep the queries short and append the new keys and values along the sequence dimension.
>
> Let me check the axes. I have batch, heads, time, and head dimension. So dimension two and negative two both refer to time.
>
> With one new token, I’m computing only the last row of causal attention. Every key is visible. For a chunk, I’ll offset the mask by the cached length.
>
> I’ll scale the scores, mask future keys, and apply softmax over keys. Then I’ll combine the values, merge the heads, and return the projected output and updated cache.
>
> I’ll compare a full pass with four tokens followed by two single steps. I’ll also try two tokens at once. If the first output sees the second token, I need to check my mask offset.

## 7. 영어 꼬리 질문과 답변

**Why don’t you cache queries?**

I only need the new queries to compute the new rows. Earlier queries have already produced their outputs.

**Why does incremental decoding match a full pass?**

Each new query sees the same keys and values as the corresponding row in a full causal pass. With the same weights and positions, the results agree up to floating-point rounding.

**Could you use stack instead of cat?**

Stack requires equal shapes and adds an axis. I need to extend the existing time axis, and the two lengths can differ.

**Why is the diagonal offset P + 1?**

Row i can see through column P + i, including itself. The first blocked column is P + i + 1.

**Does caching make decoding constant time per token?**

No. I reuse past projections, but each new query still reads the full history. A preallocated buffer can save repeated copies as the cache grows.

## 8. 면접 직전 20초 복습

- 새 Q 길이 S, 전체 K/V 길이 P+S. 각각 과거부터 `cat(dim=-2)`.
- 점수 `(B,H,S,P+S)`. √d_k로 나누고 미래를 가린 뒤 마지막 축에 softmax.
- S=1이면 마지막 한 행만 계산한다. S>1이면 `triu(P+1)`.
- 반환은 새 출력 `(B,S,D)`와 전체 `(K_all, V_all)`. 전체 실행과 4+1+1을 비교한다.

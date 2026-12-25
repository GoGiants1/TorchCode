# 14 · KV Cache Attention 면접 노트

[14번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/14_kv_cache.ipynb) · [저장소 모범 풀이](https://github.com/GoGiants1/TorchCode/blob/master/solutions/14_kv_cache_solution.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/kv_cache.py)

**Q는 이번에 답을 구할 토큰만, K와 V는 그 토큰이 참고할 전체 이력을 담는다.** 그래서 K와 V만 각각 시간 순서로 이어 붙인다. 한 토큰씩 생성할 때는 전체 causal attention의 마지막 행만 계산한다.

| 복습 단계 | 스스로 답해 볼 질문 | 위치 |
|---|---|---|
| 기본 | 왜 Q는 한 행이고 K/V는 여러 행일까? 어떤 축에 붙일까? | 1~3절 |
| 중급 | 3+2 마스크를 그릴 수 있을까? 캐시를 써도 왜 길이에 따라 느려질까? | 1절, 3~5절 |
| 심화 | GQA로 몇 바이트를 아낄까? 새 K에 RoPE를 어느 위치부터 적용할까? | 6절 |
| 시스템 | 요청 길이가 제각각일 때 KV 메모리를 어떻게 배치할까? | 7절 |
| 면접 리허설 | 영어로 구현과 설계 선택을 설명할 수 있을까? | 8~10절 |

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

### 실제 생성 루프에서 x는 어디서 올까?

1. **Prefill**에서 프롬프트 t0~t3을 처리한다. 각 층은 자기 K/V 네 쌍을 저장한다. 모델은 마지막 위치의 logits로 t4를 선택한다.
2. **Decode**에서 t4만 새로 넣는다. 각 층은 t4의 K/V를 자기 캐시에 붙이고, 모델은 t5를 예측한다. 이때 캐시 길이는 5다. 방금 선택한 t5는 다음 호출에 들어간다.
3. 14번은 이 중 attention 한 층을 구현한다. `x`는 토큰 ID가 아니라 해당 층에 들어온 hidden state다. 층별 입력과 가중치가 다르므로 [캐시도 층별로 관리한다](https://huggingface.co/docs/transformers/en/cache_explanation).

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

### 중급 · 왜 diagonal=S_past+1일까?

[torch.triu](https://docs.pytorch.org/docs/2.9/generated/torch.triu.html)는 `j-i >= diagonal`인 원소를 남긴다. 전부 1인 행렬에 적용하면 남은 1이 차단 위치다. `P=S_past=3`, `S=S_new=2`일 때 전체 5×5 마스크의 마지막 두 행을 그려 보자.

```text
               과거     새 토큰
             t0 t1 t2 | t3 t4
i=0 → t3      0  0  0 |  0  1   첫 차단 열 j=4
i=1 → t4      0  0  0 |  0  0   첫 차단 열 j=5 (범위 밖)
```

첫 행의 query는 t3이다. `diagonal=1`이면 t0만 보이고, `diagonal=3`이면 t0~t2만 보여 자기 자신도 가려진다. **과거 3칸을 건너뛰고 자기 자신 1칸까지 허용**하므로 4가 맞다.

```text
미래에 해당하는 열    j > P + i
첫 차단 열부터       j ≥ P + i + 1
triu가 쓰는 조건     j - i ≥ P + 1
```

아래 세 방식은 같은 결과를 낸다. 전체 행렬을 자르는 방법은 검산용이다. 직접 만들면 마스크 원소 수가 T²에서 ST로 줄어든다.

```python
import torch

for P, S in [(0, 4), (3, 1), (3, 2)]:
    T = P + S
    full_rows = torch.ones(T, T, dtype=torch.bool).triu(1)[P:]
    blocked = torch.ones(S, T, dtype=torch.bool).triu(P + 1)
    positions = torch.arange(T)[None, :] > (P + torch.arange(S)[:, None])
    assert torch.equal(blocked, full_rows) and torch.equal(blocked, positions)
    if S == 1:
        assert not blocked.any()
```

긴 프롬프트를 나눠 처리하는 **chunked prefill**, 공통 접두사 뒤에 여러 토큰을 붙이는 **prefix caching**, 후보 여러 개를 한꺼번에 검증하는 **speculative decoding**에서 이런 직사각형이 생길 수 있다. 위 식은 새 토큰이 한 줄로 이어지는 경우에 적용한다.

**마스크를 생략하기 전 확인할 것**은 모든 열이 실제로 유효한지다. S=1이어도 배치의 padding이나 미사용 버퍼 칸은 제외한다. 예를 들어 `valid`가 (B,T)라면 `(~blocked)[None, None, :, :] & valid[:, None, None, :]`로 허용 위치를 만든다. 여기서는 모든 행의 새 묶음이 같은 열에서 시작한다고 가정한다.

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

같은 길이 T의 마지막 토큰을 얻는 두 방법을 비교해 보자. MHA 한 층에서 상수와 배치 크기를 생략했다.

| 한 단계의 비용 | 매번 전체 T개 재실행 | 캐시로 새 토큰 1개 처리 |
|---|---|---|
| 선형층 | O(TD²) | O(D²) |
| attention 행렬곱 | O(T²D) | O(TD) |
| 명시적으로 만든 점수 원소 수 | HT² | HT |

길이 1부터 N까지 각 단계를 더하면 attention 행렬곱은 O(N³D)에서 O(N²D)로 줄어든다. **한 번의 prefill**과 **생성 전체의 누적 비용**을 구분해서 답한다.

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

## 6. 심화 · GQA와 RoPE를 KV Cache에 결합하기

여기부터는 14번 채점 밖의 연습이다. [10번 GQA](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/10_gqa.ipynb)의 헤드 공유와 [24번 RoPE](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/24_rope.ipynb)의 회전을 같은 decode 단계에 적용한다.

### GQA · 어떤 텐서를 저장해야 메모리가 줄어들까?

Query 헤드 수를 Hq, KV 헤드 수를 Hkv라 하자. `d_k = D // Hq`이며 Hq는 Hkv의 배수다. Q 투영의 출력 폭은 D, K/V 투영은 각각 `Hkv × d_k`다.

| Hq=8 | Hkv | Q 헤드가 참조하는 KV 헤드 | MHA 대비 캐시 |
|---|---:|---|---:|
| MHA | 8 | 0 1 2 3 4 5 6 7 | 100% |
| GQA | 2 | 0 0 0 0 1 1 1 1 | 25% |
| MQA | 1 | 0 0 0 0 0 0 0 0 | 12.5% |

핵심은 **확장 전 (B,Hkv,T,d_k)를 캐시에 보관**하는 것이다. 아래 예제는 계산할 때만 `repeat_interleave`로 헤드를 맞춘다. `repeat`로 0,1,0,1 순서가 되면 그룹이 달라진다. 확장본을 반환하면 저장량 절감이 사라진다. 실제로는 GQA를 직접 지원하는 커널로 임시 복사도 줄일 수 있다. 점수의 헤드 수는 여전히 Hq다. [GQA 논문](https://arxiv.org/abs/2305.13245)

### RoPE · 캐시가 3개면 다음 위치는 왜 3일까?

[RoPE](https://arxiv.org/abs/2104.09864)는 위치 p에서 각 좌표 쌍을 `p / 10000^(2i/d_k)` 라디안만큼 회전한다. 같은 주파수에서 Q와 K의 내적에는 두 회전각의 차이가 남는다. t2의 K와 t3의 Q는 한 칸 차이다. 새 Q를 매번 위치 0으로 시작하면 이 관계가 깨진다.

1. 과거 위치가 0, 1, 2라면 새 Q/K에는 3, 4를 적용한다. V는 회전하지 않는다.
2. 회전한 새 K만 기존 K 뒤에 붙인다. 이미 회전한 과거 K에 다시 RoPE를 적용하지 않는다.
3. 아래에서는 보존된 길이 P와 다음 절대 위치가 같다. Sliding window로 앞을 버렸거나 padding이 있으면 실제 위치를 따로 추적한다. 예를 들어 100개를 처리하고 16개만 남겼어도 다음 위치는 100이다.

### 직접 구현 · 3+2와 전체 5개 비교

선형 투영을 마친 Q/K/V부터 시작한다. 24번과 같이 이웃한 좌표를 쌍으로 묶고 짝수 차원을 가정한다. [PyTorch SDPA](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)는 내부에서 √d_k로 나눈다. 불리언 마스크에서 **True가 허용**이므로 앞의 `masked_fill`과 의미가 반대다. 직사각형에서 `is_causal=True`는 왼쪽 위 기준이므로 3+2에서는 직접 만든 허용 마스크를 넘긴다.

```python
import torch
import torch.nn.functional as F

def rotate_pairs(x, start):
    s, d = x.shape[-2:]
    pos = torch.arange(start, start + s, device=x.device)
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device) / d)
    angle = pos[:, None] * freq[None, :]  # (S, d/2)
    c, sn = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a*c - b*sn, a*sn + b*c), dim=-1).flatten(-2)

def gqa_step(q, k, v, cache=None):
    p = 0 if cache is None else cache[0].size(2)
    s = q.size(2)
    q, k = rotate_pairs(q, p), rotate_pairs(k, p)
    if cache is not None:
        k = torch.cat((cache[0], k), dim=2)
        v = torch.cat((cache[1], v), dim=2)
    group = q.size(1) // k.size(1)
    allowed = torch.ones(s, p+s, device=q.device, dtype=torch.bool).tril(p)
    out = F.scaled_dot_product_attention(
        q, k.repeat_interleave(group, dim=1),
        v.repeat_interleave(group, dim=1), attn_mask=allowed
    )
    return out, (k, v)

torch.manual_seed(14)
q = torch.randn(1, 8, 5, 4)
k, v = torch.randn(2, 1, 2, 5, 4)
full, kv = gqa_step(q, k, v)
first, prev = gqa_step(q[:, :, :3], k[:, :, :3], v[:, :, :3])
last, updated = gqa_step(q[:, :, 3:], k[:, :, 3:], v[:, :, 3:], prev)
assert updated[0].shape == updated[1].shape == (1, 2, 5, 4)
torch.testing.assert_close(torch.cat((first, last), dim=2), full)
torch.testing.assert_close(updated, kv)
```

여기서 출력은 헤드 병합 전이라 `dim=2`로 붙인다. 결과가 다르면 먼저 캐시 K를 비교한다. K가 다르면 회전 위치를 확인하고, K/V가 같은데 새 묶음 첫 행만 다르면 미래 열이 열렸는지 확인한다.

## 7. 시스템 · 얼마나 저장하고 어떻게 배치할까?

### 면접 계산 문제 · 8,192개 토큰은 몇 GiB일까?

동일 길이 요청 B개, 층 L개, 원소당 b바이트라면 전체 모델에서 유효한 K/V 데이터의 크기는 다음과 같다.

```text
bytes = 2 × L × B × T × Hkv × d_k × b
        ↑ K와 V

L=32, B=1, T=8192, Hq=32, d_k=128, FP16 또는 BF16 (b=2)
GQA (Hkv=8)   토큰당 2 × 32 × 8 × 128 × 2 = 131072 bytes = 128 KiB
              요청당 128 KiB × 8192 = 1 GiB
MHA (Hkv=32)  요청당 4 GiB
MQA (Hkv=1)   요청당 128 MiB
```

같은 GQA 요청이 8개면 KV만 8 GiB다. 모델 가중치, 임시 텐서, 미사용 슬롯, 블록 테이블은 별도다. 길이가 다르고 공유가 없으면 BT 대신 각 요청 길이의 합을 쓴다. 긴 문맥의 decode에서는 매 단계 이력을 읽어야 하므로 메모리 대역폭이 병목이 될 수 있다.

### 요청 길이가 다르면 어떤 저장 방식을 고를까?

| 방식 | 새 토큰을 쓰는 방법 | 적합한 상황과 비용 |
|---|---|---|
| Dynamic | 14번처럼 매번 cat | 구현이 쉽고 길이가 유동적이다. 연속 텐서를 다시 만들며 복사가 발생한다. |
| Static | 최대 길이만큼 확보하고 현재 위치에 쓴다 | 상한이 명확할 때 유리하다. 빈 슬롯도 메모리를 차지한다. |
| Paged | 블록 풀에서 필요한 만큼 할당하고 요청별 표로 찾는다 | 길이가 다른 요청을 함께 처리하기 좋다. 블록 관리와 전용 커널이 필요하다. |

2절의 Static 예제처럼 사용한 구간만 자르면 계산 길이가 변한다. [고정 shape으로 컴파일](https://huggingface.co/docs/transformers/en/kv_cache)하려고 전체 버퍼를 넘기면 빈 칸을 가려야 하고 그만큼 불필요한 연산이 생길 수 있다.

### PagedAttention · 논리 위치 5는 어디에 있을까?

[PagedAttention 논문](https://arxiv.org/abs/2309.06180)의 핵심은 요청의 토큰 순서와 실제 저장 위치를 분리하는 것이다. 한 블록에 4토큰을 담고 요청 A의 블록 테이블이 `[7, 2]`라고 하자.

```text
논리 블록 0 → 물리 블록 7    [t0, t1, t2, t3]
논리 블록 1 → 물리 블록 2    [t4, t5,  -,  -]
```

위치 5를 4로 나눈 몫은 1, 나머지는 1이다. 표의 1번 항목이 2이므로 **물리 블록 2의 슬롯 1**을 읽는다. t6과 t7은 남은 두 칸에 쓰고 t8에서 새 블록을 받는다. RoPE 위치는 물리 주소와 무관하다.

```python
table = [7, 2]
block_size = 4
logical, offset = divmod(5, block_size)
assert (table[logical], offset) == (2, 1)

lengths = [6, 3, 9]
slots = sum(((n + block_size - 1) // block_size) * block_size for n in lengths)
assert slots == 8 + 4 + 12 == 24
assert slots - sum(lengths) == 6
```

세 요청에 최대 12칸씩 따로 예약하면 36칸, 위 방식으로는 24칸이 배정된다. 실제 18토큰 외에 마지막 블록들에 6칸이 남는다. 블록을 줄이면 빈칸은 줄지만 표의 항목과 관리 작업이 늘어난다. 요청이 끝나면 공유되지 않은 블록을 풀에 반환한다.

**공통 프롬프트를 공유한다면?** 같은 모델과 위치 조건에서 동일한 접두사의 완성된 KV 블록을 여러 요청이 참조할 수 있다. 공유 중인 일부만 찬 블록에 서로 다른 토큰을 써야 한다면 쓰기 전에 복사해 분리한다(copy-on-write). 단순히 같은 단어가 등장해도 앞 문맥이 다르면 K/V를 재사용할 수 없다.

**어떤 비용을 줄였는지 구분하자.** GQA는 저장할 KV 헤드 수를 줄인다. Static은 반복 복사를 줄이고 PagedAttention은 블록 배치와 공유로 낭비를 줄인다. 전체 문맥에 대한 정확한 attention을 유지하면 유효한 과거 토큰을 참조하는 비용은 남는다.

**심화 검증 결과** — CPU에서 GQA와 RoPE를 결합한 3+2 실행은 전체 5개 실행과 출력 및 최종 K/V가 일치했다. 블록 주소와 슬롯 수는 위 예제로 검산했다. 실제 GPU의 PagedAttention 커널이나 처리량은 측정하지 않았다.

## 8. 영어 라이브 코딩 스크립트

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

> For grouped queries, I’ll cache the smaller set of KV heads. I’ll rotate only the new queries and keys, starting at the next token position. I’ll compare a three-plus-two split against a full pass.
>
> To size the cache, I’ll count both keys and values across all layers. If request lengths vary widely, I’ll allocate blocks on demand and track them in a per-request table.

## 9. 영어 꼬리 질문과 답변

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

**Can I skip every mask during single-token decoding?**

I can skip the causal mask when every key is valid. I still have to exclude padding and unused cache slots.

**How much does GQA save with 32 query heads and 8 KV heads?**

I store one quarter of the MHA cache at the same head dimension. Each group of four queries shares one KV head.

**Why can’t I restart RoPE positions at zero for each chunk?**

That would change the relative positions between new queries and cached keys. I track the next position separately if I evict old tokens.

**Would you pick a static cache or paged storage?**

For predictable lengths and fixed shapes, I’d preallocate a static buffer. For many requests with different lifetimes, I’d use a block pool so each request can grow independently.

**Does paging make attention constant time?**

No. It changes where keys and values live. Full attention still reads the history for each new query.

## Complexity & optimization · 영어로 말하기

한 층에서 한 토큰 생성 시 시간 O(BD² + BTD), 캐시 공간 O(BTD). B·D 고정.

**수식 읽기**　`O(T)` → “big O of T” (빅 오 어브 티)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| Each new query scans the cache, so the work per step grows linearly with context length. | 이치 뉴 쿼리 스캔즈 더 캐시 / 소 더 워크 퍼 스텝 그로우즈 리니얼리 / 위드 콘텍스트 렝쓰 |
| The cache also grows linearly. | 더 캐시 올소 그로우즈 리니얼리 |
| I’d reserve space up front to avoid copying the whole cache at every step. | 아이드 리저브 스페이스 업 프런트 / 투 어보이드 카피잉 더 홀 캐시 앳 에브리 스텝 |

## 10. 면접 직전 20초 복습

- 새 Q 길이 S, 전체 K/V 길이 P+S. 각각 과거부터 `cat(dim=-2)`.
- 점수 `(B,H,S,P+S)`. √d_k로 나누고 미래를 가린 뒤 마지막 축에 softmax.
- S=1이면 마지막 한 행만 계산한다. S>1이면 `triu(P+1)`. 빈 슬롯은 따로 가린다.
- 반환은 새 출력 `(B,S,D)`와 전체 `(K_all, V_all)`. 전체 실행과 4+1+1을 비교한다.
- GQA는 확장 전 저장, RoPE는 새 Q/K만 실제 위치에서 회전.
- KV 바이트는 `2 × L × B × T × Hkv × d_k × b`. Static은 미리 확보하고 Paged는 블록 단위로 배정한다.

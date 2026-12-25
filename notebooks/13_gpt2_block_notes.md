# 13 · GPT-2 Transformer Block 면접 노트

[13번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/13_gpt2_block.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/gpt2_block.py)

**현재 풀이에서 고칠 한 줄**은 attention score 계산이다. 두 residual과 마스킹 순서는 맞다.

```diff
- attn_score = Q @ K.transpose(-2, -1)
+ attn_score = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
```

## 1. 한국어로 먼저 이해하기

입력과 출력 모두 `(B, L, D)`다. 노트북의 `S`가 여기서의 시퀀스 길이 `L`이다. head 수를 `H`, head 하나의 차원을 `d_k = D // H`로 둔다. 면접에서는 먼저 `D`가 `H`로 나누어떨어지는지, 현재 토큰까지 볼 수 있는지, Pre-LN인지 확인한다.

원문은 별도 Q/K/V/O 선형층, causal self-attention, 두 개의 LayerNorm과 residual, `D → 4D → D` GELU MLP를 요구한다. 배율은 원문에 따로 적혀 있지 않지만 GPT-2의 표준 scaled dot-product attention에 포함된다.

### 한 토큰이 어디까지 볼 수 있을까?

길이 3에서 행은 query, 열은 key다. `masked_fill`용 마스크는 다음과 같다.

```text
             k0     k1     k2
q0          False  True   True
q1          False  False  True
q2          False  False  False
```

두 번째 query의 내적이 `[2, 4, 6]`이고 `d_k = 4`라고 하자.

1. √4로 나누면 `[1, 2, 3]`이다.
2. 미래인 k2를 가리면 `[1, 2, -∞]`다.
3. key 축으로 softmax를 취하면 `[0.2689, 0.7311, 0]`이다. 출력은 `0.2689 v₀ + 0.7311 v₁`이다.

배율을 빼면 `softmax([2, 4, -∞]) ≈ [0.1192, 0.8808, 0]`이다. 미래는 여전히 가려져도 가중치는 달라진다. 각 성분이 독립이고 평균 0, 분산 1이라고 가정하면 내적은 분산 1인 항을 `d_k`개 더하므로 표준편차가 √d_k다. 이 값으로 나눠 head 차원이 커질 때 softmax가 지나치게 뾰족해지는 것을 줄인다.

### LN 전의 어떤 값을 더할까?

```text
h = x + W_o(merge(attention(ln1(x))))
y = h + mlp(ln2(h))
```

각 sublayer에 들어오는 값을 그 자리에서 보존한다. 한 좌표에서 입력이 2, attention 출력 투영값이 3이면 `h = 5`다. MLP 출력이 4라면 최종값은 `5 + 4 = 9`다. 두 번째에도 최초 입력을 쓰면 `2 + 4 = 6`이 되어 attention이 더한 3이 우회 경로에서 사라진다.

## 2. 수식에서 코드로

아래는 마스킹을 직접 보여 주는 면접용 구현이다. head 분할에 길이 `L`을 명시하고 마스크는 모든 batch와 head가 공유한다.

```python
import math
import torch
import torch.nn as nn

class GPT2Block(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("num_heads must be a positive divisor of d_model")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        B, L, D = x.shape
        z = self.ln1(x)

        def split(t):
            return t.reshape(B, L, self.num_heads, self.d_k).transpose(1, 2)

        q, k, v = split(self.W_q(z)), split(self.W_k(z)), split(self.W_v(z))
        # (B, H, L, d_k) @ (B, H, d_k, L) → (B, H, L, L)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        future = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        context = weights @ v                         # (B, H, L, d_k)
        merged = context.transpose(1, 2).flatten(2)    # (B, L, D)
        h = x + self.W_o(merged)
        return h + self.mlp(self.ln2(h))
```

**비용**은 선형층과 MLP가 O(BLD²), 두 attention 행렬곱이 O(BL²D)다. 파라미터는 O(D²), 위 구현의 중간 텐서는 O(BLD + BHL²) 공간을 쓴다. 마스크만 O(L²)로 줄여도 score와 weight는 여전히 head마다 존재한다.

**추가 선택지**로 내장 함수가 허용되면 위의 `scores`부터 `context`까지를 아래 한 줄로 바꿀 수 있다. 기본 배율과 causal mask를 내부에서 처리하므로 따로 나누지 않는다.

```text
context = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
```

## 3. 실제 실수와 질문 복기

- **bool을 놓쳤던 부분**은 현재 코드에서 이미 고쳤다. `ones_like(attn_score).triu(1)`은 score와 같은 실수 dtype이라 `masked_fill`에 바로 쓸 수 없다. 현재의 `.bool()`은 올바르다. 위 풀이처럼 처음부터 `(L, L)` bool로 만들면 `(B, H, L, L)` 크기의 실수 마스크와 변환을 생략한다.
- **True의 의미**는 API에 따라 다르다. `masked_fill(future, -inf)`는 True를 덮어쓴다. 반대로 내장 scaled dot-product attention에 직접 넘기는 bool `attn_mask`에서 True는 허용이다.
- **softmax 전후**를 비교하면 위 예시에서 먼저 softmax를 하고 마지막 값만 0으로 바꾼 결과는 `[0.0900, 0.2447, 0]`이다. 합이 약 0.3347이고 미래 점수가 분모에 남는다. 현재 코드처럼 먼저 가린다.
- **shape 주석**에서 `Q @ Kᵀ`의 축약 차원은 `D`가 아니라 `d_k`다. `weights @ V` 직후에도 head가 분리돼 있다. `transpose(1, 2)`로 토큰별 head를 모은 뒤 `flatten(2)`로 합치는 현재 연산은 맞다.

## 4. 검증하기

기존 5개 테스트는 출력 shape, LayerNorm 속성, MLP 선형층 크기, 미래 토큰 차단, gradient 존재를 확인한다. **배율이 빠져도 통과한다.** 같은 가중치와 입력으로 내장 attention을 사용한 블록과 출력까지 비교한다.

아래 첫 검사는 손계산한 두 번째 행의 확률을 확인한다. 두 번째 검사는 노트북 디버그 조건인 seed 0, D=64, H=4에서 블록 전체가 일치해야 한다. 위 클래스 다음에 실행한다.

```python
import torch.nn.functional as F

row = torch.tensor([2., 4., 6.]) / math.sqrt(4)
mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
actual = row.masked_fill(mask[1], -torch.inf).softmax(-1)
torch.testing.assert_close(actual, torch.tensor([0.2689, 0.7311, 0.]),
                           atol=1e-4, rtol=0)

torch.manual_seed(0)
block = GPT2Block(64, 4)
x = torch.randn(2, 8, 64)
z = block.ln1(x)
q, k, v = [proj(z).reshape(2, 8, 4, 16).transpose(1, 2)
           for proj in (block.W_q, block.W_k, block.W_v)]
context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
h = x + block.W_o(context.transpose(1, 2).reshape_as(x))
expected = h + block.mlp(block.ln2(h))
torch.testing.assert_close(block(x), expected)
```

로컬 CPU에서 같은 입력과 가중치로 측정한 최대 절대 오차는 원본 약 0.4111, 배율만 수정한 풀이 약 2.38 × 10⁻⁷이었다.

## 5. 영어 라이브 코딩 스크립트

> I’ll assume the model width is divisible by the number of heads. Can each token attend to itself?  
> I’ll keep the input for the skip connection and project the normalized input into queries, keys, and values.  
> I’ll split the heads, scale the dot products by the square root of the head dimension, and mask future keys before softmax.  
> I’ll merge the heads, project back to the model width, and add the original input. That sum becomes the skip connection for the MLP.  
> My first version passed the causality test, but its output differed from PyTorch’s. I missed the scale factor. I’ll add it and compare again using the same weights.

## 6. 영어 꼬리 질문과 답변

**Why divide by the square root of the head dimension?**  
Each dot product sums over one head. Under unit-variance independence assumptions, its standard deviation grows with the square root of that width.

**Why keep the diagonal unmasked?**  
A token can use its own representation. Masking the diagonal would also leave the first query with no valid key.

**Why does the second skip connection start at h?**  
It preserves the attention update even if the MLP returns zero.

**Does broadcasting the mask remove the quadratic memory cost?**  
No. It saves mask storage, but this implementation still materializes a score matrix per head.

## Complexity & optimization · 영어로 말하기

시간 O(BLD² + BL²D), 중간 공간 O(BLD + BHL²). B·H·D 고정.

**수식 읽기**　`O(L²)` → “big O of L squared” (빅 오 어브 엘 스퀘어드)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| The linear layers scale linearly with length, but attention scales quadratically. | 더 리니어 레이어즈 스케일 리니얼리 위드 렝쓰 / 벗 어텐션 스케일즈 콰드래티클리 |
| Each head stores L squared scores per sample. | 이치 헤드 스토어즈 / 엘 스퀘어드 스코어즈 퍼 샘플 |
| I’d use tiled attention to save memory on long sequences. | 아이드 유즈 타일드 어텐션 / 투 세이브 메머리 온 롱 시퀀시즈 |

## 7. 면접 직전 20초 복습

- `(B,L,D) → (B,H,L,d_k)`에서 `d_k = D/H`.
- `QKᵀ / √d_k → triu(1) 위치를 -∞로 → softmax(-1) → @ V`.
- `transpose → flatten → W_o` 뒤에 원본 `x`를 더한다.
- `h + mlp(ln2(h))`. 두 번째 skip은 `h`.

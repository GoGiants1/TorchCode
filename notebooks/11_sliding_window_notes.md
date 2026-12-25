# 11 · Sliding Window Attention 면접 노트

[11번 원문](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/11_sliding_window.ipynb)은 **양방향**이다. 두 번째 문제는 [09번 Causal Self-Attention](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/09_causal_attention_notes.md)에 과거 거리 제한을 추가한 연습 문제다.

면접에서 “sliding window”만 들었다면 먼저 두 가지를 확인하자.

> Can each query look ahead, or is the attention causal? Does the window size count the current token, or does it specify how far back I can look?

여기서는 두 문제 모두 `w = window_size`를 **현재 위치에서 허용하는 최대 거리**로 정의한다. 인덱스는 0부터 시작한다. 행 `i`는 Query, 열 `j`는 Key다.

| 질문 | 1. Bidirectional | 2. Causal |
|---|---|---|
| 어느 열을 허용하나? | `i-w ≤ j ≤ i+w` | `i-w ≤ j ≤ i` |
| L=5, i=2, w=1이면? | 1, 2, **3** | 1, 2 |
| 한 행에 최대 몇 개인가? | min(L, 2w+1) | min(L, w+1) |
| w=0이면? | V | V |
| w ≥ L−1이면? | Full attention | Full causal attention |

## 1. Bidirectional Sliding Window Attention · 원문 풀이

### 문제

Q, K는 `(B, L, D)`, V는 `(B, L, Dv)`다. 각 토큰이 자기 자신과 좌우로 최대 w칸 떨어진 토큰을 보도록 구현하라. 시퀀스 양끝을 넘어간 위치는 제외한다. 출력은 `(B, L, Dv)`다.

### 왜 abs()를 쓸까?

“나는 오늘 점심을 집에서 먹었다”에서 ‘점심을’이 Query라면 `i=2`다. 왼쪽 ‘오늘’과 오른쪽 ‘집에서’는 모두 한 칸 떨어져 있다. 두 위치에 같은 기준을 적용하려면 부호를 없앤다.

```text
j              0   1   2   3   4
i - j          2   1   0  -1  -2
abs(i - j)     2   1   0   1   2
허용 (w=1)     0   1   1   1   0
```

`i - j <= w`만 쓰면 오른쪽 끝의 −2도 통과한다. 반대로 `(i - j) >= 0`까지 요구하면 바로 오른쪽의 −1마저 차단한다.

### 풀이

```python
import math
import torch

def sliding_window_attention(Q, K, V, window_size):
    _, L, D = Q.shape
    pos = torch.arange(L, device=Q.device)
    distance = (pos[:, None] - pos[None, :]).abs()
    allowed = distance <= window_size

    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(D)
    scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores, dim=-1) @ V
```

`pos[:, None]`은 (L, 1), `pos[None, :]`은 (1, L)이다. 빼면 (L, L)이 되고, 마스크 하나가 모든 배치에 적용된다. w=0이면 대각선만 남아 각 행의 자기 가중치가 1이 된다. 별도 분기가 필요 없다.

### 영어 면접 스크립트

> I’ll treat the window size as a radius. With a radius of one, the middle token can see itself and one neighbor on each side. At the left edge, it can only see itself and the next token.
>
> I’ll put query positions in a column and key positions in a row. Subtracting them gives me every pairwise offset. I take the absolute value because a neighbor one step to the left counts the same as a neighbor one step to the right.
>
> Next, I scale the dot products by the square root of the key dimension. I set scores outside the window to negative infinity, apply softmax across keys, and use those weights to combine the values.
>
> To test the right boundary, I’d change a value one step ahead and then one two steps ahead. With a radius of one, only the first change should affect this query.

**Follow-up — Could I use this mask for next-token prediction?**

> During training, the next token is already in the input sequence. With a positive radius, the query could read the very token it’s supposed to predict.

## 2. Causal Sliding Window Attention · 변형 문제

### 문제

Q, K는 `(B, L, D)`, V는 `(B, L, Dv)`다. 각 토큰이 자기 자신과 직전 w개 토큰만 보도록 구현하라. 미래의 K와 V를 어떻게 바꿔도 현재 출력은 같아야 한다. 출력은 `(B, L, Dv)`다.

### 왜 부호를 유지할까?

`i - j`는 Key가 Query보다 몇 칸 과거에 있는지를 나타낸다. 음수면 미래이고, w보다 크면 너무 오래된 과거다. 같은 ‘점심을’ 행에서 두 조건을 따로 확인하자.

```text
j                  0   1   2   3   4
i - j              2   1   0  -1  -2
i - j >= 0         1   1   1   0   0
i - j <= 1         0   1   1   1   1
두 조건의 교집합    0   1   1   0   0
```

### 풀이

```python
import math
import torch

def causal_sliding_window_attention(Q, K, V, window_size):
    _, L, D = Q.shape
    pos = torch.arange(L, device=Q.device)
    offset = pos[:, None] - pos[None, :]
    allowed = (offset >= 0) & (offset <= window_size)

    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(D)
    scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores, dim=-1) @ V
```

- `offset > 0`은 자기 자신까지 차단한다. 첫 행 전체가 −∞가 되어 softmax에서 NaN이 생긴다.
- 각 비교식을 괄호로 묶고 `&`로 결합한다. Python의 `0 <= offset <= w`는 다원소 텐서 전체를 참 또는 거짓으로 평가하려다 실패한다.
- 면접관이 **현재 포함 총 W개**라고 정의하면 `W >= 1`에서 `(offset >= 0) & (offset < W)`를 쓴다. 예를 들어 i=4에서 과거 2개까지 허용하면 [2, 3, 4], 현재 포함 총 2개면 [3, 4]다.

### 영어 면접 스크립트

> I’ll assume a window size of two means two previous tokens plus the current token. So at position four, I can use keys two, three, and four. If you mean two tokens in total, I’d keep just three and four.
>
> I subtract the key index from the query index and keep the sign. A negative offset points to the future. An offset greater than two points too far into the past. I keep zero so the first query always has a valid key.
>
> I mask the scaled scores before softmax so future keys can’t affect the normalization. Then I take the weighted sum of the values.
>
> I’d test both boundaries. Changing a future token or a token three steps back should leave this output unchanged. Changing the token exactly two steps back should affect it.

**Follow-up — What happens if the window covers the entire sequence?**

> The distance limit stops excluding past tokens, but the causal constraint still blocks future tokens. That gives us standard causal self-attention.

## 3. 같은 입력으로 두 풀이 검증하기

Q와 K를 0으로 두면 허용된 점수가 모두 같아진다. 이때 출력은 **허용된 V의 산술평균**이다. 아래에서 w=1로 두고 가운데 행의 답을 먼저 계산해 보자.

```text
       양방향          Causal
i=0   1 1 0 0 0       1 0 0 0 0
i=1   1 1 1 0 0       1 1 0 0 0
i=2   0 1 1 1 0       0 1 1 0 0
i=3   0 0 1 1 1       0 0 1 1 0
i=4   0 0 0 1 1       0 0 0 1 1
```

V가 [0, 2, 4, 12, 20]이면 i=2의 양방향 출력은 (2+4+12)/3 = 6이고 causal 출력은 (2+4)/2 = 3이다. 마지막 행은 두 방식 모두 16이다. **마지막 행만 검사하면 미래를 잘못 허용한 버그를 놓친다.**

위 두 함수를 실행한 뒤 아래 코드를 실행한다.

```python
Q = K = torch.zeros(1, 5, 2)
V = torch.tensor([0., 2., 4., 12., 20.]).view(1, 5, 1)

bi = sliding_window_attention
causal = causal_sliding_window_attention
torch.testing.assert_close(bi(Q, K, V, 1).flatten(), torch.tensor([1., 2., 6., 12., 16.]))
torch.testing.assert_close(causal(Q, K, V, 1).flatten(), torch.tensor([0., 1., 3., 8., 16.]))

for fn in (bi, causal):
    torch.testing.assert_close(fn(Q, K, V, 0), V)

torch.testing.assert_close(bi(Q, K, V, 4), V.mean(dim=1, keepdim=True).expand_as(V))
prefix_mean = V.cumsum(dim=1) / torch.arange(1, 6).view(1, 5, 1)
torch.testing.assert_close(causal(Q, K, V, 4), prefix_mean)
```

## 4. 공통 꼬리 질문

**Why mask before softmax?**

> If I normalize first, a blocked key can still change the denominator. Setting its score to negative infinity first gives it zero probability and leaves the allowed weights summing to one.

**Does this implementation run in linear time for a fixed window?**

> No. I still compute every query-key pair and store a full score matrix. To get linear scaling for a fixed window, I’d compute only the local pairs.

두 풀이 모두 연산량은 O(B L² (D + Dv)), 점수 저장 공간은 O(B L²)다. 각 행에서 실제로 계산하는 Key를 최대 k개로 제한하면 연산량은 O(B L k (D + Dv))가 된다. k는 양방향에서 최대 2w+1, causal에서 최대 w+1이다.

**Can distant tokens still influence the output across layers?**

> Yes. With a radius of two, information can travel up to four positions through two layers. In the causal version it can only flow from earlier positions to later ones.

### 면접 직전 복습

- 양방향은 “How far apart are these positions?”라고 묻고 절댓값을 쓴다.
- Causal은 “How far back is this key?”라고 묻고 부호를 유지한다.
- 두 풀이 모두 `True`를 허용으로 정의했으므로 `masked_fill`에는 `~allowed`를 넘긴다.

## Complexity & optimization · 영어로 말하기

B·D·Dᵥ 고정. 시간과 점수 공간은 전체 마스크 방식 O(L²), 행마다 최대 k개 점수만 계산·저장하면 O(Lk).

**수식 읽기**　`O(Lk)` → “big O of L times K” (빅 오 어브 엘 타임즈 케이)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| A dense mask still takes quadratic time and space. | 어 덴스 매스크 스틸 테익스 / 콰드래틱 타임 앤 스페이스 |
| I’d compute and store only the scores inside each window. | 아이드 컴퓨트 앤 스토어 / 온리 더 스코어즈 인사이드 이치 윈도우 |
| With a fixed window, both costs grow linearly with sequence length. | 위드 어 픽스트 윈도우 / 보쓰 코스츠 그로우 리니얼리 / 위드 시퀀스 렝쓰 |

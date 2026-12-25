# 12 · Linear Self-Attention 면접 노트

[12번 원문](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/12_linear_attention.ipynb)에서 각 Query는 모든 Key를 본다. **분자는 유사도로 가중한 Value의 합이고, 분모는 같은 유사도의 합이다.** 두 식 모두 Key 쪽을 먼저 계산하면 시퀀스 길이 S에 대해 선형 시간이 걸린다.

## 1. 분모에서 무엇을 더할까?

문제의 feature map은 $\phi(x)=\mathrm{ELU}(x)+1$이다. 변환한 Query와 Key를 각각 $q_i$, $k_j$라고 쓰자. 두 벡터의 내적이 유사도다. ELU에 1을 더하면 각 성분이 음수가 되지 않아 유사도를 가중치로 쓸 수 있다.

$$
y_i = \frac{\sum_j (q_i^\top k_j)v_j}{\sum_j q_i^\top k_j}
$$

Query 하나를 고정하면 $j$가 바뀌어도 $q_i$는 같다. 분배법칙으로 Query를 합 밖으로 꺼낼 수 있다.

$$
\sum_j q_i^\top k_j = q_i^\top \left(\sum_j k_j\right)
$$

예를 들어 변환 후 Query가 `[2, 1]`이고 Key가 두 개라면 두 계산의 결과는 같다.

```text
Key별로 내적한 뒤 더하기    [2, 1] · [1, 3] + [2, 1] · [4, 2] = 5 + 10 = 15
Key를 더한 뒤 내적하기      [2, 1] · [5, 5]                  = 15
```

두 Value의 가중치는 각각 5/15와 10/15다. **모든 Query가 Key 합 벡터를 공유하지만, 분모는 Query마다 따로 구한다.**

## 2. 왜 keepdim=True에서 에러가 났을까?

`k`의 shape은 `(B, S, D_k)`다. 위 식의 $j$는 Key의 위치이므로 `dim=1`을 따라 더한다. 이때 각 feature의 합은 따로 남겨야 한다.

| 코드 | 결과 shape | 의미 |
|---|---|---|
| `k.sum()` | `()` | 배치와 feature까지 전부 더한 스칼라 |
| `k.sum(dim=1, keepdim=True)` | `(B, 1, D_k)` | 합산한 축이 원래 자리에 남은 행벡터 |
| `k.sum(dim=1).unsqueeze(-1)` | `(B, D_k, 1)` | 마지막에 축을 추가한 열벡터 |

노트북 예제에서 `q`는 `(1, 8, 16)`이다. 행렬곱은 왼쪽의 마지막 차원과 오른쪽의 끝에서 두 번째 차원이 같아야 한다.

```text
(1, 8, 16) @ (1,  1, 16)  → 16과 1이 달라 실패
(1, 8, 16) @ (1, 16,  1)  → (1, 8, 1)
```

분모의 마지막 축이 1이면 Query 하나의 출력 32개를 같은 수로 나눌 수 있다. 브로드캐스팅 후 출력은 `(1, 8, 32)`다.

## 3. 풀이

분자에는 행렬곱의 결합법칙을 쓴다. `(q @ kᵀ) @ V`는 토큰 쌍마다 점수를 계산한다. `q @ (kᵀ @ V)`는 먼저 각 Key와 Value의 외적을 모든 위치에 걸쳐 더한다. 이 합을 구하는 행렬곱이 `key_store`다.

```python
import torch
import torch.nn.functional as F

def linear_attention(Q, K, V):
    q = F.elu(Q) + 1                         # (B, S, D_k)
    k = F.elu(K) + 1                         # (B, S, D_k)
    key_store = k.transpose(-2, -1) @ V      # (B, D_k, D_v)
    k_sum = k.sum(dim=1).unsqueeze(-1)       # (B, D_k, 1)
    numerator = q @ key_store                # (B, S, D_v)
    denominator = q @ k_sum                  # (B, S, 1)
    return numerator / denominator           # (B, S, D_v)
```

`k.T`는 3차원 텐서의 축 전체를 뒤집는다. 배치 축을 유지하려면 `transpose(-2, -1)`로 마지막 두 축만 바꾼다.

## 4. 작은 입력으로 검산하기

검산할 때는 직접 `(B, S, S)` 점수 행렬을 만들어 각 행의 합으로 나눠 보자. 배치를 2개로 두고 Key와 Value의 차원을 다르게 잡으면 축을 잘못 바꾼 실수를 찾기 쉽다.

```python
torch.manual_seed(0)
Q, K = torch.randn(2, 4, 3), torch.randn(2, 4, 3)
V = torch.randn(2, 4, 5)
q, k = F.elu(Q) + 1, F.elu(K) + 1
scores = q @ k.transpose(-2, -1)             # (2, 4, 4)
weights = scores / scores.sum(dim=-1, keepdim=True)
torch.testing.assert_close(linear_attention(Q, K, V), weights @ V)
```

여기서는 `keepdim=True`가 맞다. 점수의 마지막 축이 Key 위치이므로 합산하면 곧바로 `(B, S, 1)`이 된다.

## 5. 영어 면접 스크립트

> Each query needs a weighted sum of values and a scalar to normalize it. For a fixed query, I can sum the keys first and then take one dot product. That gives me the denominator.
>
> For the numerator, I multiply the transposed keys by the values first. Every query shares that matrix and the key sum, so I never build a sequence-by-sequence score matrix.

**Is this equivalent to softmax attention?**

> The two multiplication orders give the same result for this feature map. Softmax attention uses a different similarity function. I can’t move the values inside the product through a softmax.

**What makes it linear?**

> With fixed feature dimensions, doubling the sequence length doubles the work. The two main matrix products each cost O(B S D_k D_v), and the shared key-value matrix takes O(B D_k D_v) space.

## Complexity & optimization · 영어로 말하기

시간 O(BSDₖDᵥ), 중간 공간 O(BS(Dₖ + Dᵥ) + BDₖDᵥ). B·Dₖ·Dᵥ 고정.

**수식 읽기**　`O(S)` → “big O of S” (빅 오 어브 에스)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| I multiply keys and values first, then reuse the result for every query. | 아이 멀티플라이 키즈 앤 밸류즈 퍼스트 / 덴 리유즈 더 리절트 포 에브리 쿼리 |
| That matrix stays the same size as the sequence grows. | 댓 메이트릭스 스테이즈 더 세임 사이즈 / 애즈 더 시퀀스 그로우즈 |
| Doubling the sequence length roughly doubles both the work and the temporary storage. | 더블링 더 시퀀스 렝쓰 / 러플리 더블즈 보쓰 더 워크 / 앤 더 템퍼레리 스토리지 |

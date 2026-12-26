# 25 · Flash Attention (Tiled) 면접 노트

[25번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/25_flash_attention.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/flash_attention.py)

**Query 하나를 고정하고 생각하자.** Key를 몇 개 읽었든 지금까지의 가중평균을 계산할 수 있으면 된다. 다음 블록을 읽을 때 필요한 건 이전 점수 전체가 아니라 행마다 최댓값 하나, 가중치의 합 하나, V의 가중합 벡터 하나다.

[손계산](#hand) · [세 가지 구현](#methods) · [이중 루프 모범 답안](#answer) · [실수 복기](#debug) · [검증](#tests) · [FA3·FA4 심화](#fa34) · [영어 면접](#english) · [20초 복습](#recap)

## 1. 한국어로 먼저 이해하기

면접에서는 먼저 “각 query가 모든 key를 볼 수 있나요? 전체 점수 행렬을 저장하지 않고 일반 attention과 같은 출력을 내면 되나요?”라고 확인한다.

- **원문**에서 Q, K, V와 출력은 모두 `(B, S, D)`다. 배치별로 길이 S인 시퀀스를 처리하며, 토큰 하나는 D차원이다. 기본 `block_size=32`다. 마스크나 dropout은 없다.
- **구현 목표**는 Q 블록마다 모든 K/V 블록을 순회하며 online softmax를 계산하는 것이다. 수학적으로 일반 attention과 같은 값을 구하고, 부동소수점 결과는 허용 오차로 비교한다.
- **학습용 비교**로 전체 벡터화와 K/V만 나누는 풀이도 다룬다. 마지막 이중 루프 구현이 원문에 맞는 제출용 답안이다.

### 블록 크기가 4면 토큰 4개만 볼까?

노트북의 `(B, S, D) = (1, 8, 4)`에서 `block_size=4`는 **한 번에 읽는 토큰 수**다. D는 그대로 둔다. 아래 각 칸은 배치 하나의 4×4 점수 행렬이다.

| 바깥 루프 | 안쪽 j=0, K/V[0:4] | 안쪽 j=4, K/V[4:8] | 두 칸을 모두 처리한 뒤 |
|---|---|---|---|
| i=0, Q[0:4] | 왼쪽 위 | 오른쪽 위 | out[0:4] 저장 |
| i=4, Q[4:8] | 왼쪽 아래 | 오른쪽 아래 | out[4:8] 저장 |

표의 범위는 모두 시퀀스 축이다. **Q를 나누면 서로 독립인 출력 행이 나뉜다. K를 나누면 같은 행의 분모가 여러 조각으로 나뉜다.** 그래서 i가 바뀌면 상태를 초기화하고, j가 바뀌면 상태를 이어 간다. K와 V는 같은 토큰의 쌍이므로 항상 같은 범위를 읽는다.

<a id="hand"></a>

## 2. 한 행을 손으로 계산하기

한 query와 네 key의 점수를 $s_j=q\cdot k_j/\sqrt D$라고 하자. 일반 attention에서 이 query의 출력은 다음 가중평균이다.

$$
o=\sum_j \frac{e^{s_j}}{\sum_t e^{s_t}}v_j
=\frac{\sum_j e^{s_j}v_j}{\sum_j e^{s_j}}.
$$

계산이 쉬워지도록 점수에 자연로그를 쓴다. V는 한 차원으로 줄인다.

| 토큰 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| 점수 | 0 | ln 2 | ln 4 | ln 4 |
| 지수 가중치 | 1 | 2 | 4 | 4 |
| V | 2 | 5 | 8 | 10 |

전체 정답은 $(2+10+32+40)/(1+2+4+4)=84/11\approx7.6364$다. 두 토큰씩 따로 softmax를 적용하면 첫 블록의 출력은 4, 둘째는 9다. 단순 평균은 6.5다. 두 블록의 원래 가중치 합이 각각 3과 8이었기 때문이다. 합을 알고 있으면 $(3\times4+8\times9)/11$로 복원할 수 있다.

### 왜 최댓값을 빼고, 왜 다시 보정할까?

점수가 1000이면 float32에서 지수값이 넘친다. 분자와 분모에 같은 양수 $e^{-m}$을 곱하면 비율은 그대로다. $m=\max_j s_j$로 두면 모든 지수의 입력이 0 이하이고 적어도 하나의 가중치가 1이다. 유한한 점수를 가정하면 분모가 전부 0이 되는 일도 피한다.

지금까지 읽은 key 집합을 $T$라 할 때 **매 반복 후 아래 세 식이 성립**하도록 만든다.

$$
m=\max_{j\in T}s_j,\quad
\mathrm{sm}=\sum_{j\in T}e^{s_j-m},\quad
\mathrm{acc}=\sum_{j\in T}e^{s_j-m}v_j.
$$

### ① α는 어떻게 구할까? 가중치 하나부터 바꿔 보자

첫 블록의 최댓값은 $m=\ln 2$다. $e^{s_j-m}=e^{s_j}/e^m$이므로 이 예제에서 최댓값을 빼고 지수화하면 **원래 가중치를 모두 2로 나눈 값**이 나온다. 두 번째 블록까지 보면 최댓값은 $m'=\ln 4$다. 이제는 모두 4로 나눠야 한다.

| 과거 토큰 | 원래 가중치 | 이미 계산한 값 (÷2) | 지금 필요한 값 (÷4) |
|---|---:|---:|---:|
| 1 | 1 | ½ | ¼ |
| 2 | 2 | 1 | ½ |

이미 2로 나눈 값을 4로 나눈 값으로 바꾸려면 얼마를 곱할까? 두 토큰 모두 $2/4=1/2$을 곱하면 된다. 이 비율이 $\alpha$다. 부호가 헷갈리면 **필요한 값 ÷ 이미 계산한 값**으로 직접 구한다.

$$
\alpha
=\frac{e^{s_j-m'}}{e^{s_j-m}}
=e^{(s_j-m')-(s_j-m)}
=e^{m-m'}
=e^{\ln 2-\ln 4}=\frac12.
$$

점수 $s_j$가 약분되므로 같은 query 행의 모든 과거 토큰에 같은 비율을 쓸 수 있다. 최댓값이 커지면 과거 가중치는 작아져야 한다. 이때 $\alpha>1$이 나왔다면 뺄셈 순서를 확인한다.

### ② sm에는 왜 α를 곱할까?

과거 토큰을 다시 읽을 수 있다고 가정하고 네 토큰의 분모를 전부 새 기준으로 계산해 보자.

$$
\begin{aligned}
\mathrm{sm}_{\mathrm{new}}
&=\underbrace{(1/4+2/4)}_{\text{tokens 1, 2}}
 +\underbrace{(4/4+4/4)}_{\text{tokens 3, 4}}\\
&=\tfrac12\underbrace{(1/2+2/2)}_{\mathrm{sm}_{\mathrm{old}}}+(1+1)\\
&=\tfrac12\times1.5+2=2.75.
\end{aligned}
$$

두 번째 줄의 괄호 안은 이미 저장해 둔 1.5다. 과거 가중치를 하나씩 절반으로 줄여 더하든, 그 합을 한 번만 절반으로 줄이든 결과는 같다. 새 블록의 가중치 $p=[1,1]$은 이미 4로 나눴으므로 그대로 더한다.

### ③ acc에는 V도 들어가는데 왜 같은 α를 쓸까?

이번에는 같은 네 가중치 옆에 각 토큰의 값 $v_j$를 붙여 보자. V는 그대로이고, V 앞의 가중치만 바뀐다.

$$
\begin{aligned}
\mathrm{acc}_{\mathrm{new}}
&=\left(\tfrac14\cdot2+\tfrac24\cdot5\right)
 +\left(\tfrac44\cdot8+\tfrac44\cdot10\right)\\
&=\tfrac12\underbrace{\left(\tfrac12\cdot2+\tfrac22\cdot5\right)}_{\mathrm{acc}_{\mathrm{old}}}
 +(1\cdot8+1\cdot10)\\
&=\tfrac12\times6+18=21.
\end{aligned}
$$

여기서 $1\cdot8+1\cdot10$이 코드의 `p @ v_block`에 해당한다. V가 D차원 벡터여도 각 성분에 같은 가중치를 곱하므로 분배법칙이 그대로 성립한다. 그래서 `alpha`의 마지막 축 크기는 1이고 `acc`의 마지막 축 크기는 D여도 된다.

### ④ 어차피 나누면 α가 약분되지 않을까?

과거만 보면 맞다. 보정 전의 $6/1.5=4$와 보정 후의 $3/0.75=4$는 같다. **첫 블록의 평균은 유지된다. 달라지는 건 두 블록을 합칠 때 첫 블록이 차지하는 비중이다.**

| 계산 | 과거의 비중 | 최종 출력 |
|---|---:|---:|
| 보정 생략 | 1.5 / (1.5 + 2) ≈ 43% | (6 + 18) / (1.5 + 2) ≈ 6.8571 |
| 과거만 보정 | 0.75 / (0.75 + 2) ≈ 27% | (3 + 18) / (0.75 + 2) ≈ 7.6364 |

원래 가중치로도 첫 블록의 비중은 $(1+2)/(1+2+4+4)=3/11$로 약 27%다. 새 블록까지 합친 뒤 전체에 α를 곱하면 분자와 분모에서 약분되어 첫 줄의 잘못된 비중이 그대로 남는다.

### ⑤ 두 줄의 코드를 수식에서 복원하기

과거 key 집합을 $T$, 새 블록을 $U$라고 하자. 과거 항에만 다음 등식을 적용한다.

$$
e^{s_j-m'}=e^{s_j-m}\underbrace{e^{m-m'}}_{\alpha}.
$$

새 블록은 처음부터 $p_j=e^{s_j-m'}$로 계산한다. 과거 항에서만 공통 인수 $\alpha$를 합 밖으로 꺼낸다.

$$
\begin{aligned}
\mathrm{sm}_{\mathrm{new}}
&=\sum_{j\in T}\alpha e^{s_j-m}+\sum_{j\in U}p_j
=\alpha\,\mathrm{sm}_{\mathrm{old}}+\sum_{j\in U}p_j,\\
\mathrm{acc}_{\mathrm{new}}
&=\sum_{j\in T}\alpha e^{s_j-m}v_j+\sum_{j\in U}p_jv_j
=\alpha\,\mathrm{acc}_{\mathrm{old}}+\sum_{j\in U}p_jv_j.
\end{aligned}
$$

더하기 기호를 기준으로 왼쪽은 **과거 합의 기준 변경**, 오른쪽은 **새 토큰의 기여분**으로 읽는다.

```text
sm  = alpha * sm  + p.sum(dim=-1, keepdim=True)   # 0.5 × 1.5 +  2
acc = alpha * acc + p @ v_block                   # 0.5 × 6   + 18
```

| 단계 | 새 최댓값 | 과거 보정 α | 새 블록의 p | sm | acc |
|---|---|---:|---|---|---|
| 초기 | −∞ | — | — | 0 | 0 |
| 토큰 1, 2 | ln 2 | 0 | [½, 1] | 1.5 | ½×2 + 5 = 6 |
| 토큰 3, 4 | ln 4 | ½ | [1, 1] | ½×1.5 + 2 = 2.75 | ½×6 + 8 + 10 = 21 |

최종 출력은 $21/2.75=84/11$이다. 첫 블록의 1.5와 두 번째 블록의 2를 곧장 더하면 서로 다른 기준을 섞게 된다. 반대로 **큰 점수 블록을 먼저** 처리하면 다음 단계에서 최댓값은 그대로이고 $\alpha=1$이다. 새 가중치가 [¼, ½]가 되어 같은 결과를 얻는다.

### ⑥ 심화 · 두 블록을 각자 계산하면 어느 쪽에 α를 곱할까?

**기준이 바뀐 쪽에 곱한다.** 지금까지는 새 블록을 처음부터 전체 최댓값으로 계산했다. 이번에는 두 블록 A, B가 서로의 점수를 모르는 상태에서 각자 최댓값을 빼고 계산했다고 하자.

| 블록 | 자체 최댓값 | 자체 sm | 자체 acc | 전체 기준으로 바꿀 때 곱할 값 |
|---|---|---:|---:|---:|
| A (토큰 1, 2) | ln 2 | 1.5 | 6 | ½ |
| B (토큰 3, 4) | ln 4 | 2 | 18 | 1 |

공통 기준을 $M=\max(m_A,m_B)$로 잡고 $a=e^{m_A-M}$, $b=e^{m_B-M}$이라 두면

$$
\begin{aligned}
\mathrm{sm}&=a\,\mathrm{sm}_A+b\,\mathrm{sm}_B=0.5\times1.5+1\times2=2.75,\\
\mathrm{acc}&=a\,\mathrm{acc}_A+b\,\mathrm{acc}_B=0.5\times6+1\times18=21.
\end{aligned}
$$

**B를 먼저 읽고 A가 나중에 온다면?** 과거 B의 보정 계수는 1이다. 그런데 A의 자체 가중치 [½, 1]을 그대로 더하면 틀린다. 모범 답안의 `p = exp(attn_score_b - _mx)`는 A의 점수에서 처음부터 ln 4를 빼서 [¼, ½]을 만든다. A에 필요한 ½이 이미 반영된 것이다. **새 블록 자체의 최댓값을 빼는지, 지금까지의 전체 최댓값을 빼는지**가 핵심이다.

[Milakov와 Gimelshein의 Online Normalizer, 식 (4)](https://arxiv.org/pdf/1805.02867#page=4)는 두 블록의 최댓값과 분모를 이렇게 합친다. 여기서는 같은 분배법칙을 V의 가중합까지 확장했다. 어떤 순서로 합쳐도 같은 토큰 집합의 합을 나타내므로 여러 블록을 병렬로 계산한 뒤 쌍으로 합칠 수도 있다. 부동소수점에서는 덧셈 순서에 따라 작은 차이가 생길 수 있다.

<a id="methods"></a>

## 3. 수식에서 코드로 가는 세 가지 접근

아래 Python 블록은 위에서부터 순서대로 실행할 수 있다.

### A. 전체 벡터화로 정답 만들기

```python
import math
import torch

def reference(Q, K, V):
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
    return scores.softmax(dim=-1) @ V
```

`(B, S, D) @ (B, D, S) → (B, S, S)`. 마지막 축은 한 query가 비교하는 key들이다. 이 축을 따라 정규화하고 V를 곱한다. 모든 블록 쌍을 한 번에 벡터화해도 점수 원소를 전부 만들면 여전히 배치당 S²개다.

### B. K/V만 나눠서 누적식 익히기

이 예제의 중간 변수는 [Triton 공식 예제의 `_attn_fwd_inner`](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)에 맞췄다. C의 제출용 코드는 노트북의 이름을 따른다. 같은 행에서 **i는 Q 블록, j는 지금 읽는 K/V 블록**이다.

| 의미 | 노트북과 C | Triton과 B |
|---|---|---|
| 스케일을 적용한 점수 | `attn_score_b` | `qk` (최댓값을 빼기 전) |
| 이전 기준 → 갱신한 기준 | `mx` → `_mx` | `m_i` → `m_ij` |
| 과거 보정 계수 | `alpha` | `alpha` |
| 새 블록의 지수 가중치 | `p` | `p` |
| 이번 블록의 분모 기여분 | `p.sum(dim=-1, keepdim=True)` | `l_ij` |
| 누적 분모 | `sm` | `l_i` |
| 정규화 전 분자 | `acc` | `acc` |

`m_ij`는 과거까지 반영한 최댓값이고 `l_ij`는 이번 블록에서만 더할 양이다. 아래 코드는 자연지수와 0으로 초기화한 분모를 쓴다. Triton 예제는 분모를 1로 시작해도 첫 유한 블록에서 `alpha=0`이 곱해져 초기값이 사라진다.

처음에는 Q 전체를 하나의 큰 블록으로 보자. 그러면 출력 슬라이스를 신경 쓰지 않고 분자와 분모에 집중할 수 있다.

```python
def stream_kv(Q, K, V, block_size=32):
    m_i = Q.new_full((*Q.shape[:2], 1), -torch.inf)
    l_i = torch.zeros_like(m_i)
    acc = torch.zeros_like(Q)
    qk_scale = 1 / math.sqrt(Q.size(-1))

    for k, v in zip(K.split(block_size, dim=1), V.split(block_size, dim=1)):
        qk = (Q @ k.transpose(-2, -1)) * qk_scale
        m_ij = torch.maximum(m_i, qk.amax(dim=-1, keepdim=True))
        p = torch.exp(qk - m_ij)
        alpha = torch.exp(m_i - m_ij)
        l_ij = p.sum(dim=-1, keepdim=True)
        acc = alpha * acc + p @ v
        l_i = alpha * l_i + l_ij
        m_i = m_ij

    return acc / l_i
```

여기서 `qk`는 `(B, S, Bc)`다. 한 번에 처리할 query도 줄이고 싶다면 이 함수가 수행한 계산을 Q의 일부 행에 대해서만 반복하면 된다.

<a id="answer"></a>

### C. 이중 루프 모범 답안

노트북의 변수명을 그대로 쓴다. 원문에서는 `L_q = L_k = S`이고 `bl_q`는 아래 표의 `Br`이다. `Br`과 `Bc`는 현재 Q 블록과 K/V 블록의 실제 토큰 수다. 예를 들어 S=7, 블록 크기 3이면 길이가 3, 3, 1이다. 마지막 Q 블록과 첫 K 블록을 곱할 때는 Br=1, Bc=3이다.

```python
def flash_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_size=32):

    B, L_q, D = Q.size()
    L_k = K.size(1)
    out = torch.zeros_like(Q)

    for i in range(0, L_q, block_size):
        q_block = Q[:, i:i + block_size, :]
        bl_q = q_block.size(1)
        
        mx = Q.new_full((B, bl_q, 1), -torch.inf)
        sm = Q.new_zeros((B, bl_q, 1))
        acc = torch.zeros_like(q_block)

        for j in range(0, L_k, block_size):

            k_block = K[:, j:j + block_size, :]
            v_block = V[:, j:j + block_size, :]

            attn_score_b = q_block @ k_block.transpose(-2, -1) / math.sqrt(D)

            _mx = torch.maximum(
                mx, attn_score_b.amax(dim=-1, keepdim=True)
            )

            alpha = torch.exp(mx - _mx)
            p = torch.exp(attn_score_b - _mx)

            sm = alpha * sm + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + p @ v_block

            mx = _mx

        out[:, i:i + block_size, :] = acc / sm

    return out
```

**면접에서 막히면 출력의 모양부터 역산한다.** 한 query의 답은 D차원이다. 따라서 분자 `acc`도 D차원이고, 이를 나누는 분모는 스칼라 하나다.

| 연산 | 결과 shape | 의미 |
|---|---|---|
| `q_block @ k_block.transpose(-2, -1)` | (B, Br, Bc) | 각 query와 key의 내적 |
| `attn_score_b.amax(-1, keepdim=True)` | (B, Br, 1) | 새 블록만의 행별 최대 |
| `torch.maximum(mx, ...)` | (B, Br, 1) | 과거까지 포함한 행별 최대 |
| `p.sum(-1, keepdim=True)` | (B, Br, 1) | 새 분모 기여분 |
| `p @ v_block` | (B, Br, D) | Bc축으로 합산한 새 분자 기여분 |
| `acc / sm` | (B, Br, D) | 같은 행의 D개 성분을 같은 분모로 나눔 |

`new_full`과 `new_zeros`는 선택 사항이다. `Q.new_full(shape, -torch.inf)`는 여기서 `torch.full(shape, -torch.inf, dtype=Q.dtype, device=Q.device)`와 같다. `sm`은 `torch.zeros_like(mx)`로도 만들 수 있다. `acc`는 `q_block`과 모양이 같다. 초기 최댓값 −∞는 빈 집합을 나타내며 첫 유한 점수가 들어오면 보정 계수는 0이다.

### 계산량과 메모리 비교

$T=\min(S,\mathrm{block\_size})$라고 하자. 세 방법 모두 모든 query-key 쌍을 계산하므로 시간 복잡도는 $O(BS^2D)$다. 아래 공간은 입력과 최종 출력, 역전파를 위한 저장분을 제외한 순전파 작업 공간이다.

| 방법 | 최대 점수 shape | 추가 공간 | S=4096, T=32일 때 배치 하나의 최대 점수 원소 수 |
|---|---|---|---:|
| A 전체 | (B, S, S) | $O(BS^2)$ | 16,777,216 |
| B K/V만 분할 | (B, S, T) | $O(BST+BSD)$ | 131,072 |
| C 양쪽 분할 | (B, T, T) | $O(BT^2+BTD)$ | 1,024 |

**심화**로, 점수 타일의 크기와 학습 중 전체 메모리 사용량은 구분해야 한다. 이 Python 구현은 autograd가 여러 반복의 중간 텐서를 저장할 수 있다. 실제 GPU 커널의 속도나 학습 메모리 절감까지 보장하지 않는다. Python 루프 비용 때문에 작은 입력에서는 A가 더 빠를 수도 있다.

### 원 논문의 의사 코드가 내 풀이와 다른 이유

| 자료 | 바깥 → 안쪽 루프 | 반복 사이에 보관하는 출력 |
|---|---|---|
| [FlashAttention, Algorithm 1](https://arxiv.org/pdf/2205.14135#page=5) | K/V → Q | 지금까지의 정규화된 출력 |
| [FlashAttention-2, §3.1과 Algorithm 1](https://arxiv.org/pdf/2307.08691#page=6) | Q → K/V | 정규화 전 가중합. 마지막에 한 번 나눈다. |
| 이 문제 | Q → K/V | `acc`를 유지하고 마지막에 `acc / sm`을 쓴다. |

첫 방식에서 중간 출력이 4이고 분모가 1.5라면 다음 블록과 합칠 때 분자 $4\times1.5=6$을 복원할 수 있다. 두 번째 방식은 그 6을 계속 들고 간다. 그래서 **매번 나누어도 분모를 함께 보존하면 정확하다.** 이 문제에서는 중간 나눗셈을 생략하는 두 번째 방식이 더 간단하다.

[Triton 공식 Fused Attention 예제](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)의 `_attn_fwd_inner`에서 `m_i`, `l_i`, `acc`는 각각 여기의 `mx`, `sm`, `acc`다. 실제 코드도 이전 누적값에 α를 **곱한다**. 예제에서 `exp2`를 쓰는 이유는 점수에 미리 $\log_2 e$를 곱했기 때문이다. $2^{x\log_2 e}=e^x$이므로 노트에서는 `torch.exp`를 그대로 쓴다.

**면접에서 “왜 빨라질 수 있나요?”라고 물으면** GPU 메인 메모리(HBM)와 칩 내부의 빠른 메모리(SRAM) 사이에 어떤 데이터가 오가는지 설명한다. [원 논문 §3.1](https://arxiv.org/pdf/2205.14135#page=4)의 커널은 점수와 가중치 타일을 칩 안에서 바로 소비해 전체 행렬을 HBM에 썼다가 읽는 일을 피한다. 역전파 때는 필요한 타일을 다시 계산한다. 앞 표의 1,024는 점수 타일 한 개의 원소 수다. 이 숫자만으로 GPU 메모리 사용량이나 실행 시간을 예측할 수는 없다.

실무에서 [PyTorch SDPA](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)를 호출하면 CUDA 입력 조건에 따라 실행할 구현이 선택된다. 함수 이름만으로 FlashAttention 커널이 실행됐다고 단정할 수 없다.

<a id="debug"></a>

## 4. 실제 실수 복기

### 왜 첫 번째 블록은 되는데 두 번째에서 amax가 터졌나?

처음에는 K와 V에 모두 `i:i+block_size`를 써서 같은 범위를 반복해서 읽었다. 시작만 j로 고친 중간 버전에서 다음 오류가 발생했다.

```text
IndexError: amax(): Expected reduction dim -1 to have non-zero size.
```

| i, j | 당시 범위 j:i+4 | 올바른 범위 j:j+4 |
|---|---|---|
| 0, 0 | 0:4 | 0:4 |
| 0, 4 | 4:4 (비어 있음) | 4:8 |
| 4, 0 | 0:8 (너무 넓음) | 0:4 |
| 4, 4 | 4:8 | 4:8 |

두 번째 반복에서 K는 `(1, 0, 4)`가 된다. 행렬곱은 빈 열을 가진 `(1, 4, 0)`을 만들 수 있지만, 빈 행에서 최대를 고를 수는 없다. 오류가 난 줄보다 앞에서 `i, j, k_block.shape, attn_score_b.shape`를 확인하면 원인이 보인다. K와 V **양쪽 끝 인덱스**에 j를 쓴다.

### 왜 작은 예제에서 shape 오류가 숨어 있었나?

| 당시 코드 | 수정 코드 | 이유 |
|---|---|---|
| `mx, acc` 모두 `torch.zeros((L_q, L_k))` | `mx`는 (B, Br, 1), `acc`는 (B, Br, D) | 배치와 현재 query 행별로 관리한다. |
| `_mx = attn_score_b.amax(dim=-1)` | `_mx = torch.maximum(mx, attn_score_b.amax(-1, keepdim=True))` | 과거 최대를 유지하고 key 축 자리를 남긴다. |
| `sm = torch.sum(shifted)` | `sm = alpha * sm + p.sum(-1, keepdim=True)` | 지수화한 뒤 key 축만 더한다. |
| `torch.softmax(shifted, dim=-1)` | `p = torch.exp(attn_score_b - _mx)` | 블록별 정규화를 피하고 마지막에 한 번 나눈다. |

예를 들어 `(1, 4, 4) - (1, 4)`는 실행된다. 오른쪽부터 축이 정렬되어 query별 최대 4개가 **열 방향**으로 적용된다. 원하는 연산은 `(1, 4, 4) - (1, 4, 1)`이다. 합산에서도 `(1, 4, 1) + (1, 4)`가 `(1, 4, 4)`로 커진다. B=2, Br=3, Bc=1처럼 축 길이를 다르게 두면 이런 실수를 찾기 쉽다.

### 왜 sm과 acc를 다시 더하면 안 되나?

대화에서 생각했던 `sm = alpha * sm + sm`과 `acc = alpha * acc + acc`는 처음 값이 0이라 계속 0이다. 첫 블록 하나만 대입해도 이상함을 알 수 있다. 손계산에서는 첫 반복 직후 이미 sm=1.5, acc=6이어야 했다.

- 더하기 왼쪽은 **과거**다. `alpha * sm`과 `alpha * acc`가 이전 합을 새 기준으로 바꾼다.
- 오른쪽은 **이번 블록**이다. `p.sum(...)`과 `p @ v_block`이 새 토큰의 기여분이다.
- 두 합을 갱신한 뒤 `mx = _mx`로 넘긴다. 그 전에 mx를 덮어쓰고 alpha를 계산하면 항상 1이 된다.

<a id="tests"></a>

## 5. 검증하기

노트북의 디버그 셀은 `Match: True`이고 저장된 채점 결과는 4/4다. 채점은 일반 attention 일치, S=7에서 블록 크기 3, 블록 크기 4와 6의 결과 일치, Q에 gradient가 생기는지를 확인한다. 마지막 항목은 기울기 값의 정확성까지 검사하지는 않는다.

### 손계산을 그대로 재현하기

D=1이고 모든 Q가 1이면 점수는 K 그대로다. 따라서 모든 출력이 84/11이어야 한다. K와 V를 함께 뒤집으면 가장 큰 점수를 먼저 처리하게 된다. 정답은 동일해야 한다.

```python
q = torch.ones(1, 4, 1, dtype=torch.float64)
k = q.new_tensor([1, 2, 4, 4]).log().view(1, 4, 1)
v = q.new_tensor([2, 5, 8, 10]).view(1, 4, 1)
expected = torch.full_like(q, 84 / 11)

for fn in (reference, stream_kv, flash_attention):
    torch.testing.assert_close(fn(q, k, v), expected)
for fn in (stream_kv, flash_attention):
    torch.testing.assert_close(fn(q, k, v, 2), expected)
    torch.testing.assert_close(fn(q, k.flip(1), v.flip(1), 2), expected)
    torch.testing.assert_close(fn(q, k + 1000, v, 2), expected)
```

마지막 검사는 모든 점수에 같은 상수를 더해도 가중치의 비율이 유지되는 성질을 이용한다. 최댓값을 빼지 않고 지수화하면 이 입력에서 overflow가 발생한다.

### 추가 연습 · 경계 크기와 역전파

S=7에서 크기 1은 매번 한 토큰, 3은 마지막 한 토큰, 7과 10은 한 블록이다. 어떤 경우에도 같은 입력과 같은 출력 가중치를 사용하면 Q, K, V의 기울기까지 기준 구현과 일치해야 한다.

```python
torch.manual_seed(25)
inputs = tuple(torch.randn(2, 7, 5, dtype=torch.float64, requires_grad=True)
               for _ in range(3))
weight = torch.randn_like(inputs[0])
ref = reference(*inputs)
ref_grads = torch.autograd.grad(ref, inputs, grad_outputs=weight)

for fn in (stream_kv, flash_attention):
    for size in (1, 3, 7, 10):
        out = fn(*inputs, block_size=size)
        torch.testing.assert_close(out, ref)
        grads = torch.autograd.grad(out, inputs, grad_outputs=weight)
        for actual, expected_grad in zip(grads, ref_grads):
            torch.testing.assert_close(actual, expected_grad)
```

<a id="fa34"></a>

## 6. 심화 · FlashAttention-3와 4는 무엇을 더 줄였을까?

여기부터는 제출 범위 밖이다. 코드에서 `attn_score_b`와 `p @ v_block`은 행렬곱이고, 그 사이에 최댓값 계산과 지수화가 있다. GPU에서 이 연산들은 서로 다른 장치를 쓴다. **행렬곱만 두 배 빨라지면 전체 attention도 두 배 빨라질까?** 예를 들어 순차 실행에서 행렬곱 6μs, 나머지 4μs라면 10μs가 7μs로 줄어든다. 이 숫자는 설명용이다. 남은 4μs를 어떻게 다룰지가 다음 세대의 질문이다.

| 세대 | 해결하려는 문제 | 노트 코드에서 떠올릴 부분 |
|---|---|---|
| FA1 | 전체 점수 행렬을 GPU 메모리에 쓰고 읽는 비용 | 점수와 가중치를 블록 안에서 소비 |
| FA2 | 반복되는 정규화와 부족한 병렬성 | Q 블록별 독립 처리, 마지막에 `acc / sm` |
| FA3 · Hopper | 데이터 이동과 softmax 중에 행렬곱 장치가 기다리는 시간 | 다음 `attn_score_b`와 현재 `p` 계산을 겹침 |
| FA4 · Blackwell | 행렬곱에 비해 느린 지수 연산, 보정, 메모리 이동 | `exp` 작업 분산, 조건에 따라 `alpha * acc` 생략 |

### FA3 · 다음 블록에서 미리 계산할 수 있는 것은?

현재 블록 j의 `p`는 현재 점수가 있어야 계산된다. 반면 **다음 블록의 점수** $Q_i K_{j+1}^T$에는 현재 `mx`, `sm`, `acc`가 하나도 들어가지 않는다. 이 독립성이 출발점이다.

| 현재 처리 중인 일 | 동시에 진행할 수 있는 일 | 여전히 기다려야 하는 일 |
|---|---|---|
| 블록 j의 점수 계산 | 다음 K/V 타일을 칩 안으로 전송 | j의 점수를 쓰는 행별 최댓값 |
| 블록 j의 softmax 계산 | 다음 블록의 점수 행렬곱 | j의 가중치가 필요한 `p @ v_block` |

[FA3 논문 §3](https://arxiv.org/pdf/2407.08608)과 [저자들의 실행 순서 그림](https://pytorch.org/blog/flashattention-3/)을 볼 때는 다음 두 가지를 구분한다.

- **역할 분담** — 한 스레드 그룹은 TMA(Tensor Memory Accelerator)로 다음 타일을 가져오고, 다른 그룹은 준비된 타일로 연산한다.
- **연산 겹치기** — Hopper의 비동기 행렬곱 명령 WGMMA를 이용한다. 한 그룹이 softmax를 계산하는 동안 다른 그룹이 행렬곱을 수행하거나, 같은 그룹 안에서 다음 블록의 행렬곱을 미리 시작한다. 실제로는 버퍼와 동기화가 필요하다.

**FP8에서는 왜 Q와 K를 함께 변환할까?** 블록마다 양자화 스케일을 정해도 유난히 큰 성분 하나가 나머지 작은 성분의 표현 정밀도를 떨어뜨릴 수 있다. FA3 논문은 양자화 전에 같은 직교행렬 $R$로 Q와 K의 성분을 섞는 방법을 다룬다.

$$
(QR)(KR)^T=QRR^TK^T=QK^T.
$$

예를 들어 정규화한 Hadamard 변환은 $[8,0,0,0]$을 $[4,4,4,4]$로 바꿀 수 있다. 벡터 길이는 8로 유지되고 최대 절댓값은 줄었다. **내적 보존은 양자화 전의 수학적 성질**이다. FP8로 반올림한 뒤에는 오차가 남는다. 이 기법은 FP8 경로를 위한 선택이며 비동기 실행과는 별개다.

### FA4 · 최댓값이 커져도 α 보정을 미룰 수 있을까?

[FA4 논문 §3.1.4, 식 (6)](https://arxiv.org/pdf/2603.05451#page=9)의 핵심은 **최댓값과 지수 계산에 실제로 빼는 기준값을 구분**하는 것이다. 한 행에서 공통 기준 $r$을 쓰면

$$
\frac{\sum_j e^{s_j-r}v_j}{\sum_j e^{s_j-r}}
=\frac{e^{-r}\sum_j e^{s_j}v_j}{e^{-r}\sum_j e^{s_j}}
=\frac{\sum_j e^{s_j}v_j}{\sum_j e^{s_j}}.
$$

최댓값은 지수값을 1 이하로 제한하기 좋은 기준이다. 새 점수가 조금 커졌어도 수치 범위에 여유가 있으면 이전 기준을 유지할 수 있다. 그러면 과거 분자 벡터의 D개 성분을 모두 다시 곱할 필요가 없다.

**2절의 숫자로 비교하자.** 첫 블록이 끝나면 기준은 ln 2, `sm=1.5`, `acc=6`이다. 다음 두 점수는 모두 ln 4이고 V는 [8, 10]이다.

| 계산 방법 | 과거에 곱할 α | 새 p | 새 sm | 새 acc | 출력 |
|---|---:|---|---:|---:|---:|
| ln 4로 즉시 변경 | ½ | [1, 1] | 0.75 + 2 = 2.75 | 3 + 18 = 21 | 84/11 |
| ln 2를 그대로 유지 | 1 | [2, 2] | 1.5 + 4 = 5.5 | 6 + 36 = 42 | 84/11 |
| 잘못된 혼합 · 과거만 보정 생략 | 1 | [1, 1] | 3.5 | 24 | 48/7 |

두 번째 줄에서 $p=e^{\ln4-\ln2}=2$다. `p`는 아직 확률이 아니므로 1을 넘어도 된다. **α만 1로 바꾸면 세 번째 줄이 된다. 새 p를 계산할 때 빼는 기준도 그대로 둬야 한다.**

[공식 CuTe DSL 구현의 softmax.py](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/softmax.py)에서 `update_row_max`를 찾아보자. `row_max_old`는 노트의 `mx`, `row_max_new`는 `_mx` 후보, `acc_scale`은 `alpha`에 해당한다. 조건부 보정이 활성화되고 차이가 작으면 이전 기준을 유지하고 `acc_scale`을 1로 둔다. 다음은 한 행의 두 번째 블록만 재현한 실험이다.

```python
# 2절의 첫 블록 처리 결과와 두 번째 블록
row_max_old = math.log(2)
sm, acc = 1.5, 6.0
attn_score_b = torch.tensor([math.log(4)] * 2, dtype=torch.float64)
v_block = torch.tensor([8., 10.], dtype=torch.float64)

for rescale_threshold in (0., 8.):  # log2 단위
    row_max_new = max(row_max_old, attn_score_b.max().item())
    gap_log2 = (row_max_new - row_max_old) / math.log(2)
    if gap_log2 <= rescale_threshold:
        row_max_new = row_max_old

    acc_scale = math.exp(row_max_old - row_max_new)
    p = torch.exp(attn_score_b - row_max_new)
    new_sm = acc_scale * sm + p.sum()
    new_acc = acc_scale * acc + p @ v_block
    assert math.isclose((new_acc / new_sm).item(), 84 / 11)
    print(acc_scale, new_sm.item(), new_acc.item())
```

논문의 예시 임계값 8은 **밑이 2인 지수 단위**다. $2^8=256$이므로 자연지수 점수로는 $8\ln 2$에 해당한다. 매번 직전 블록의 최대와 비교하면 작은 상승이 계속 누적될 수 있다. 실제로 유지해 온 기준과 비교해야 한다. 위 실험은 산술 검증용이며 GPU에서 곱셈을 생략해 얻는 성능을 측정하지 않는다.

### FA4 · 보정 외에 무엇이 달라졌나?

[FA4 논문 §3](https://arxiv.org/pdf/2603.05451)은 Blackwell에서 행렬곱 처리량이 증가한 만큼 지수 연산 처리량과 공유 메모리 대역폭이 늘지 않았다는 점에 주목한다.

- **지수 연산** — 일부 $2^x$ 계산을 일반 곱셈·덧셈 장치로 분산한다. $x=n+f$로 나눠 $2^n$은 지수부로 처리하고 $2^f$는 다항식으로 근사한다. 조건부 보정의 대수적 동등성과 다항식의 근사 오차는 구분한다.
- **파이프라인과 역전파** — 비동기 행렬곱과 더 큰 타일에 맞춰 실행 순서를 바꾼다. 역전파에서는 전용 Tensor Memory에 중간값을 더 많이 두고, 두 스레드 블록이 협력하는 2-CTA 행렬곱으로 공유 메모리 접근과 원자적 덧셈을 줄인다.

<a id="english"></a>

## 7. 영어 라이브 코딩 스크립트

**Clarify** — “Can I assume every query attends to every key? I’ll return a tensor of shape B by S by D without building the full score matrix.”

**Explain** — “I’ll start with one query. Its output is a weighted sum of values divided by the sum of the weights. I can accumulate those two sums separately.”

**Implement** — “I’ll take a block of queries and scan all the keys and values. For each query, I’ll keep a running maximum, a scalar denominator, and a vector numerator.”

**Rescale** — “When the maximum increases, I multiply both old sums by the exponential of the old maximum minus the new one. That puts the old and new weights on the same scale.”

**Finish** — “Once I’ve seen all the keys, I divide each row by its denominator and write it back to the corresponding output slice.”

**Debug** — “The max reduction failed on an empty dimension. I printed the slice bounds and saw four to four. I used the query index for the end of the key slice. I’ll use j for both bounds of K and V.”

**Verify** — “I’ll compare against standard attention, then try seven tokens with a block size of three to check the last partial block.”

## 8. 영어 꼬리 질문과 답변

**Why do you divide by the square root of D?**  
If the components are independent, centered, and have unit variance, the dot product has variance D. Scaling keeps the scores from growing too spread out as D increases.

**Why can’t you average the outputs of two local softmax operations?**  
Each block has a different total weight. In our example, the two outputs are 4 and 9, but their weights are 3 and 8. I need those weights on a common scale to combine the outputs correctly.

**Why is the exponent old minus new?**  
I want to turn exp(score − old) into exp(score − new). Their required multiplier is exp(old − new). It can never exceed one because the running maximum never decreases.

**Can you remove the loops?**  
I can process independent query blocks in parallel. For keys, I can also merge partial results in a tree. I take the larger of the two maxima, rescale both partial sums to that maximum, and add them. Processing every block pair at once can use much more memory.

**Could you split only Q?**  
Yes. Each query block would see all keys at once, so I could use ordinary row-wise softmax. The score tile would still span the full key sequence. Splitting only K and V has the same peak score count but requires merging partial sums.

**Does this reduce the amount of arithmetic?**  
I still compute all query-key pairs. Tiling reduces the size of the score matrix I need at any one time. A Python implementation alone doesn’t guarantee a speedup.

**Would you use the same dtype for every tensor?**  
For half-precision inputs, I’d consider float32 for the running statistics and weighted sums. I’d also check the precision of the score computation and cast the final output back to the requested dtype.

**What changed from FlashAttention-3 to FlashAttention-4?**  
FA3 overlaps data movement, matrix multiplication, and softmax on Hopper. On Blackwell, matrix multiplication got faster relative to exponentials and memory traffic. FA4 addresses those costs with partial exponential emulation, conditional rescaling, and a redesigned pipeline.

**Why is skipping rescaling safe?**  
I keep the same reference for both the old sums and the new weights. That common factor cancels in the final ratio. I still switch references when the gap grows too large for the available numerical range.

<a id="recap"></a>

## 9. 면접 직전 20초 복습

- **i는 출력 행, j는 K/V 범위.** 둘 다 시퀀스 축이다. 실제 블록 길이는 슬라이스에서 읽는다.
- **행마다 스칼라 둘과 벡터 하나.** mx와 sm은 `(B, Br, 1)`, acc는 `(B, Br, D)`. 초기값은 −∞, 0, 0.
- **과거를 보정하고 현재를 더한다.** $m'=\max(m,\max_j s_j)$, $\alpha=e^{m-m'}$, $p=e^{s-m'}$.
- `sm = alpha * sm + p.sum(-1, keepdim=True)`, `acc = alpha * acc + p @ v_block`. 그다음 `mx = _mx`로 갱신한다.
- **j 루프가 끝나면** 해당 Q 위치에 `acc / sm`을 쓴다.

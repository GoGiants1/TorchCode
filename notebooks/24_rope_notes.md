# 24 · Rotary Position Embedding (RoPE) 면접 노트

[24번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/24_rope.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/rope.py)

**토큰 하나를 한 행으로 그리자.** 행 번호가 회전각에 들어간다. 같은 행에서 옆으로 두 칸씩 묶은 값이 회전할 좌표다.

## 1. 한국어로 먼저 이해하기

원문에서 Q와 K는 모두 `(B, S, D)`이고 출력 두 개도 각각 같은 shape이다. 면접에서는 위치가 0에서 시작하는지, 짝수인 `D`에서 이웃한 좌표끼리 묶는지 확인한다. 이 문제는 Q와 K를 회전시켜 반환하면 끝이다. Attention score 계산은 그다음 단계다.

### 토큰 축은 어디에 쓰일까?

배치 하나에서 `S=3, D=4`라고 하자. 세 토큰에 똑같은 벡터를 넣으면 위치가 미치는 효과만 볼 수 있다.

| 위치 p | 입력 벡터 | 첫 쌍 (d0, d1)의 각도 | 둘째 쌍 (d2, d3)의 각도 |
|---|---|---|---|
| 0 | [1, 0, 1, 0] | 0 | 0 |
| 1 | [1, 0, 1, 0] | 1 | 0.01 |
| 2 | [1, 0, 1, 0] | 2 | 0.02 |

각도 단위는 라디안이다. 쌍 번호를 $i$라고 하면 위치가 한 칸 증가할 때마다 $\omega_i$만큼 더 돈다.

$$
\omega_i = 10000^{-2i/D}, \qquad \theta_{p,i} = p\,\omega_i
$$

$D=4$에서 첫 쌍은 $i=0$이라 한 칸에 1만큼, 둘째 쌍은 $i=1$이라 $1/\sqrt{10000}=0.01$만큼 돈다. 따라서 **같은 위치의 같은 쌍에는 Q와 K 모두 같은 각도**를 쓴다. 한 토큰 안에서도 쌍마다 회전 속도는 다르다.

### 위치 1의 출력 한 줄을 손으로 구하기

평면에서 $(1,0)$을 $\theta$만큼 돌리면 $(\cos\theta,\sin\theta)$가 된다. 수직인 $(0,1)$은 $(-\sin\theta,\cos\theta)$가 된다. 이 두 방향에 각각 $x,y$를 곱해 더하면 일반적인 회전 공식이 나온다.

$$
(x',y')=(x\cos\theta-y\sin\theta,\ x\sin\theta+y\cos\theta)
$$

위치 1의 두 쌍은 모두 $(1,0)$이므로 결과를 바로 쓸 수 있다.

```text
(d0, d1) → (cos 1,    sin 1)    ≈ (0.540302, 0.841471)
(d2, d3) → (cos 0.01, sin 0.01) ≈ (0.999950, 0.010000)
출력 한 행                         [0.540302, 0.841471, 0.999950, 0.010000]
```

옆 토큰의 값은 한 번도 쓰지 않았다. 이 계산에 필요한 정보는 현재 행의 값, 행 번호, 쌍 번호뿐이다.

### 왜 Q와 K를 둘 다 돌릴까?

한 쌍에서 위치 $m$의 Q와 위치 $n$의 K를 내적해 보자. 회전 행렬의 전치는 반대 방향 회전이므로 두 각도가 뺄셈으로 합쳐진다.

$$
(R(m\omega_i)q_m)^\top R(n\omega_i)k_n
= q_m^\top R((n-m)\omega_i)k_n
$$

내용을 고정하고 두 위치를 함께 3칸 옮겨도 각도 차이는 그대로다. 예를 들어 위치 (0, 1)과 (3, 4)의 내적은 같다. 실제 토큰 내용이 달라지면 같은 거리에서도 점수는 달라질 수 있다.

## 2. 수식에서 코드로

`pos`를 세로로, `i`를 가로로 놓으면 표의 각도를 한 번에 계산할 수 있다. 노트북에서 Q와 K에 반복한 회전 코드를 여기서는 한 함수로 묶었다.

```python
import torch

def apply_rope(q: torch.Tensor, k: torch.Tensor):
    B, S, D = q.shape
    pos = torch.arange(S, device=q.device)[:, None]        # (S, 1)
    i = torch.arange(D // 2, device=q.device)[None, :]    # (1, D//2)
    theta = pos / (10000 ** (2 * i / D))                  # (S, D//2)
    c, s = theta.cos(), theta.sin()

    def rotate(x):
        even = x[..., 0::2]  # (B, S, D//2)
        odd = x[..., 1::2]   # (B, S, D//2)
        x_new = even * c - odd * s
        y_new = even * s + odd * c
        pairs = torch.stack((x_new, y_new), dim=-1)  # (B, S, D//2, 2)
        return pairs.flatten(-2)                      # (B, S, D)

    return rotate(q), rotate(k)
```

`D//2`는 한 토큰의 평면 개수다. 예를 들어 `[a, b, c, d]`에서 `even=[a, c]`, `odd=[b, d]`다. 두 배열에서 같은 인덱스를 읽으면 원래 한 쌍이 나온다. 각도 표는 배치 전체가 공유하므로 `(S, D//2)`만으로 충분하다.

각도 표 계산에 $O(SD)$, 전체 회전에 $O(BSD)$ 시간이 든다. 공간은 각도 표에 $O(SD)$, 회전 중간값과 출력에 각각 $O(BSD)$가 든다.

## 3. 실제 실수 복기

### 위치 표를 만들 때 두 축을 무엇으로 잡을까?

```python
# 처음 작성한 코드
pos = torch.ones(L_q, L_k)

# 수정한 코드
pos = torch.arange(L_q).unsqueeze(1)
i = torch.arange(D // 2).unsqueeze(0)
theta = pos / 10000**(2 * i / D)
```

처음에는 모든 칸이 1이라 위치를 구분할 수 없었다. `(L_q, L_k)`는 Q와 K의 모든 조합을 비교할 때 쓰는 크기다. 여기서는 토큰 하나에 각도가 `D//2`개 필요하다. `arange(4)`는 정수 인덱스 0, 1, 2, 3을 만든다. `linspace(0, 4, 4)`는 양 끝을 포함해 4개를 뽑으므로 중간값이 달라진다.

### 슬라이싱 뒤에 어떤 축이 줄었나?

```python
q_even = q[:, 0::2, :]  # 처음  (1, 8, 16) → (1, 4, 16)
q_even = q[:, :, 0::2]  # 수정  (1, 8, 16) → (1, 8, 8)
```

첫 코드에서 odd까지 짝지으면 토큰 0과 토큰 1의 같은 열이 섞인다. 실제로 `cos_theta`가 `(8, 8)`이라 마지막 축 16과 8이 맞지 않았다. Q와 K의 even, odd 모두 마지막 축을 잘라야 토큰 8개가 그대로 남는다.

### 왜 stack까지 했는데 2/4였을까?

```python
# 처음에는 새 축이 배치 바로 뒤에 생겼다.
q_final = torch.stack((rotated_q_even, rotated_q_odd), dim=1)

# 쌍을 마지막에 모은 뒤 두 축을 합친다.
q_final = torch.stack((rotated_q_even, rotated_q_odd), dim=-1).flatten(-2)
```

`dim=-1`로 바꾼 직후에는 `[[a', b'], [c', d']]`까지 만들었다. `flatten(-2)`가 이걸 `[a', b', c', d']`로 펼친다. 이 한 단계가 빠져서 두 테스트가 함께 실패했다.

- **Output shapes**에서 기대한 `(2, 8, 64)` 대신 `(2, 8, 32, 2)`가 나왔다.
- **Preserves norm**에서 `norm(dim=-1)`이 출력의 좌표 두 개씩만 측정했다. 입력에서는 토큰 전체를 측정하므로 비교 단위가 달랐다.

Q와 K 모두 마지막 두 축을 합친 뒤 노트북에서 4/4를 통과했다.

## 4. 검증하기

[채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/rope.py)는 출력 shape, Q의 norm, 같은 위치의 Q·K를 함께 이동한 내적, 양쪽의 gradient를 확인한다.

**추가 연습**으로 회전 방향과 서로 다른 위치의 내적도 확인한다. 길이는 반대로 돌려도 보존되므로 숫자를 직접 비교해야 부호 오류를 잡을 수 있다. Q는 손계산한 첫 번째 방향, K는 수직인 두 번째 방향으로 잡는다. 위치 1의 K는 첫 좌표가 $-\sin(1)$이어야 한다. 아래 코드는 2절 풀이 다음에 실행한다.

```python
q = torch.tensor([[[1., 0., 1., 0.]]]).repeat(1, 3, 1)
k = torch.tensor([[[0., 1., 0., 1.]]]).repeat(1, 3, 1)
qr, kr = apply_rope(q, k)

assert qr.shape == kr.shape == (1, 3, 4)
for x, xr in [(q, qr), (k, kr)]:
    torch.testing.assert_close(xr[:, 0], x[:, 0])
    torch.testing.assert_close(xr.norm(dim=-1), x.norm(dim=-1))

expected_q = torch.tensor([0.540302, 0.841471, 0.999950, 0.010000])
expected_k = torch.tensor([-0.841471, 0.540302, -0.010000, 0.999950])
torch.testing.assert_close(qr[0, 1], expected_q, atol=1e-6, rtol=0)
torch.testing.assert_close(kr[0, 1], expected_k, atol=1e-6, rtol=0)

# 같은 내용으로 위치 (0, 1)과 (1, 2)를 비교한다.
torch.testing.assert_close(qr[0, 0] @ kr[0, 1], qr[0, 1] @ kr[0, 2])
```

## 5. 영어 라이브 코딩 스크립트

> Can I assume that Q and K have the same shape, D is even, and positions start at zero?
>
> I’ll take one token at a time conceptually. Each adjacent pair of features gives me a point in a plane.
>
> I’ll put positions in a column and pair indices in a row. Broadcasting gives me one angle per token and feature pair.
>
> I’ll use the same sine and cosine tables for Q and K. The even indices give me the x coordinates, and the odd indices give me the y coordinates.
>
> I see that my sequence length dropped from eight to four. I sliced the token axis. I’ll move the slice to the last axis.
>
> Now I have an extra axis of size two after stacking. I’ll flatten the last two axes to restore the input shape.
>
> I’ll check that position zero stays unchanged. Then I’ll rotate a unit vector at position one to check the sign of the sine term.

## 6. 영어 꼬리 질문과 답변

**Why rotate both queries and keys?**

The transpose of the query rotation reverses its angle in the dot product. That leaves the key angle minus the query angle, so shifting both positions together preserves the score for fixed inputs.

**Why does the norm stay the same?**

Each rotation preserves the sum of squares of its two coordinates. Adding those sums across all pairs gives the squared norm of the token.

**Could you use `torch.cat` here?**

Concatenating the two flat halves would give me all the x coordinates followed by all the y coordinates. Stacking on the last axis keeps each x next to its y. I can then flatten the pairs in order.

**Does RoPE require a quadratic attention matrix?**

I only need one angle per position and feature pair. The table takes $O(SD)$ space, and applying it to the batch takes $O(BSD)$ time.

## 7. 면접 직전 20초 복습

- **행은 위치, 옆 두 칸은 좌표.** $\theta_{p,i}=p/10000^{2i/D}$. Q와 K가 각도 표를 공유한다.
- `(S, 1)`과 `(1, D//2)`로 각도를 만들고 `[..., 0::2]`, `[..., 1::2]`로 좌표를 꺼낸다.
- $(xc-ys, xs+yc)$를 `stack(dim=-1)` → `flatten(-2)`로 복원한다.
- 위치 0은 그대로, 토큰 길이와 norm은 유지, 내적의 위치 항은 $n-m$.

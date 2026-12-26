# 22 · 2D Convolution 면접 노트

[22번 원문과 현재 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/22_conv2d.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/conv2d.py)

**출력 한 칸을 고정하면 무엇이 남을까?** `out[:, :, i, j]`에는 이미지마다 필터별 점수가 하나씩 들어간다. 따라서 결과는 `(B, C_out)`이어야 한다. 이 모양을 먼저 적으면 어느 축을 더해야 하는지 결정할 수 있다.

### 질문별로 다시 보기

| 궁금했던 점 | 찾아볼 곳 |
|---|---|
| H와 W는 어느 방향이고 왜 8×8이 6×6이 될까? | 1절 · 출력 좌표와 입력 좌표 |
| 출력 크기를 구한 다음 무엇을 할까? 왜 패딩은 튜플일까? | 2절 A · 패딩, 출력 초기화, 슬라이싱 |
| 왜 patch에만 축을 넣어도 될까? 마지막 세 축을 더하면 어떻게 될까? | 2절 A · 브로드캐스팅과 내적 |
| for문을 없애려면? 두 unfold의 결과는 어떻게 대응할까? | 2절 B와 C · 열 번호와 패치 위치 |
| 왜 2번과 3번 축일까? 6차원과 einsum은 어떻게 기억할까? | 2절 C · 축 세 쌍과 인덱싱 |
| shape은 맞는데 왜 값이 다를까? bias는 어떻게 더할까? | 3절 · 전체 합산과 bias 누락 재현 |

## 1. 한국어로 먼저 이해하기

면접에서는 “입력은 NCHW 순서이고, stride와 padding은 높이와 너비에 공통으로 쓰는 정수인가요? bias는 출력 채널마다 하나인가요?”라고 확인한다. 여기서는 노트북과 채점 예제에 맞춰 그렇게 가정한다.

원문은 `F.conv2d`와 `nn.Conv2d`를 구현에 쓰지 않고 stride와 padding을 지원하라고 한다. 제로 패딩에 `F.pad`를 써도 된다. 채점 힌트는 이중 반복문과 unfold를 모두 허용한다. 세 풀이 중 하나를 구현하면 된다.

| 텐서 | 축 순서 | 노트북 예제 |
|---|---|---|
| 입력 | 이미지 수, 입력 채널, 세로 행 수 H, 가로 열 수 W | `(1, 3, 8, 8)` |
| 가중치 | 필터 수, 입력 채널, 커널 높이 kH, 커널 너비 kW | `(16, 3, 3, 3)` |
| 선택적 bias | 출력 채널 | `(16,)` 또는 `None` |
| 출력 | 이미지 수, 출력 채널, 출력 높이, 출력 너비 | `(1, 16, 6, 6)` |

H는 Height로 위에서 아래로 세는 행 수, W는 Width로 왼쪽에서 오른쪽으로 세는 열 수다. `x[b, c, h, w]`에서 마지막 두 좌표는 **세로 먼저, 가로 다음**이다. RGB 입력에서 필터 하나는 세 채널을 모두 보고 출력 채널 하나를 만든다. 필터 16개는 출력 채널 16개를 만든다.

### 한 칸을 손으로 계산하기

입력 한 장, 채널 하나, stride 1, padding 0으로 시작한다. PyTorch와 같은 결과를 얻으려면 커널을 뒤집지 않고 적힌 방향대로 곱한다.

```text
입력 H=3, W=3       필터 0       필터 1
 1  2  3             1  0         1  0
 4  5  6             0  1         0 -1
 7  8  9             bias +2      bias -1
```

왼쪽 위 패치는 `[[1, 2], [4, 5]]`다. 필터 0은 대각선의 합에 2를 더해 `1 + 5 + 2 = 8`, 필터 1은 대각선의 차에서 1을 빼서 `1 - 5 - 1 = -5`가 된다. 오른쪽으로 한 칸 옮기면 대각선은 2와 6이다.

```text
출력 채널 0       출력 채널 1
  8  10             -5  -5
 14  16             -5  -5
```

RGB라면 필터 하나에도 채널이 셋 있다. 각 채널의 곱을 모두 합친 뒤 그 필터의 bias를 한 번 더한다.

### 출력 좌표에서 입력 좌표 찾기

패딩을 P, 이동 간격을 S라고 하자. 패딩된 입력의 마지막 가능한 시작 행은 `H + 2*P - kH`다. 시작 행을 0부터 S씩 늘리므로 0번째 위치까지 포함해 1을 더한다.

$$
H_{out}=\left\lfloor\frac{H+2P-kH}{S}\right\rfloor+1,\qquad
W_{out}=\left\lfloor\frac{W+2P-kW}{S}\right\rfloor+1
$$

예를 들어 W가 8이고 kW가 3이면 마지막 시작 열은 5다. S가 1이면 시작 열은 `0,1,2,3,4,5`, S가 2이면 `0,2,4`다. 출력 열 `j`가 2일 때 두 번째 경우의 입력 시작 열은 4다.

노트북의 8×8 입력에서 3×3 커널을 한 칸씩 옮기면 두 방향 모두 시작점이 6개다. 아래에서 각 괄호는 패딩이 없는 입력의 열 세 개를 나타낸다.

```text
출력 열 j       0 1 2 3 4 5 6 7   ← 입력 열
    0          [● ● ●]· · · · ·
    1           ·[● ● ●]· · · ·
    2           · ·[● ● ●]· · ·
    3           · · ·[● ● ●]· ·
    4           · · · ·[● ● ●]·
    5           · · · · ·[● ● ●]
```

## 2. 수식에서 코드로

패딩된 입력을 $X'$, 가중치를 $K$, 편향을 $\beta$라 하자. $i,j$는 출력 위치, $h,w$는 커널 안에서의 상대 위치다. bias가 없으면 마지막 항을 생략한다.

$$
Y_{boij}=\sum_{c,h,w} X'_{b,c,iS+h,jS+w}\,K_{o,c,h,w}+\beta_o
$$

아래 Python 블록은 위에서부터 순서대로 실행한다. 세 풀이를 비교할 수 있도록 노트북의 최종 풀이에 `my_conv2d`라는 이름을 썼다.

### 풀이 A · 공간만 순회하는 이중 for문

```python
import torch
import torch.nn.functional as F


def conv_loop(x, weight, bias=None, stride=1, padding=0):
    B, _, H, W = x.shape
    C_out, _, kH, kW = weight.shape
    out_H = (H + 2 * padding - kH) // stride + 1
    out_W = (W + 2 * padding - kW) // stride + 1

    padded_x = F.pad(x, (padding,) * 4)
    out = x.new_zeros(B, C_out, out_H, out_W)

    for i in range(out_H):
        for j in range(out_W):
            h, w = i * stride, j * stride
            patch = padded_x[:, :, h:h+kH, w:w+kW]
            out[:, :, i, j] = (patch.unsqueeze(1) * weight).sum(dim=(-3, -2, -1))

    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out
```

#### 출력 크기를 구한 다음 무엇을 할까?

1. 원본 H, W로 출력 크기를 계산했으면 `F.pad`로 입력 가장자리를 채운다.
2. `x.new_zeros`로 출력 공간을 만들고 **출력 위치** `i, j`를 순회한다.
3. `stride * i`와 `stride * j`에서 시작해 각각 kH행, kW열을 가져온다. 처음 작성한 긴 슬라이스는 정확했다. `h, w`에 시작점을 저장하면 같은 식을 두 번 쓰지 않아도 된다.

```text
원래 식   padded_x[:, :, stride*i:stride*i+kH, stride*j:stride*j+kW]
줄인 식   padded_x[:, :, h:h+kH, w:w+kW]
예시      i=1, j=2, stride=2, kH=kW=3 → padded_x[:, :, 2:5, 4:7]
```

#### F.pad는 왜 튜플을 받을까?

`F.pad`는 마지막 축부터 양끝의 크기를 한 쌍씩 받는다. NCHW에서는 `(왼쪽, 오른쪽, 위, 아래)`다. `(padding,) * 4`와 `(padding, padding) * 2`는 같다. `(padding) * 4`는 숫자 하나가 된다. 패딩된 입력에서 바로 잘라 오므로 시작 좌표에 P를 또 더하지 않는다.

`F.pad(x, pad, mode="constant", value=0)`에서 `pad`는 정수 시퀀스다. 리스트도 가능하다. 길이가 어느 축까지 채울지를 정하고, 각 값이 한쪽에 추가할 칸 수를 정한다. 정수 하나를 받는 이 문제의 `padding`을 네 방향으로 풀어 주는 이유다.

| pad | NCHW에서 채우는 방향 |
|---|---|
| `(1, 1)` | W 좌우 한 칸씩 |
| `(2, 1, 1, 0)` | 왼쪽 두 칸, 오른쪽 한 칸, 위 한 칸, 아래 0칸 |
| `(1, 1, 1, 1, 1, 1)` | W, H, C 양쪽에 한 칸씩 |

`p=2`일 때 `(p,) * 4`는 `(2, 2, 2, 2)`, `(p) * 4`는 8이다. 쉼표가 원소 하나짜리 튜플을 만든다. `p=0`이면 네 방향에 0칸을 추가하므로 풀이 A처럼 분기 없이 호출해도 된다.

```python
image = torch.tensor([[1, 2], [3, 4]])
padded = F.pad(image, (2, 1, 1, 0))
assert padded.tolist() == [
    [0, 0, 0, 0, 0],
    [0, 0, 1, 2, 0],
    [0, 0, 3, 4, 0],
]
p = 2
assert (p,) * 4 == (p, p) * 2
assert F.pad(image, [p] * 4).shape == (6, 6)
```

#### 곱셈과 sum 한 줄은 어떻게 동작할까?

**왜 weight에는 unsqueeze가 없어도 될까?** 브로드캐스팅은 오른쪽부터 축을 맞춘다. 부족한 맨 앞 축은 크기 1로 해석한다. 패치에는 배치와 입력 채널 사이에 필터 축이 필요해서 직접 넣는다.

```text
patch.unsqueeze(1)     B       1    C_in   kH   kW
weight                (1)    C_out  C_in   kH   kW
곱                     B     C_out  C_in   kH   kW
                                     -3    -2   -1   ← 합산
out[:, :, i, j]        B     C_out
```

`weight.unsqueeze(0)`을 명시해도 같다. `x.new_zeros`는 입력과 같은 dtype과 device에 출력 공간을 만든다.

예를 들어 B가 2이고 필터가 4개라면 한 위치에서 다음 8개의 내적이 필요하다. 각 칸은 합산 전에는 `(C_in, kH, kW)` 크기의 원소별 곱이고, 합산 후에는 숫자 하나다.

```text
              필터 0   필터 1   필터 2   필터 3
이미지 0       P₀·W₀    P₀·W₁    P₀·W₂    P₀·W₃
이미지 1       P₁·W₀    P₁·W₁    P₁·W₂    P₁·W₃
```

`patch * weight`를 바로 계산하면 B와 C_out이 같은 축에 놓인다. 2와 4라면 오류가 나고, 둘 다 2라면 이미지 0과 필터 0, 이미지 1과 필터 1만 짝지어져 교차 조합이 빠진다. `patch.unsqueeze(1)`이 두 축을 분리한다.

```python
patch = torch.arange(54.).reshape(2, 3, 3, 3)
filters = torch.arange(108.).reshape(4, 3, 3, 3)
product = patch.unsqueeze(1) * filters.unsqueeze(0)
assert product.shape == (2, 4, 3, 3, 3)
torch.testing.assert_close(product, patch.unsqueeze(1) * filters)
scores = product.sum(dim=(-3, -2, -1))
assert scores.shape == (2, 4)
torch.testing.assert_close(scores, product.sum(dim=(2, 3, 4)))
for b in range(2):
    for o in range(4):
        torch.testing.assert_close(scores[b, o], (patch[b] * filters[o]).sum())
```

### 풀이 B · F.unfold와 행렬곱

한 패치의 원소 수를 `D = C_in * kH * kW`, 위치 수를 `L = out_H * out_W`라 두자. `F.unfold`는 각 패치를 **열 하나**로 펼친다. 앞에서 손으로 계산한 예제의 첫 열은 왼쪽 위 패치다.

```text
                         출력 위치 (0,0) (0,1) (1,0) (1,1)
필터를 펼친 행                       패치를 펼친 열
                                    ┌ 1   2   4   5 ┐
[ 1  0  0  1 ]                      │ 2   3   5   6 │     [ 6  8  12  14 ]
[ 1  0  0 -1 ]          @           │ 4   5   7   8 │  =  [-4 -4  -4  -4 ]
                                    └ 5   6   8   9 ┘
           (2, 4)                        (4, 4)              bias 더하기 전
```

첫 행과 첫 열의 내적은 6이다. 각 열의 번호는 `i * out_W + j`라서 마지막 축을 높이와 너비로 다시 나누면 원래 공간 순서가 복원된다.

```python
def conv_matmul(x, weight, bias=None, stride=1, padding=0):
    B, _, H, W = x.shape
    C_out, _, kH, kW = weight.shape
    out_H = (H + 2 * padding - kH) // stride + 1
    out_W = (W + 2 * padding - kW) // stride + 1

    patches = F.unfold(x, (kH, kW), stride=stride, padding=padding)
    # (C_out, D) @ (B, D, L) -> (B, C_out, L)
    out = weight.flatten(1) @ patches
    out = out.reshape(B, C_out, out_H, out_W)
    if bias is not None:
        out += bias.view(1, -1, 1, 1)
    return out
```

여기서는 `F.unfold`가 패딩까지 처리한다. 노트북 예제에서는 필터마다 27개 값을 유지하고 위치 36개를 동시에 계산한다. `(16, 27) @ (1, 27, 36)`의 결과는 `(1, 16, 36)`이고 최종 모양은 `(1, 16, 6, 6)`이다.

### 풀이 C · Tensor.unfold와 einsum (노트북 최종 풀이)

#### 왜 입력의 2번, 3번 축을 선택할까?

`Tensor.unfold(dimension, size, step)`에서 세 인자는 각각 이동할 축, 창 크기, 이동 간격이다. 예를 들어 `[1, 2, 3, 4, 5]`에서 크기 3의 창을 한 칸씩 옮기면 시작점은 0, 1, 2이고 두 칸씩 옮기면 0, 2다.

```python
line = torch.arange(1, 6)
assert line.unfold(0, 3, 1).tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
assert line.unfold(0, 3, 2).tolist() == [[1, 2, 3], [3, 4, 5]]
```

입력에 처음부터 존재하는 축은 `(0=B, 1=C_in, 2=H, 3=W)`다. 창을 위아래와 좌우로 옮기므로 H와 W를 고른다. **H_out과 W_out은 이동할 수 있는 위치를 센 결과**다. 배치와 채널은 각 위치에서 전부 필요하므로 그대로 둔다.

**이중 for문의 두 반복 변수 `i, j`가 그대로 텐서의 두 축이 된다.** 여섯 축은 두 개씩 묶어 읽는다.

```text
                 이미지와 채널    패치 위치       패치 내부 좌표
                    b   c          i   j             h   w
patches            (B, C_in,   H_out, W_out,        kH, kW)
patches[:, :, i, j] (B, C_in,                        kH, kW)
```

노트북 예제에서 `(1, 3, 6, 6, 3, 3)`은 이미지 한 장에 패치 위치가 6×6개 있다는 뜻이다. 위치 하나를 고르면 RGB 세 채널에 걸친 3×3 영역이 남는다. **어느 패치인가**는 `i, j`가, **그 안의 어느 값인가**는 `c, h, w`가 정한다.

`x.unfold(dimension, size, step)`은 선택한 축을 창의 개수로 바꾸고, 창 내부를 나타내는 축을 맨 뒤에 붙인다. 첫 호출 뒤에도 너비 축은 3번이다.

```text
패딩 후                (B, C_in, H_pad, W_pad)
.unfold(2, kH, stride) (B, C_in, H_out, W_pad, kH)
.unfold(3, kW, stride) (B, C_in, H_out, W_out, kH, kW)
                         b    c      i      j   h   w
```

직접 확인하려면 출력 위치 `(2, 4)`를 고른다. stride 1, padding 0이면 입력의 2~4행과 4~6열이다. 첫 채널에서 패치 중앙은 원본의 3행 5열이므로 0부터 채운 8×8 배열에서 값은 `3 * 8 + 5 = 29`다.

```python
x = torch.arange(1 * 3 * 8 * 8).reshape(1, 3, 8, 8)
patches = x.unfold(2, 3, 1).unfold(3, 3, 1)
assert patches.shape == (1, 3, 6, 6, 3, 3)
i, j = 2, 4
patch = patches[:, :, i, j]
assert patch.shape == (1, 3, 3, 3)
torch.testing.assert_close(patch, x[:, :, 2:5, 4:7])
assert patches[0, 0, i, j, 1, 1].item() == 29
```

#### 두 unfold가 꺼낸 패치는 어떻게 대응할까?

아래는 같은 위치를 서로 다른 모양으로 꺼내 비교하는 검사다. 위 예제의 `(2, 4)`는 한 행에 위치가 6개이므로 0부터 세어 16번 열이다.

```python
columns = F.unfold(x.float(), kernel_size=(3, 3))
assert columns.shape == (1, 27, 36)
column = i * patches.size(3) + j
assert column == 16
torch.testing.assert_close(columns[:, :, column], patch.float().flatten(1))
```

#### einsum은 무슨 연산일까?

`torch.einsum`은 축에 문자를 붙여 곱셈과 합산을 지정한다. 두 입력에서 같은 문자는 좌표를 맞추고, 서로 다른 문자는 독립적으로 조합한다. `->` 오른쪽이 출력 축과 순서를 정한다.

| 표기 | 의미 | 합산하는 축 |
|---|---|---|
| `i,i->` | 벡터 내적. `[1,2,3]`과 `[4,5,6]`이면 32 | i |
| `i,j->ij` | 벡터 외적. 모든 원소 쌍을 곱한다 | 없음 |
| `ik,kj->ij` | 행렬곱 | k |
| `bik,bkj->bij` | 배치별 행렬곱. 두 입력에 있는 b를 유지한다 | k |
| `bchw,ochw->bo` | 한 위치에서 이미지와 필터의 모든 조합 | c, h, w |
| `bcijhw,ochw->boij` | 전체 위치에서 같은 내적을 수행 | c, h, w |

```python
a, b = torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])
assert torch.einsum("i,i->", a, b).item() == 32
torch.testing.assert_close(torch.einsum("bchw,ochw->bo", patch.float(), filters),
                           (patch.float().unsqueeze(1) * filters).sum((-3, -2, -1)))
```

한 위치의 내적을 `bchw,ochw->bo`로 쓴 뒤 모든 위치를 보존하도록 입력과 출력에 `ij`를 넣으면 된다. 같은 문자는 같은 좌표를 가리키고, 화살표 오른쪽에서 빠진 `c,h,w`를 합산한다.

```python
def my_conv2d(x, weight, bias=None, stride=1, padding=0):
    kH, kW = weight.shape[-2:]
    if padding:
        x = F.pad(x, (padding,) * 4)
    patches = x.unfold(2, kH, stride).unfold(3, kW, stride)
    out = torch.einsum("bcijhw,ochw->boij", patches, weight)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out
```

### 연산량과 메모리

세 풀이의 곱셈과 누적 비용은 모두 $O(B\,C_{out}\,L\,D)$다. 출력 자체는 $O(B\,C_{out}\,L)$이다. 아래는 출력, 패딩된 입력, 역전파용 저장 공간을 제외한 순전파의 주요 중간값이다.

| 풀이 | 주요 중간값 | 선택 기준 |
|---|---|---|
| A | 한 위치의 곱 $O(B\,C_{out}\,D)$ | 축을 설명하기 쉽지만 Python에서 L번 반복한다. |
| B | 펼친 패치 $O(B\,D\,L)$ | 행렬곱을 활용하며 겹치는 패치에 같은 입력값을 여러 번 저장한다. |
| C | 두 unfold는 원본 저장 공간을 공유하는 뷰 | 패치 뷰 자체는 추가 데이터가 필요 없다. einsum 내부에서 복사나 임시 버퍼가 생길 수 있다. |

벡터화로 줄이는 것은 Python 반복 횟수다. 실제 속도와 최대 메모리는 입력 크기와 실행 환경에서 측정해야 한다.

## 3. 실제 실수 복기

### 출력 모양은 맞는데 모든 필터 값이 같았다면

처음 적은 식과 직접 떠올린 수정안을 비교해 보자.

```text
product = patch.unsqueeze(1) * weight.unsqueeze(0)

처음    out[:, :, i, j] = product.sum()
수정    out[:, :, i, j] = product.sum(dim=(-3, -2, -1))
```

손계산 예제의 첫 위치에서 bias를 더하기 전 정답은 `[6, -4]`다. 전체를 더하면 스칼라 2가 되고, 대입할 때 두 칸에 복제돼 `[2, 2]`가 된다. 배치가 여러 개면 다른 이미지의 값까지 섞인다. **대입이 성공해도 우변의 shape을 확인한다.**

### bias를 빠뜨려서 값이 달랐다

노트북 디버그 셀은 `my_conv2d(x, w)`로 호출하므로 bias를 생략해도 통과할 수 있다. 채점의 `Matches F.conv2d`는 실제로 bias를 전달한다.

```diff
+    if bias is not None:
+        out = out + bias.view(1, -1, 1, 1)
     return out
```

bias를 빠뜨렸다면 `ref - out`은 채널별로 모든 위치에서 일정하다. 손계산 예제에서는 첫 채널이 전부 2, 둘째 채널이 전부 -1이다. 이 차이를 보면 패치 좌표를 다시 추적하기 전에 bias부터 확인할 수 있다.

`(C_out,)`을 그대로 더하면 마지막 축인 너비와 정렬된다. 특히 위 예제처럼 `C_out == W_out == 2`이면 오류 없이 열별로 더해질 수 있다. `(1, C_out, 1, 1)`로 채널 축을 명시한다.

#### 두 문제를 한 번에 재현하기

손계산 예제에서 전체 합산은 두 필터의 값을 2로 같게 만든다. bias를 빼먹으면 두 채널에 각각 2와 -1만큼 차이가 남는다. 아래에서 `bias[:, None, None]`은 3차원이지만 덧셈 시 맨 앞의 배치 축이 자동으로 맞춰진다.

```python
first_patch = torch.tensor([[1., 2.], [4., 5.]])
kernels = torch.tensor([[[1., 0.], [0., 1.]], [[1., 0.], [0., -1.]]])
products = first_patch * kernels.view(1, 2, 1, 2, 2)
wrong = torch.empty(1, 2)
wrong[:] = products.sum()
assert wrong.tolist() == [[2., 2.]]
assert products.sum((-3, -2, -1)).tolist() == [[6., -4.]]

raw = torch.tensor([[[[6., 8.], [12., 14.]], [[-4., -4.], [-4., -4.]]]])
bias = torch.tensor([2., -1.])
correct = raw + bias.view(1, -1, 1, 1)
torch.testing.assert_close(correct, raw + bias[None, :, None, None])
torch.testing.assert_close(correct, raw + bias[:, None, None])
torch.testing.assert_close(correct - raw, bias[:, None, None].expand_as(raw))
assert (raw + bias)[0, 0, 0].tolist() == [8., 7.]
assert correct[0, 0, 0].tolist() == [8., 10.]
```

## 4. 검증하기

저장된 노트북의 최종 풀이 결과는 `(1, 16, 6, 6)`, `Match: True`, 채점 5/5다. 채점은 출력 모양, bias 포함 값, 패딩, stride, 입력과 가중치의 기울기 존재 여부를 확인한다.

아래 첫 검사는 손계산한 두 채널을 그대로 비교한다. 두 번째는 추가 연습이다. 입력 7×10, 커널 2×3, 패딩 1, stride 2이면 출력은 4×5다. 같은 상류 기울기를 넣어 입력, 가중치, bias의 기울기 값도 비교한다. `F.conv2d`는 검증용 기준으로만 사용한다.

```python
solutions = (conv_loop, conv_matmul, my_conv2d)
x = torch.arange(1., 10.).reshape(1, 1, 3, 3)
w = torch.tensor([[[[1., 0.], [0., 1.]]], [[[1., 0.], [0., -1.]]]])
b = torch.tensor([2., -1.])
expected = torch.tensor([[[[8., 10.], [14., 16.]], [[-5., -5.], [-5., -5.]]]])
for fn in solutions:
    torch.testing.assert_close(fn(x, w, b), expected)

torch.manual_seed(0)
args = tuple(torch.randn(shape, dtype=torch.double, requires_grad=True)
             for shape in [(2, 3, 7, 10), (4, 3, 2, 3), (4,)])
ref = F.conv2d(*args, stride=2, padding=1)
assert ref.shape == (2, 4, 4, 5)
grad = torch.randn_like(ref)
expected_grads = torch.autograd.grad(ref, args, grad)
for fn in solutions:
    out = fn(*args, stride=2, padding=1)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out, args, grad), expected_grads)
```

검증 결과 세 구현 모두 채점 5개씩 총 15개를 통과했다. 위 손계산 결과와 직사각형 커널의 출력 및 세 기울기도 모두 일치했다.

## 5. 영어 라이브 코딩 스크립트

> Can I assume NCHW input, one stride for both axes, and symmetric zero padding?
>
> I'll start with one output location. I need one score per image and filter, so my target shape is B by C out.
>
> I'll multiply the output coordinates by the stride to find the top-left corner of the patch.
>
> I'll insert a filter axis into the patch and sum over the input channels and the two kernel dimensions.
>
> I almost summed over the batch and filters as well. Let me check the shape before assigning the result.
>
> I missed the bias. I'll reshape it so each channel gets the same offset at every location.
>
> To remove the loops, I'll put each patch in a column and each filter in a row. One matrix multiplication gives me all the scores.
>
> I can also keep the window positions as two separate axes. I'll unfold height first, then width. In einsum, I'll keep the batch, filter, row and column indices and sum over the input channels and kernel coordinates.

> I'll check two filters by hand, then compare the outputs and gradients with PyTorch.

## 6. 영어 꼬리 질문과 답변

**Why does the output size include a plus one?**

The first window starts at zero. Even if the kernel fits exactly once, I still get one output.

**Why can you skip weight.unsqueeze(0)?**

Broadcasting aligns dimensions from the right. The missing leading batch dimension acts like a singleton. I still need to insert the filter dimension inside the patch shape.

**How would you catch a bias bug that passes a shape check?**

I'd use two distinct biases and zero weights. Each output channel should be constant across the entire image. If the values vary by column, I aligned the bias with width.

**How do you know the matrix product preserves spatial order?**

Column i times output width plus j holds the patch for location (i, j). The matrix product keeps that column index, so reshaping restores the spatial layout.

**How do you remember the six dimensions of the patch tensor?**

I group them in pairs. The first pair identifies the image and channel. The next pair replaces my two loop indices. The last pair locates a pixel inside the window.

**Does Tensor.unfold guarantee lower peak memory?**

It returns a view, but the contraction may need a contiguous copy. I'd profile the full operation before making a memory claim.

## 7. 면접 직전 20초 복습

- H는 행, W는 열. 각 축의 출력 길이는 `(N + 2*P - K) // S + 1`.
- 출력 `(i, j)` → 패딩된 입력의 `(i*S, j*S)`. 패딩은 한 번만.
- `(B, O, C, kH, kW)`에서 마지막 세 축만 합산 → `(B, O)`. bias는 `(1, O, 1, 1)`.
- 행렬곱은 필터 한 행 × 패치 한 열. `(O, D) @ (B, D, L) → (B, O, L)`.
- `bc | ij | hw`는 이미지·채널, for문의 두 위치 축, 창 내부 좌표. einsum은 `bcijhw,ochw->boij`. 남길 축은 배치, 출력 채널, 출력 행과 열.

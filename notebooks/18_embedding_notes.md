# 18 · Embedding Layer 면접 노트

[18번 원문과 내 풀이](https://github.com/GoGiants1/TorchCode/blob/master/notebooks/18_embedding.ipynb) · [채점 코드](https://github.com/GoGiants1/TorchCode/blob/master/torch_judge/tasks/embedding.py)

**ID 하나를 길이 D인 벡터 하나로 바꾼다.** 입력에서 ID가 있던 자리는 그대로 두고 맨 뒤에 벡터 축을 붙인다.

## 1. 한국어로 먼저 이해하기

원문은 `nn.Embedding` 없이 학습 가능한 `self.weight`를 `nn.Parameter`로 등록하고 `weight[indices]`로 조회하라고 명시한다. 초기화 분포는 자유다. 면접에서 이 힌트가 없다면 “같은 ID가 두 번 나오면 같은 벡터를 돌려주나요? 배치와 순서도 유지하나요?”부터 확인한다.

가능한 ID가 3개이고 벡터 길이가 2라면 다음처럼 한 행에 한 ID의 벡터를 저장할 수 있다.

| ID | 벡터 |
|---|---|
| 0 | [1, 2] |
| 1 | [3, 4] |
| 2 | [5, 6] |

입력 `[[2, 0], [2, 2]]`의 첫 번째 샘플은 2번과 0번 행을 차례로 읽어 `[[5, 6], [1, 2]]`가 된다. 두 번째 샘플은 같은 2번 행을 두 번 읽는다. 출력은 `(2, 2, 2)`다.

## 2. 수식에서 코드로

$V$는 ID 개수, $D$는 벡터 길이, $B$는 배치 크기, $T$는 시퀀스 길이다. 각 위치에서 ID가 행을 고르고, 그 행의 모든 열을 가져온다.

$$
W \in \mathbb{R}^{V \times D}, \qquad Y_{b,t,d} = W_{I_{b,t},d}.
$$

```python
import torch
import torch.nn as nn


class MyEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)  # (V, D)

    def forward(self, indices: torch.Tensor):
        return self.weight[indices]  # (B, T) -> (B, T, D)
```

`nn.Parameter`를 모듈 속성에 할당하면 `model.parameters()`에 등록된다. 기본값은 `requires_grad=True`다. 정수 ID가 몇 차원이든 출력 shape은 `indices.shape + (D,)`다.

ID가 총 $N$개라면 초기화 시간과 파라미터 공간은 각각 $O(VD)$다. 순전파는 $N$개 위치에 $D$개씩 복사하므로 시간과 출력 공간이 각각 $O(ND)$다. 역전파에서 이 구현은 전체 테이블 크기의 dense gradient를 만든다.

## 3. 실제 풀이 복기와 초기화 선택

노트북에서 `MyEmbedding(10, 4)`에 `[0, 3, 7]`을 넣었을 때 출력은 `(3, 4)`였고 첫 벡터도 0번 행과 일치했다. 채점 4개를 모두 통과했지만 초기화할 때 `FutureWarning`이 떴다.

```diff
 self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
-nn.init.normal(self.weight)
+nn.init.normal_(self.weight)
```

기존 이름은 사용 중단 예정이라 경고가 발생했다. 끝의 `_`는 기존 텐서에 직접 값을 쓴다는 뜻이다. `empty`는 메모리만 확보하므로 이 초기화 단계를 빼면 안 된다. 면접에서는 아래 한 줄로 같은 분포를 얻어도 된다.

```python
# Inside __init__
self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
```

### 추가 질문 · randn, Xavier, He 중 무엇을 고를까?

`torch.randn`은 표준정규분포에서 뽑는다. 평균 0과 표준편차 1은 분포의 특성이다. 작은 행렬의 실제 평균은 0과 다를 수 있다. `torch.rand`는 [0, 1) 균등분포에서 뽑는다.

| 방법 | 각 원소의 분산 | 선택 근거 |
|---|---|---|
| 표준정규분포 | $1$ | 이 문제에서 쓸 간단한 기본값 |
| Xavier, gain 1 | $2/(fan_{in}+fan_{out})$ | 선형층의 입력과 출력 차원을 함께 고려 |
| He, ReLU와 fan_in 기준 | $2/fan_{in}$ | ReLU를 거친 뒤 신호 크기가 줄어드는 효과를 보상 |

Uniform과 normal은 **분포 모양**이고, Xavier와 He는 **분산을 정하는 방식**이다. 그래서 Xavier uniform도 Xavier normal도 가능하다.

선형층의 출력 하나는 여러 항을 더한 값이다. 반면 ID 2를 조회하면 2번 행만 읽는다. 어휘가 3개에서 3만 개로 늘어도 한 출력에 더하는 항이 늘지 않는다. 따라서 여기서는 표준정규분포로 시작한다. 모델이 별도로 표준편차 0.02를 요구하면 `nn.init.normal_(self.weight, std=0.02)`로 맞춘다.

## 4. 검증하기

앞의 표를 그대로 넣어 난수와 무관하게 확인한다. 추가 연습으로 출력 전체를 더해 역전파해 보자. 2번 행은 세 번 쓰여 각 성분의 기울기가 3이고, 0번은 1, 사용하지 않은 1번은 0이어야 한다.

```python
emb = MyEmbedding(3, 2)
assert dict(emb.named_parameters())["weight"] is emb.weight
with torch.no_grad():
    emb.weight.copy_(torch.tensor([[1., 2.], [3., 4.], [5., 6.]]))

idx = torch.tensor([[2, 0], [2, 2]])
out = emb(idx)
expected = torch.tensor([[[5., 6.], [1., 2.]],
                         [[5., 6.], [5., 6.]]])
assert torch.equal(out, expected)

out.sum().backward()
assert torch.equal(emb.weight.grad, torch.tensor([[1., 1.], [0., 0.], [3., 3.]]))
```

## 5. Live coding without hints

**Interviewer** — Implement an embedding layer from scratch.

**Me** — Let me check the contract. Does each ID map to one trainable vector, shared across all positions and examples?

**Interviewer** — Yes. The input can also be a batch of sequences.

**Me** — So if I get two sequences of length three and each vector has four components, I should return a tensor of shape `(2, 3, 4)`. Can I assume valid integer IDs from zero through `V - 1` and use tensor indexing?

**Interviewer** — Yes. Please avoid the built-in embedding layer.

**Me** — I'll start with a single sequence, say `[2, 0, 2]`. The first and last outputs have to come from the same parameter. That tells me I need one vector per possible ID. I'll stack those vectors as rows in a `V` by `D` matrix.

**Me** — A simple loop would read row 2, then row 0, then row 2 and stack them. PyTorch can do that in one indexing operation. If I pass the whole ID tensor as the row index, I keep its shape and get all `D` columns at each position.

**Me** — Do you have a specific initialization in mind?

**Interviewer** — Pick a reasonable default.

**Me** — I'll use a standard normal distribution. Each output reads one row, so increasing the vocabulary size doesn't increase the number of terms in a sum. I'll register the table as an `nn.Parameter` and return `self.weight[indices]`.

**Me** — I'll test with known rows and a repeated ID. If I sum the outputs for `[2, 0, 2]`, I expect a gradient of two in every component of row 2, one in row 0, and zero in row 1.

**If a warning appears** — The values look right, but I see a deprecation warning. I'll switch from `normal` to `normal_` and rerun the tests to make sure the warning is gone.

## 6. Follow-up questions

**Why does indexing give the same result as a one-hot projection?**

A one-hot vector has a single one at position `i`. Multiplying it by the table selects row `i`. Direct indexing saves me from building an `N` by `V` tensor and doing a dense matrix multiplication.

**Do repeated IDs always produce a gradient equal to their count?**

Only when each occurrence contributes a gradient of one, as in our sum test. In general, autograd adds the upstream gradient vectors for all occurrences of the same ID.

**Does skipping unused rows in the forward pass also save gradient memory?**

Here the gradient is dense. Unused rows contain zeros, but they still take up memory. For a large vocabulary, I'd consider sparse gradients if the optimizer supports them.

**What if the input includes a negative ID?**

PyTorch indexing would count from the end. If negative IDs are invalid and the caller can't guarantee valid inputs, I'd check the bounds before indexing.

## Complexity & optimization · 영어로 말하기

순전파 시간·출력 공간 O(ND), 테이블 공간 O(VD).

**수식 읽기**　`O(ND)` → “big O of N times D” (빅 오 어브 엔 타임즈 디)

| 영어 답변 | 한글 발음 · /에서 잠깐 쉬기 |
|---|---|
| For each of N IDs, I copy a row of D values. | 포 이치 어브 엔 아이디즈 / 아이 카피 어 로우 어브 디 밸류즈 |
| That’s N times D values in the output. | 댓츠 엔 타임즈 디 밸류즈 / 인 디 아웃풋 |
| Direct indexing lets me skip the one-hot matrix and read only the rows I need. | 다이렉트 인덱싱 렛츠 미 / 스킵 더 원 핫 메이트릭스 / 앤 리드 온리 더 로우즈 아이 니드 |

## 7. 면접 직전 20초 복습

- 같은 ID는 같은 행을 공유한다. `W.shape == (V, D)`이고 `W[indices]`는 입력 뒤에 `D`를 붙인다.
- `nn.Parameter(torch.randn(V, D))` 또는 `empty` 다음 `nn.init.normal_`을 쓴다.
- 반복 ID의 기울기는 합산된다. `out.sum()`으로 검증하면 각 행의 등장 횟수가 보인다.

import copy
import random

import numpy as np
import torch
import torch.nn as nn

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# ========================================
# 1. 공통 실험 환경 설정
# ========================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)

EPOCHS = 5
LEARNING_RATE = 0.1


# ========================================
# 2. 숫자 이미지 데이터 준비
# ========================================

digits = load_digits()

# 8x8 이미지를 64개 숫자로 변환
X = digits.data.astype(np.float32) / 16.0
y = digits.target.astype(np.int64)

# 훈련 데이터 1280장, 테스트 데이터 517장
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=1280,
    random_state=42,
    stratify=y
)

X_train = torch.tensor(X_train)
X_test = torch.tensor(X_test)

y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

print("훈련 데이터:", len(X_train))
print("테스트 데이터:", len(X_test))


# ========================================
# 3. 딥러닝 모델 정의
# ========================================

class DigitModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 10)
        )

    def forward(self, x):
        return self.network(x)


# A, B, C 모두 동일한 초기 가중치 사용
initial_model = DigitModel()
initial_weights = copy.deepcopy(
    initial_model.state_dict()
)


# ========================================
# 4. 학습 함수
# ========================================

def train_model(method):

    model = DigitModel()
    model.load_state_dict(initial_weights)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    update_count = 0
    first_weights = None

    for epoch in range(EPOCHS):

        # 모든 방법에서 동일한 데이터 순서 사용
        generator = torch.Generator().manual_seed(42 + epoch)

        indices = torch.randperm(
            len(X_train),
            generator=generator
        )

        # B는 8장, A와 C는 32장 기준
        batch_size = 8 if method == "B" else 32

        for start in range(0, len(indices), batch_size):

            batch_indices = indices[start:start + batch_size]

            optimizer.zero_grad()

            if method == "C":

                # 8장씩 네 번 기울기 누적
                total_size = len(batch_indices)

                for small_start in range(0, total_size, 8):

                    small_indices = batch_indices[
                        small_start:small_start + 8
                    ]

                    outputs = model(
                        X_train[small_indices]
                    )

                    loss = criterion(
                        outputs,
                        y_train[small_indices]
                    )

                    # 32장 평균 기울기와 동일하게 계산
                    loss = loss * (
                            len(small_indices) / total_size
                    )

                    loss.backward()

            else:

                # A: 32장
                # B: 8장
                outputs = model(
                    X_train[batch_indices]
                )

                loss = criterion(
                    outputs,
                    y_train[batch_indices]
                )

                loss.backward()

            # 가중치 갱신
            optimizer.step()
            update_count += 1

            # 첫 번째 갱신 직후 가중치 저장
            if first_weights is None:
                first_weights = copy.deepcopy(
                    model.state_dict()
                )

        print(f"{method} 방법 {epoch + 1}에포크 완료")

    return model, update_count, first_weights


# ========================================
# 5. 정확도 계산
# ========================================

def calculate_accuracy(model):

    model.eval()

    with torch.no_grad():

        outputs = model(X_test)

        predictions = outputs.argmax(dim=1)

        correct = (
                predictions == y_test
        ).sum().item()

        accuracy = correct / len(y_test) * 100

    return correct, accuracy


# ========================================
# 6. 가중치 차이 계산
# ========================================

def weight_difference(weights1, weights2):

    max_diff = 0.0

    for key in weights1:

        diff = torch.abs(
            weights1[key] - weights2[key]
        ).max().item()

        max_diff = max(max_diff, diff)

    return max_diff


# ========================================
# 7. A, B, C 실험
# ========================================

results = {}

for method in ["A", "B", "C"]:

    print("\n==========================")
    print(f"{method} 방법 학습 시작")
    print("==========================")

    model, updates, first_weights = train_model(method)

    correct, accuracy = calculate_accuracy(model)

    results[method] = {
        "updates": updates,
        "first_weights": first_weights,
        "correct": correct,
        "accuracy": accuracy
    }


# ========================================
# 8. 최종 결과 출력
# ========================================

print("\n========== 최종 결과 ==========")

reference_weights = results["A"]["first_weights"]

for method in ["A", "B", "C"]:

    result = results[method]

    difference = weight_difference(
        reference_weights,
        result["first_weights"]
    )

    print(f"\n방법 {method}")

    print(
        f"첫 갱신 가중치 최대 차이: {difference:.12f}"
    )

    print(
        f"총 갱신 횟수: {result['updates']}"
    )

    print(
        f"정답 수: {result['correct']} / 517"
    )

    print(
        f"정확도: {result['accuracy']:.2f}%"
    )

print("\n모든 실험이 완료되었습니다!")
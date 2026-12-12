from typing import Self

import numpy as np


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -logits))


class LinearRegression:
    def __init__(self, ridge: float = 0.0):
        self.ridge = ridge

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        centered_x = x - x.mean(axis=0)
        centered_y = y - y.mean()
        if self.ridge:
            penalty = np.sqrt(self.ridge) * np.eye(x.shape[1])
            centered_x = np.vstack((centered_x, penalty))
            centered_y = np.concatenate((centered_y, np.zeros(x.shape[1])))
        self.weights = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
        self.intercept = y.mean() - x.mean(axis=0) @ self.weights
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weights + self.intercept


class LogisticRegression:
    def __init__(self, inverse_penalty: float = 1.0, max_iter: int = 100, tol: float = 1e-8):
        self.inverse_penalty = inverse_penalty
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, x: np.ndarray, y: np.ndarray) -> Self:
        if np.unique(y).size < 2:
            raise ValueError("Для обучения нужны оба класса")
        design = np.column_stack((np.ones(len(x)), x))
        penalty = np.eye(design.shape[1]) / self.inverse_penalty
        penalty[0, 0] = 0
        weights = np.zeros(design.shape[1])

        def loss(w: np.ndarray) -> float:
            logits = design @ w
            return np.sum(np.logaddexp(0, logits) - y * logits) + w @ penalty @ w / 2

        for _ in range(self.max_iter):
            probabilities = sigmoid(design @ weights)
            gradient = design.T @ (probabilities - y) + penalty @ weights
            curvature = probabilities * (1 - probabilities)
            hessian = (design.T * curvature) @ design + penalty
            step = np.linalg.solve(hessian, gradient)
            if gradient @ step < self.tol**2:
                break
            before = loss(weights)
            while loss(weights - step) > before and np.linalg.norm(step) > self.tol:
                step *= 0.5
            weights -= step
        self.intercept, self.weights = weights[0], weights[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.weights + self.intercept > 0).astype(int)

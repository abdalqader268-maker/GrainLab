"""Binary logistic regression using NumPy only. Labels must be 0 or 1."""
import numpy as np


def sigmoid(z):
    # exp(-log(1+exp(-z))) avoids overflow at either extreme.
    return np.exp(-np.logaddexp(0.0, -z))


def objective(theta, design, y, penalty):
    """Mean cross-entropy + half L2 penalty. First column is the intercept."""
    z = design @ theta
    reg = penalty * theta
    reg[0] = 0
    loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * theta @ reg
    p = sigmoid(z)
    gradient = design.T @ (p - y) / len(y) + reg
    curvature = (p * (1 - p))[:, None] * design
    hessian = design.T @ curvature / len(y)
    hessian[1:, 1:] += penalty * np.eye(len(theta) - 1)
    return loss, gradient, hessian


class Logistic:
    """Newton optimizer with backtracking for a small number of features."""
    def __init__(self, penalty=0.001, max_iter=80, tol=1e-9):
        self.penalty = penalty
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if self.penalty <= 0 or X.ndim != 2 or y.shape != (len(X),):
            raise ValueError("Use a positive penalty and aligned X, y.")
        if not np.isfinite(X).all() or set(np.unique(y)) != {0., 1.}:
            raise ValueError("Training requires finite features and both classes.")
        design = np.column_stack((np.ones(len(y)), X))
        theta = np.zeros(design.shape[1])
        self.history = []
        for _ in range(self.max_iter):
            loss, grad, hess = objective(theta, design, y, self.penalty)
            self.history.append(float(loss))
            if np.max(np.abs(grad)) < self.tol:
                self.intercept_, self.coef_ = theta[0], theta[1:]
                return self
            direction = np.linalg.solve(hess, grad)
            step = 1.0
            while step > 1e-12:
                proposal = theta - step * direction
                value = objective(proposal, design, y, self.penalty)[0]
                if value <= loss - 1e-4 * step * (grad @ direction) + 1e-14:
                    theta = proposal
                    break
                step *= 0.5
            else:
                raise RuntimeError("Backtracking failed.")
        raise RuntimeError("Newton optimizer did not converge.")

    def predict_proba(self, X):
        p = sigmoid(np.asarray(X) @ self.coef_ + self.intercept_)
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

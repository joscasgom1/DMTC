from abc import ABC, abstractmethod
from sklearn.base import clone
import numpy as np
from sklearn.linear_model import SGDRegressor, LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_poisson_deviance
from sklearn.linear_model import PoissonRegressor
import statsmodels.api as sm
import warnings
from sklearn.base import clone
import statsmodels.api as sm
from sklearn.model_selection import cross_val_score


class ModelProxy(ABC):
    """
    Common interface of the models of MB: fit_fast is used inside the VNS, fit_precise for the
    final models, cost is the SSE.
    """
    def __init__(self, base_model):
        self.base_model = base_model
        self.is_fitted = False

    @abstractmethod
    def fit_fast(self, X, y):
        """Fits the model quickly for use inside the VNS optimization loop."""
        pass

    @abstractmethod
    def fit_precise(self, X, y):
        """Fits the model with full accuracy for final solution refinement."""
        pass

    def predict(self, X):
        """Predictions of the fitted model."""
        return self.base_model.predict(X)

    def cost(self, X, y):
        """Sum of squared errors, or inf if the model has not been fitted."""
        if not self.is_fitted: return float('inf')
        y_pred = self.predict(X)
        return np.sum((y - y_pred) ** 2)
    
    def clone(self):
        """New unfitted proxy with the same configuration."""
        new_instance = self.__class__(clone(self.base_model))
        return new_instance

class LinearProxy(ModelProxy):
    def __init__(self, use_sgd=False, alpha=0.1, fit_intercept=True, base_model=None):
        """
        Ridge regression (alpha=0: least squares) or SGD (use_sgd=True, for very large N), with
        standardized features. fit_fast and fit_precise only differ in the iterations of SGD.
        """
        self.use_sgd = use_sgd
        self.alpha = alpha
        self.fit_intercept = fit_intercept

        # cloned model
        if base_model is not None:
            self.base_model = base_model
            
        elif use_sgd:
            # SGD needs standardized features
            self.base_model = make_pipeline(
                StandardScaler(), 
                SGDRegressor(
                    loss='squared_error', 
                    penalty='l2', 
                    alpha=0.0001, 
                    fit_intercept=True,
                    learning_rate='adaptive',   # reduces the learning rate when the loss stops improving
                    eta0=0.01,
                    random_state=42
                )
            )
        else:
            # exact solution; Ridge instead of LinearRegression for numerical stability
            self.base_model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept)
            )
            
        self.is_fitted = False

    def fit_fast(self, X, y):
        """Fit used inside the VNS (with SGD: max_iter=500, tol=1e-3)."""
        if self.use_sgd:
            regressor = self.base_model.steps[1][1]
            regressor.set_params(max_iter=500, tol=1e-3, n_iter_no_change=3)
        
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """Fit of the final models (with SGD: max_iter=2000, tol=1e-5)."""
        if self.use_sgd:
            regressor = self.base_model.steps[1][1]
            regressor.set_params(max_iter=2000, tol=1e-5, n_iter_no_change=10)
        
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def clone(self):
        """New unfitted LinearProxy with the same use_sgd and alpha."""
        from sklearn.base import clone
        return LinearProxy(use_sgd=self.use_sgd, alpha=self.alpha, base_model=clone(self.base_model))

class RidgeSmartProxy(ModelProxy):
    def __init__(self, alpha=1.0, base_model=None):
        """Ridge regression without standardization; fit_fast and fit_precise are the same."""
        if base_model is None:
            self.base_model = Ridge(alpha=alpha, fit_intercept=True)
        else:
            self.base_model = base_model
        
        self.alpha = alpha
        self.is_fitted = False

    def fit_fast(self, X, y):
        """Same as fit_precise."""
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """Same as fit_fast."""
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self
    
    def clone(self):
        """New unfitted RidgeSmartProxy with the same alpha."""
        return self.__class__(alpha=self.alpha)

class PoissonRidgeProxy(ModelProxy):
    """
    Poisson regression with a ridge penalty, with standardized features.
    fit_fast uses alpha/sqrt(n); fit_precise chooses the penalty by cross-validation on a grid
    around alpha/sqrt(n).
    """
    def __init__(self, alpha=1.0):
        super().__init__(base_model=None)
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = None
        self.best_alpha_ = alpha
        self.is_fitted = False

    @staticmethod
    def _poisson_deviance(y_true, y_pred):
        """Poisson deviance."""
        y_s = np.maximum(y_true, 1e-6)
        p_s = np.maximum(y_pred, 1e-6)
        return 2.0 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

    def fit_fast(self, X, y):
        """Fit used inside the VNS, with penalty alpha/sqrt(n)."""
        n = len(X)
        if n < 2:
            self.is_fitted = False
            return self

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.maximum(np.asarray(y, dtype=np.float64).ravel(), 0.0)

        X_scaled = self.scaler.fit_transform(X_arr)

        alpha_fast = self.alpha / np.sqrt(n)

        self.model = PoissonRegressor(
            alpha=alpha_fast,
            max_iter=100,
            tol=1e-3,
            fit_intercept=True,
            warm_start=False
        )
        self.model.fit(X_scaled, y_arr)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """
        Penalty chosen by k-fold cross-validation (k=5 if n>=50, else 3) on a grid around
        alpha/sqrt(n), then refitted on all the data. With n<20, fit_fast with a larger alpha.
        """

        n = len(X)

        if n < 20:
            self.alpha = max(self.alpha, 10.0 / max(n, 1))
            return self.fit_fast(X, y)

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.maximum(np.asarray(y, dtype=np.float64).ravel(), 0.0)

        X_scaled = self.scaler.fit_transform(X_arr)

        # grid around alpha/sqrt(n)
        alpha_anchor = self.alpha / np.sqrt(n)
        alpha_grid = [alpha_anchor * f for f in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]]

        n_splits = 5 if n >= 50 else 3

        best_alpha = alpha_anchor
        best_cost  = float('inf')

        for a in alpha_grid:
            try:
                scores = cross_val_score(
                    PoissonRegressor(alpha=a, max_iter=300, tol=1e-4, fit_intercept=True),
                    X_scaled, y_arr,
                    cv=n_splits,
                    scoring='neg_mean_poisson_deviance'
                )
                cost = -scores.mean()

                if cost < best_cost:
                    best_cost  = cost
                    best_alpha = a

            except Exception:
                continue

        self.best_alpha_ = best_alpha

        # final fit on all the data with the selected alpha
        self.model = PoissonRegressor(
            alpha=best_alpha,
            max_iter=500,
            tol=1e-5,
            fit_intercept=True
        )
        self.model.fit(X_scaled, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X):
        """Predictions, clipped at 1e-6."""
        if not self.is_fitted or self.model is None:
            return np.full(len(X), 1e-6)
        X_sc = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return np.maximum(self.model.predict(X_sc), 1e-6)

    def cost(self, X, y):
        """Poisson deviance, or 1e10 if the model has not been fitted."""
        if not self.is_fitted:
            return 1e10
        preds = self.predict(X)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        return self._poisson_deviance(y_arr, preds)

    def clone(self):
        """New unfitted PoissonRidgeProxy with the same alpha."""
        return PoissonRidgeProxy(alpha=self.alpha)

class PoissonModelProxy(ModelProxy):
    def __init__(self, alpha=1.0):
        """Poisson regression with standardized features; the cost is the Poisson deviance."""
        self.model = make_pipeline(
            StandardScaler(), 
            PoissonRegressor(alpha=alpha, max_iter=500)
        )
        self.is_fitted = False

    def fit_fast(self, X, y):
        """Not fitted with fewer than 2 observations."""
        if len(X) < 2: return
        self.model.fit(X, y)
        self.is_fitted = True

    def fit_precise(self, X, y):
        """Same as fit_fast."""
        self.fit_fast(X, y)

    def predict(self, X):
        """Predictions of the fitted model."""
        return self.model.predict(X)

    def cost(self, X, y):
        """Poisson deviance, or 1e10 if the model has not been fitted."""
        if not self.is_fitted: return 1e10
        preds = self.predict(X)
        
        preds = np.maximum(preds, 1e-6)
        
        return mean_poisson_deviance(y, preds) * len(y)

    def clone(self):
        """New unfitted PoissonModelProxy with the same alpha."""
        return PoissonModelProxy(alpha=self.model.named_steps['poissonregressor'].alpha)

class DecisionTreeProxy(ModelProxy):
    def __init__(self, max_depth=4, min_samples_leaf=5, criterion="squared_error",
                 cv_depth=False, base_model=None):
        """
        Regression tree (CART). fit_fast uses depth max(1, max_depth - 1) inside the VNS;
        fit_precise uses max_depth or, with cv_depth=True, the depth in 1..max_depth chosen by
        5-fold cross-validation.
        """
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.cv_depth = cv_depth
        self.best_depth_ = max_depth  # updated by fit_precise when cv_depth=True

        if base_model is not None:
            self.base_model = base_model
        else:
            self.base_model = DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                criterion=criterion,
                random_state=42
            )

        self.is_fitted = False

    def fit_fast(self, X, y):
        """Fit used inside the VNS, with depth max(1, max_depth - 1)."""
        if len(X) < 2:
            return self

        fast_depth = max(1, self.max_depth - 1 +1)
        self.base_model = DecisionTreeRegressor(
            max_depth=fast_depth,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            random_state=42
        )
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """
        Fit of the final models with depth max_depth or, with cv_depth=True, the depth chosen by
        5-fold cross-validation, refitted on all the data.
        """
        if len(X) < 2:
            return self

        if self.cv_depth and len(X) >= 20:
            n_splits = 5 if len(X) >= 50 else 3
            best_depth = 1
            best_score = float('inf')

            for d in range(1, self.max_depth + 1):
                candidate = DecisionTreeRegressor(
                    max_depth=d,
                    min_samples_leaf=self.min_samples_leaf,
                    criterion=self.criterion,
                    random_state=42
                )
                try:
                    scores = cross_val_score(
                        candidate, X, y,
                        cv=n_splits,
                        scoring='neg_mean_squared_error'
                    )
                    mse = -scores.mean()
                    if mse < best_score:
                        best_score = mse
                        best_depth = d
                except Exception:
                    continue

            self.best_depth_ = best_depth
        else:
            self.best_depth_ = self.max_depth

        self.base_model = DecisionTreeRegressor(
            max_depth=self.best_depth_,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            random_state=42
        )
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def clone(self):
        """New unfitted DecisionTreeProxy with the same configuration."""
        return DecisionTreeProxy(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            cv_depth=self.cv_depth
        )
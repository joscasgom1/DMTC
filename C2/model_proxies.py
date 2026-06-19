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
    Abstract base class for all model proxies.
    Defines the standard interface: fit_fast for VNS speed, fit_precise for final
    model quality, predict, cost (SSE), and clone.
    Args:
        base_model: The underlying sklearn-compatible model to wrap.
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
        """
        Returns predictions for the given feature matrix.
        Args:
            X: Feature matrix.
        Returns:
            Array of predictions.
        """
        return self.base_model.predict(X)

    def cost(self, X, y):
        """
        Computes the total SSE between true and predicted values.
        Returns inf if the model has not been fitted yet.
        Args:
            X: Feature matrix.
            y: True target values.
        Returns:
            Total sum of squared errors as a float.
        """
        if not self.is_fitted: return float('inf')
        y_pred = self.predict(X)
        return np.sum((y - y_pred) ** 2)
    
    def clone(self):
        """
        Returns a new unfitted instance of the proxy with the same base model configuration.
        Returns:
            A fresh proxy instance of the same class.
        """
        new_instance = self.__class__(clone(self.base_model))
        return new_instance

class LinearProxy(ModelProxy):
    def __init__(self, use_sgd=False, alpha=0.1, fit_intercept=True, base_model=None):
        """
        Proxy wrapping a Ridge regression (or SGD) inside a StandardScaler pipeline.
        fit_fast and fit_precise share the same model but differ in SGD iteration budget.
        Args:
            use_sgd: If True, uses SGDRegressor (for very large N). Defaults to False (Ridge/Cholesky).
            alpha: L2 regularization strength. 0.0 = pure OLS, >0 = Ridge. Defaults to 0.1.
            fit_intercept: Whether to fit an intercept term. Defaults to True.
            base_model: Optional pre-built pipeline to use directly.
        """
        self.use_sgd = use_sgd
        self.alpha = alpha
        self.fit_intercept = fit_intercept

        # Prioridad 1: Modelo clonado
        if base_model is not None:
            self.base_model = base_model
            
        # Prioridad 2: Construcción nueva
        elif use_sgd:
            # SGD con Standard Scaler OBLIGATORIO
            self.base_model = make_pipeline(
                StandardScaler(), 
                SGDRegressor(
                    loss='squared_error', 
                    penalty='l2', 
                    alpha=0.0001, 
                    fit_intercept=True,
                    learning_rate='adaptive', # CLAVE: Reduce learning rate si se atasca
                    eta0=0.01,
                    random_state=42
                )
            )
        else:
            # Solución exacta (Ridge) con Scaler. 
            # Ridge es mejor que LinearRegression pura por estabilidad numérica.
            self.base_model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept)
            )
            
        self.is_fitted = False

    def fit_fast(self, X, y):
        """
        Fits the linear model with relaxed convergence settings for fast VNS evaluation.
        When using SGD: max_iter=500, tol=1e-3.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
        if self.use_sgd:
            regressor = self.base_model.steps[1][1]
            regressor.set_params(max_iter=500, tol=1e-3, n_iter_no_change=3)
        
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """
        Fits the linear model with tight convergence settings for the final solution.
        When using SGD: max_iter=2000, tol=1e-5.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
        if self.use_sgd:
            regressor = self.base_model.steps[1][1]
            regressor.set_params(max_iter=2000, tol=1e-5, n_iter_no_change=10)
        
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def clone(self):
        """
        Returns a new unfitted LinearProxy preserving use_sgd and alpha configuration.
        Returns:
            Fresh LinearProxy instance.
        """
        from sklearn.base import clone
        return LinearProxy(use_sgd=self.use_sgd, alpha=self.alpha, base_model=clone(self.base_model))

class RidgeSmartProxy(ModelProxy):
    def __init__(self, alpha=1.0, base_model=None):
        """
        Lightweight proxy wrapping a plain Ridge regression (no pipeline, no scaler).
        Both fit_fast and fit_precise are identical since Ridge has a closed-form solution
        and is inherently fast and stable.
        Args:
            alpha: L2 regularization strength. Defaults to 1.0.
            base_model: Optional pre-built Ridge model.
        """
        if base_model is None:
            self.base_model = Ridge(alpha=alpha, fit_intercept=True)
        else:
            self.base_model = base_model
        
        self.alpha = alpha
        self.is_fitted = False

    def fit_fast(self, X, y):
        """
        Fits the Ridge model. Identical to fit_precise since Ridge has a closed-form solution.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self

    def fit_precise(self, X, y):
        """
        Fits the Ridge model with full data. Identical to fit_fast.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
        self.base_model.fit(X, y)
        self.is_fitted = True
        return self
    
    def clone(self):
        """
        Returns a new unfitted RidgeSmartProxy with the same alpha.
        Returns:
            Fresh RidgeSmartProxy instance.
        """
        return self.__class__(alpha=self.alpha)

class PoissonRidgeProxy(ModelProxy):
    """
    Poisson GLM with L2 (Ridge) regularization via sklearn's PoissonRegressor.
    Preferred over Lasso for correlated features (e.g. weather dummies) since Ridge
    distributes weight evenly rather than arbitrarily zeroing correlated features.
    fit_fast uses alpha/sqrt(n) as effective regularization for VNS speed.
    fit_precise searches the optimal alpha via k-fold CV centered around alpha/sqrt(n).
    Args:
        alpha: Base regularization scale. Effective alpha = alpha/sqrt(n). Defaults to 1.0.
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
        """Poisson Deviance."""
        y_s = np.maximum(y_true, 1e-6)
        p_s = np.maximum(y_pred, 1e-6)
        return 2.0 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

    def fit_fast(self, X, y):
        """
        Fits the Poisson model using alpha/sqrt(n) as effective regularization.
        Larger datasets get less regularization automatically.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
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
        Searches the optimal alpha via k-fold CV (k=5 if n>=50, else k=3).
        The grid is centered around alpha/sqrt(n) so it adapts to dataset size.
        Refits on all data with the best alpha found.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """

        n = len(X)

        if n < 20:
            self.alpha = max(self.alpha, 10.0 / max(n, 1))
            return self.fit_fast(X, y)

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.maximum(np.asarray(y, dtype=np.float64).ravel(), 0.0)

        X_scaled = self.scaler.fit_transform(X_arr)

        # Grid centrado alrededor de alpha/sqrt(n)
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

        # Reajuste final sobre todos los datos con el alpha ganador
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
        """
        Returns Poisson predictions (always positive, clipped at 1e-6).
        Args:
            X: Feature matrix.
        Returns:
            Array of non-negative predictions.
        """
        if not self.is_fitted or self.model is None:
            return np.full(len(X), 1e-6)
        X_sc = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return np.maximum(self.model.predict(X_sc), 1e-6)

    def cost(self, X, y):
        """
        Computes total Poisson deviance. Returns 1e10 if not fitted.
        Args:
            X: Feature matrix.
            y: True target values.
        Returns:
            Total Poisson deviance as a float.
        """
        if not self.is_fitted:
            return 1e10
        preds = self.predict(X)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        return self._poisson_deviance(y_arr, preds)

    def clone(self):
        """
        Returns a new unfitted PoissonRidgeProxy with the same initial alpha.
        Returns:
            Fresh PoissonRidgeProxy instance.
        """
        return PoissonRidgeProxy(alpha=self.alpha)

class PoissonModelProxy(ModelProxy):
    def __init__(self, alpha=1.0):
        """
        Simple proxy wrapping sklearn's PoissonRegressor inside a StandardScaler pipeline.
        Uses Poisson deviance as the cost metric.
        Args:
            alpha: L2 regularization strength. Defaults to 1.0.
        """
        self.model = make_pipeline(
            StandardScaler(), 
            PoissonRegressor(alpha=alpha, max_iter=500)
        )
        self.is_fitted = False

    def fit_fast(self, X, y):
        """
        Fits the Poisson pipeline. Skips silently if fewer than 2 samples are available.
        Args:
            X: Feature matrix.
            y: Target values.
        """
        if len(X) < 2: return
        self.model.fit(X, y)
        self.is_fitted = True

    def fit_precise(self, X, y):
        """Delegates to fit_fast (no separate precise phase for this proxy)."""
        self.fit_fast(X, y)

    def predict(self, X):
        """
        Returns Poisson predictions.
        Args:
            X: Feature matrix.
        Returns:
            Array of predictions.
        """
        return self.model.predict(X)

    def cost(self, X, y):
        """
        Computes total Poisson deviance scaled by cluster size.
        Returns 1e10 if not fitted.
        Args:
            X: Feature matrix.
            y: True target values.
        Returns:
            Total Poisson deviance as a float.
        """
        if not self.is_fitted: return 1e10
        preds = self.predict(X)
        
        preds = np.maximum(preds, 1e-6)
        
        return mean_poisson_deviance(y, preds) * len(y)

    def clone(self):
        """
        Returns a new unfitted PoissonModelProxy with the same alpha.
        Returns:
            Fresh PoissonModelProxy instance.
        """
        return PoissonModelProxy(alpha=self.model.named_steps['poissonregressor'].alpha)

class DecisionTreeProxy(ModelProxy):
    def __init__(self, max_depth=4, min_samples_leaf=5, criterion="squared_error",
                 cv_depth=False, base_model=None):
        """
        Proxy wrapping a CART-style DecisionTreeRegressor.

        The key levers for bias-variance trade-off are:
          - max_depth: limits tree depth (main complexity control).
          - min_samples_leaf: minimum observations required in each leaf
            (secondary control, avoids tiny/noisy leaves).
          - criterion: splitting criterion, either "squared_error" (classic CART)
            or "friedman_mse" (Friedman's improvement to MSE, often better).

        fit_fast uses a shallower tree (max(1, max_depth - 1)) for speed inside
        the VNS loop. fit_precise either uses the full max_depth or, when
        cv_depth=True, searches the optimal depth via cross-validation.

        Args:
            max_depth: Maximum tree depth. Defaults to 4.
            min_samples_leaf: Minimum samples per leaf node. Defaults to 5.
            criterion: Splitting criterion ('squared_error' or 'friedman_mse').
                       Defaults to 'squared_error'.
            cv_depth: If True, fit_precise searches the best depth in
                      [1 .. max_depth] via 5-fold CV. Defaults to False.
            base_model: Optional pre-built DecisionTreeRegressor to use directly.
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
        """
        Fits a shallower tree for speed inside the VNS optimization loop.
        Uses max(1, max_depth - 1) to reduce overfitting risk during shaking.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
        """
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
        Fits the tree with full depth (or optimal depth via CV if cv_depth=True).
        When cv_depth=True, performs 5-fold CV over depths [1 .. max_depth]
        and refits on all data with the best depth found.
        Args:
            X: Feature matrix.
            y: Target values.
        Returns:
            self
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
        """
        Returns a new unfitted DecisionTreeProxy with the same configuration.
        Returns:
            Fresh DecisionTreeProxy instance.
        """
        return DecisionTreeProxy(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            criterion=self.criterion,
            cv_depth=self.cv_depth
        )
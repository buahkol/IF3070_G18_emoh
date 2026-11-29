"""Regresi logistik biner dari awal menggunakan NumPy.

Model memakai batch (proximal) gradient descent. L1 dan Elastic Net diselesaikan
dengan soft-thresholding, sedangkan bias/intercept tidak diregularisasi.

Referensi metode proximal/soft-thresholding untuk L1:
https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np


class LogisticRegressionConvergenceWarning(UserWarning):
    """Peringatan ketika pelatihan berhenti sebelum toleransi tercapai."""


class LogisticRegressionScratch:
    """Klasifikasi logistik biner dengan regularisasi L1, L2, atau Elastic Net.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Besar langkah gradient descent. Fitur sebaiknya telah diskalakan.
    max_iter : int, default=1000
        Jumlah maksimum iterasi batch.
    alpha : float, default=0.01
        Kekuatan regularisasi pada objective rata-rata per sampel.
    penalty : {"l1", "l2", "elasticnet", None}, default="l2"
        Jenis regularisasi. Bias tidak pernah diregularisasi.
    l1_ratio : float, default=0.5
        Proporsi L1 untuk Elastic Net.
    tol : float, default=1e-6
        Ambang perubahan maksimum parameter untuk early stopping.
    class_weight : None, "balanced", atau dict, default=None
        Bobot kelas, misalnya ``{0: 1, 1: 2}`` untuk biaya FN dua kali FP.
    threshold : float, default=0.5
        Ambang default untuk mengubah probabilitas menjadi kelas.
    store_history : bool, default=False
        Simpan seluruh lintasan parameter untuk visualisasi kontur loss.
    verbose : bool, default=False
        Cetak perkembangan loss setiap 100 iterasi.
    """

    _VALID_PENALTIES = {None, "none", "l1", "l2", "elasticnet"}

    def __init__(
        self,
        learning_rate=0.1,
        max_iter=1000,
        alpha=0.01,
        penalty="l2",
        l1_ratio=0.5,
        tol=1e-6,
        class_weight=None,
        threshold=0.5,
        store_history=False,
        verbose=False,
    ):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.alpha = alpha
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.tol = tol
        self.class_weight = class_weight
        self.threshold = threshold
        self.store_history = store_history
        self.verbose = verbose

    @staticmethod
    def _sigmoid(z):
        """Sigmoid stabil tanpa overflow untuk nilai z yang ekstrem."""
        z = np.asarray(z, dtype=np.float64)
        result = np.empty_like(z)
        positive = z >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        result[~positive] = exp_z / (1.0 + exp_z)
        return result

    @staticmethod
    def _soft_threshold(value, strength):
        """Operator proximal untuk regularisasi L1."""
        return np.sign(value) * np.maximum(np.abs(value) - strength, 0.0)

    def _penalty_parameters(self):
        penalty = self.penalty.lower() if isinstance(self.penalty, str) else self.penalty
        if penalty == "none":
            penalty = None
        if penalty not in {None, "l1", "l2", "elasticnet"}:
            raise ValueError("penalty harus None, 'l1', 'l2', atau 'elasticnet'.")

        if penalty == "l1":
            return self.alpha, 0.0
        if penalty == "l2":
            return 0.0, self.alpha
        if penalty == "elasticnet":
            return self.alpha * self.l1_ratio, self.alpha * (1.0 - self.l1_ratio)
        return 0.0, 0.0

    def _validate_hyperparameters(self):
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate harus berupa angka positif.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter <= 0:
            raise ValueError("max_iter harus berupa bilangan bulat positif.")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha harus berupa angka non-negatif.")
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError("l1_ratio harus berada di antara 0 dan 1.")
        if not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol harus berupa angka non-negatif.")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold harus berada di antara 0 dan 1, inklusif.")
        if self.penalty not in self._VALID_PENALTIES:
            raise ValueError("penalty harus None, 'none', 'l1', 'l2', atau 'elasticnet'.")
        if isinstance(self.class_weight, dict):
            if set(self.class_weight) - {0, 1}:
                raise ValueError("class_weight hanya boleh memiliki kunci kelas 0 dan 1.")
            if any(weight <= 0 for weight in self.class_weight.values()):
                raise ValueError("Semua class_weight harus positif.")
        if self.class_weight is not None and not isinstance(self.class_weight, dict):
            if self.class_weight != "balanced":
                raise ValueError("class_weight harus None, 'balanced', atau dictionary.")

    @staticmethod
    def _as_feature_matrix(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X harus berupa matriks 2D yang tidak kosong.")
        if not np.isfinite(X).all():
            raise ValueError("X mengandung NaN atau nilai tak hingga; bersihkan data terlebih dahulu.")
        return X

    @staticmethod
    def _as_target_vector(y, n_samples):
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if y.shape[0] != n_samples:
            raise ValueError("Jumlah baris X dan y tidak sama.")
        if not np.isfinite(y).all() or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("Target harus biner dengan label 0 dan 1.")
        if np.unique(y).size != 2:
            raise ValueError("Pelatihan membutuhkan kedua kelas 0 dan 1.")
        return y

    def _make_sample_weights(self, y, sample_weight):
        weights = np.ones(y.shape[0], dtype=np.float64)
        if self.class_weight == "balanced":
            counts = np.bincount(y.astype(np.int64), minlength=2)
            class_weights = y.shape[0] / (2.0 * counts)
            weights *= class_weights[y.astype(np.int64)]
        elif isinstance(self.class_weight, dict):
            weights *= np.where(y == 1, self.class_weight.get(1, 1.0), self.class_weight.get(0, 1.0))

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("sample_weight harus memiliki jumlah elemen yang sama dengan y.")
            if not np.isfinite(sample_weight).all() or (sample_weight <= 0).any():
                raise ValueError("sample_weight harus berupa angka positif dan berhingga.")
            weights *= sample_weight
        return weights

    def _objective(self, X, y, sample_weight, weights, intercept):
        """Hitung log-loss stabil beserta penalti regularisasi."""
        logits = X @ weights + intercept
        losses = np.logaddexp(0.0, logits) - y * logits
        data_loss = np.sum(sample_weight * losses) / np.sum(sample_weight)
        l1_alpha, l2_alpha = self._penalty_parameters()
        penalty = l1_alpha * np.sum(np.abs(weights))
        penalty += 0.5 * l2_alpha * np.dot(weights, weights)
        return float(data_loss + penalty)

    def fit(self, X, y, sample_weight=None):
        """Latih model dan kembalikan dirinya sendiri."""
        self._validate_hyperparameters()
        X = self._as_feature_matrix(X)
        y = self._as_target_vector(y, X.shape[0])
        sample_weight = self._make_sample_weights(y, sample_weight)

        n_samples, n_features = X.shape
        weights = np.zeros(n_features, dtype=np.float64)
        intercept = 0.0
        l1_alpha, l2_alpha = self._penalty_parameters()
        loss_history = []
        parameter_history = []
        converged = False

        for iteration in range(self.max_iter):
            logits = X @ weights + intercept
            probabilities = self._sigmoid(logits)
            error = (probabilities - y) * sample_weight
            normalizer = np.sum(sample_weight)

            gradient_weights = (X.T @ error) / normalizer + l2_alpha * weights
            gradient_intercept = np.sum(error) / normalizer

            candidate_weights = weights - self.learning_rate * gradient_weights
            if l1_alpha > 0:
                candidate_weights = self._soft_threshold(
                    candidate_weights, self.learning_rate * l1_alpha
                )
            candidate_intercept = intercept - self.learning_rate * gradient_intercept

            parameter_change = max(
                float(np.max(np.abs(candidate_weights - weights))),
                abs(candidate_intercept - intercept),
            )
            weights = candidate_weights
            intercept = float(candidate_intercept)

            loss = self._objective(X, y, sample_weight, weights, intercept)
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Loss menjadi tak hingga. Kecilkan learning_rate atau skalakan fitur."
                )
            loss_history.append(loss)
            if self.store_history:
                parameter_history.append(np.concatenate(([intercept], weights)))
            if self.verbose and (iteration % 100 == 0 or iteration == self.max_iter - 1):
                print(f"iterasi={iteration + 1}, loss={loss:.8f}")
            if parameter_change <= self.tol:
                converged = True
                break

        self.weights_ = weights
        self.intercept_ = intercept
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.n_features_in_ = n_features
        self.n_iter_ = len(loss_history)
        self.converged_ = converged
        if not converged:
            warnings.warn(
                f"Model belum konvergen setelah {self.n_iter_} iterasi "
                f"(perubahan parameter terakhir={parameter_change:.3g}, tol={self.tol:.3g}). "
                "Naikkan max_iter atau sesuaikan learning_rate/tol.",
                LogisticRegressionConvergenceWarning,
                stacklevel=2,
            )
        self.loss_history_ = np.asarray(loss_history, dtype=np.float64)
        if self.store_history:
            self.parameter_history_ = np.asarray(parameter_history, dtype=np.float64)
        elif hasattr(self, "parameter_history_"):
            del self.parameter_history_
        return self

    def _check_is_fitted(self, X=None):
        if not hasattr(self, "weights_"):
            raise RuntimeError("Model belum dilatih. Panggil fit terlebih dahulu.")
        if X is not None and X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X memiliki {X.shape[1]} fitur; model dilatih dengan {self.n_features_in_} fitur."
            )

    def decision_function(self, X):
        """Hitung log-odds kelas positif."""
        X = self._as_feature_matrix(X)
        self._check_is_fitted(X)
        return X @ self.weights_ + self.intercept_

    def predict_proba(self, X):
        """Kembalikan probabilitas ``[P(y=0), P(y=1)]`` berukuran (n, 2)."""
        positive = self._sigmoid(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X, threshold=None):
        """Prediksi label 0/1 dengan ambang yang dapat ditimpa per panggilan."""
        threshold = self.threshold if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError("threshold harus berada di antara 0 dan 1, inklusif.")
        probability = self.predict_proba(X)[:, 1]
        # Dengan probabilitas pada [0, 1], threshold=1 berarti menolak semua.
        # Operator khusus endpoint ini juga dipakai oleh evaluasi A3.
        if threshold == 1:
            return (probability > 1).astype(np.int64)
        return (probability >= threshold).astype(np.int64)

    def save(self, path):
        """Simpan parameter ke ``.npz`` dan metadata ke ``.json`` (tanpa pickle)."""
        self._check_is_fitted()
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = path.with_suffix(".json")

        arrays = {
            "weights": self.weights_,
            "intercept": np.asarray(self.intercept_),
            "classes": self.classes_,
            "loss_history": self.loss_history_,
        }
        if hasattr(self, "parameter_history_"):
            arrays["parameter_history"] = self.parameter_history_
        np.savez_compressed(path, **arrays)

        class_weight = self.class_weight
        if isinstance(class_weight, dict):
            class_weight = {str(key): value for key, value in class_weight.items()}
        metadata = {
            "model_type": "LogisticRegressionScratch",
            "format_version": 1,
            "parameters": {
                "learning_rate": float(self.learning_rate),
                "max_iter": int(self.max_iter),
                "alpha": float(self.alpha),
                "penalty": self.penalty,
                "l1_ratio": float(self.l1_ratio),
                "tol": float(self.tol),
                "class_weight": class_weight,
                "threshold": float(self.threshold),
                "store_history": bool(self.store_history),
                "verbose": bool(self.verbose),
            },
            "n_features_in": int(self.n_features_in_),
            "n_iter": int(self.n_iter_),
            "converged": bool(self.converged_),
        }
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        """Muat model dari pasangan berkas ``.npz`` dan ``.json``."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        metadata_path = path.with_suffix(".json")
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata.get("model_type") != cls.__name__:
            raise ValueError("Berkas metadata bukan untuk LogisticRegressionScratch.")

        parameters = metadata["parameters"]
        class_weight = parameters.get("class_weight")
        if isinstance(class_weight, dict):
            class_weight = {int(key): value for key, value in class_weight.items()}
        parameters["class_weight"] = class_weight
        model = cls(**parameters)

        with np.load(path, allow_pickle=False) as arrays:
            model.weights_ = np.asarray(arrays["weights"], dtype=np.float64)
            model.intercept_ = float(arrays["intercept"])
            model.classes_ = np.asarray(arrays["classes"], dtype=np.int64)
            model.loss_history_ = np.asarray(arrays["loss_history"], dtype=np.float64)
            if "parameter_history" in arrays:
                model.parameter_history_ = np.asarray(
                    arrays["parameter_history"], dtype=np.float64
                )
        model.n_features_in_ = int(metadata["n_features_in"])
        model.n_iter_ = int(metadata["n_iter"])
        # Artefak format awal belum memiliki field ini; anggap belum konvergen.
        model.converged_ = bool(metadata.get("converged", False))
        model._check_is_fitted()
        return model

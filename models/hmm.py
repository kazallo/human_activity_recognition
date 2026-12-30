import numpy as np
from hmmlearn.hmm import GaussianHMM

from data_preprocessing.hmm_preprocessing import to_hmm_sequences


class HMMClassifier:
    """
    Generativer Klassifikator mit einem eigenen GaussianHMM pro Aktivitaet.
    Erwartet Eingaben im selben Format wie das 1D-CNN: X mit Shape (N, C, T).
    """

    def __init__(
        self,
        n_components=4,
        covariance_type="diag",
        n_iter=50,
        random_state=42,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.models = {}
        self.classes_ = []

    def fit(self, X, y):
        self.classes_ = sorted(int(c) for c in np.unique(y))
        self.models = {}

        for cls in self.classes_:
            X_cls = X[y == cls]
            X_seq, lengths = to_hmm_sequences(X_cls)

            # Option: Falls n_components ein Dict {cls: k} ist, klassenspezifisch nutzen
            n_states = (
                self.n_components.get(cls, 4)
                if isinstance(self.n_components, dict)
                else self.n_components
            )

            hmm = GaussianHMM(
                n_components=n_states,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=self.random_state,
            )
            hmm.fit(X_seq, lengths=lengths)
            self.models[cls] = hmm

        return self

    def predict_log_likelihoods(self, X):
        """Gibt pro Fenster die Log-Likelihood jedes Klassen-HMMs zurueck: Shape (N, num_classes)."""
        n_samples, _, _ = X.shape
        n_classes = len(self.classes_)
        scores = np.empty((n_samples, n_classes), dtype=np.float64)

        for i in range(n_samples):
            # Einzelnes Fenster: (C, T) -> (T, C)
            seq = X[i].T
            for col_idx, cls in enumerate(self.classes_):
                scores[i, col_idx] = self.models[cls].score(seq)

        return scores

    def predict_proba(self, X):
        """
        Normiert Log-Likelihoods pro Zeitschritt & Kanal (laengen-/kanal-normalisiert)
        und wendet stabilen Softmax an -> glatte Wahrscheinlichkeiten (N, num_classes) fuers Meta-MLP.
        """
        _, n_channels, seq_len = X.shape
        scores = self.predict_log_likelihoods(X) / (seq_len * n_channels)
        # Numerisch stabiler Softmax
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def predict(self, X):
        scores = self.predict_log_likelihoods(X)
        best_idx = np.argmax(scores, axis=1)
        return np.array([self.classes_[i] for i in best_idx], dtype=np.int64)

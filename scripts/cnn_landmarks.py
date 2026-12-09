"""
cnn_landmarks.py

Rede neural CONVOLUCIONAL (CNN 1D) para classificar a configuracao de
mao a partir dos 21 pontos do MediaPipe. Usada SO na avaliacao
(avaliacao.py), para comparar uma CNN com os outros modelos; o modelo
em producao continua sendo o Random Forest do treinamento.py.

Por que "1D"? Os trabalhos relacionados (Silva 2023, Costa 2025) usam
CNN 2D sobre a IMAGEM da mao. Aqui o sistema nao guarda imagens, so os
pontos. Entao a CNN olha os 21 pontos como uma sequencia (punho,
polegar 1-4, indicador 5-8, medio 9-12, anelar 13-16, minimo 17-20),
com 2 canais (x, y) - ou 3 (x, y, z) quando o dataset tem profundidade.
Cada filtro convolucional desliza sobre pontos vizinhos e aprende
padroes locais (ex.: "dedo dobrado"), do mesmo jeito que numa imagem um
filtro aprende bordas.

Dependencia opcional: PyTorch (pip install torch). Se nao estiver
instalado, a avaliacao simplesmente pula a CNN.

A classe segue a interface do scikit-learn (fit / predict /
predict_proba / classes_), entao entra nas mesmas validacoes cruzadas
que o Random Forest, o KNN e o MLP.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from normalizacao import NUM_FEATURES_GEOM, NUM_LANDMARKS

try:
    import torch
    from torch import nn
    TORCH_DISPONIVEL = True
except ImportError:  # PyTorch e opcional
    TORCH_DISPONIVEL = False


def _extrair_pontos(X, usar_z):
    """Recorta do vetor de atributos (layout de construir_features) so as
    coordenadas normalizadas e devolve (n, canais, 21)."""
    X = np.asarray(X, dtype=np.float32)
    xy = X[:, : 2 * NUM_LANDMARKS].reshape(-1, NUM_LANDMARKS, 2)
    if usar_z:
        ini = 2 * NUM_LANDMARKS + NUM_FEATURES_GEOM
        z = X[:, ini: ini + NUM_LANDMARKS].reshape(-1, NUM_LANDMARKS, 1)
        xy = np.concatenate([xy, z], axis=2)
    return np.transpose(xy, (0, 2, 1)).copy()  # (n, canais, pontos)


if TORCH_DISPONIVEL:
    class _RedeCNN(nn.Module):
        def __init__(self, canais, n_classes):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(canais, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Conv1d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
            )
            self.classificador = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(64 * NUM_LANDMARKS, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, n_classes),
            )

        def forward(self, x):
            return self.classificador(self.conv(x))


class CNNLandmarks(BaseEstimator, ClassifierMixin):
    """CNN 1D sobre os 21 pontos da mao, com interface do scikit-learn."""

    def __init__(self, usar_z=False, epocas=40, lote=64, taxa_aprendizado=1e-3, random_state=42):
        self.usar_z = usar_z
        self.epocas = epocas
        self.lote = lote
        self.taxa_aprendizado = taxa_aprendizado
        self.random_state = random_state

    def fit(self, X, y):
        if not TORCH_DISPONIVEL:
            raise ImportError("PyTorch nao instalado (pip install torch).")
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        self.classes_ = np.array(sorted(np.unique(y)))
        indice = {c: i for i, c in enumerate(self.classes_)}
        alvo = torch.tensor([indice[c] for c in np.asarray(y)], dtype=torch.long)
        entrada = torch.tensor(_extrair_pontos(X, self.usar_z))

        self.rede_ = _RedeCNN(entrada.shape[1], len(self.classes_))
        otimizador = torch.optim.Adam(self.rede_.parameters(), lr=self.taxa_aprendizado)
        perda = nn.CrossEntropyLoss()

        n = len(alvo)
        self.rede_.train()
        for _ in range(self.epocas):
            ordem = rng.permutation(n)
            for ini in range(0, n, self.lote):
                idx = torch.as_tensor(ordem[ini: ini + self.lote])
                if len(idx) < 2:  # BatchNorm precisa de pelo menos 2 amostras
                    continue
                otimizador.zero_grad()
                loss = perda(self.rede_(entrada[idx]), alvo[idx])
                loss.backward()
                otimizador.step()
        self.rede_.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            saida = self.rede_(torch.tensor(_extrair_pontos(X, self.usar_z)))
            proba = torch.softmax(saida, dim=1).numpy().astype(np.float64)
        return proba / proba.sum(axis=1, keepdims=True)  # soma exatamente 1 em float64

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

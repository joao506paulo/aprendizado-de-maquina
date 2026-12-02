"""
modelos.py  --  AQUI É ONDE VOCÊ ESCREVE O CÓDIGO.

Contrato (compatível com scikit-learn, para o restante do projeto funcionar sem mudanças):

  * __init__   : apenas guarda os hiperparâmetros em self.<mesmo_nome> (não faça mais nada aqui).
  * fit(X, y)  : X é um array (n, m) JÁ PADRONIZADO; y é um array de inteiros 0..K-1.
                 Deve definir self.classes_ = np.unique(y) e retornar self.
  * predict(X) : retorna um array com os rótulos previstos (elementos de self.classes_).

Correspondência com os pseudo-códigos do relatório:

  RegLogMultinomial : Algoritmo 1 (treino) e Algoritmo 2 (predição)
  SVM               : Algoritmo 3 (treino) e Algoritmo 4 (predição)
  RandomForest      : Algoritmo 5 (treino), 6 (CrescerArvore), 7 (predição),
                      8 (estimativas OOB) e 9 (importância de variáveis)

As classes *Ref no final do arquivo são versões do scikit-learn, com a MESMA assinatura.
Servem para testar o pipeline de avaliação antes de você terminar as suas
(ver USAR_REFERENCIA em main.py).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


# ----------------------------------------------------------------------------
# 1. Regressão Logística Multinomial (Lower Bound, Böhning)
# ----------------------------------------------------------------------------
class RegLogMultinomial(BaseEstimator, ClassifierMixin):
    def __init__(self, tol=1e-6, max_iter=1000):
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        # Lembretes:
        #  - adicione uma coluna de 1s a X (intercepto) -- aqui dentro, não no pipeline;
        #  - a última classe (K-1) é a de referência, então Π é (m x k) com k = K-1;
        #  - guarde Π em self.Pi_ para usar no predict.
        self.classes_ = np.unique(y)
        raise NotImplementedError("Implemente o Algoritmo 1 (treino).")

    def predict(self, X):
        raise NotImplementedError("Implemente o Algoritmo 2 (predição).")


# ----------------------------------------------------------------------------
# 2. SVM multiclasse (C-SVC, kernel RBF, um-contra-um)
# ----------------------------------------------------------------------------
class SVM(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, gamma=0.1):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        # Lembretes:
        #  - para cada par (a, b) resolva o dual (QP) -- pode usar scipy.optimize
        #    ou cvxopt/quadprog, ou implementar o SMO;
        #  - guarde, por par, (a, b, SV, alpha, t, b_ab) em self.classificadores_.
        self.classes_ = np.unique(y)
        raise NotImplementedError("Implemente o Algoritmo 3 (treino).")

    def predict(self, X):
        raise NotImplementedError("Implemente o Algoritmo 4 (predição).")


# ----------------------------------------------------------------------------
# 3. Random Forest (Forest-RI)
# ----------------------------------------------------------------------------
class RandomForest(BaseEstimator, ClassifierMixin):
    def __init__(self, n_arvores=100, F=4, random_state=0):
        self.n_arvores = n_arvores
        self.F = F
        self.random_state = random_state

    def fit(self, X, y):
        # Algoritmo 5 (+ CrescerArvore, Algoritmo 6).
        # Opcional (se quiser os gráficos/relatórios correspondentes), defina ao final do fit:
        #   self.oob_error_      -> erro OOB                 (Algoritmo 8)
        #   self.strength_       -> força ŝ                  (Algoritmo 8)
        #   self.rho_            -> correlação média ρ̄       (Algoritmo 8)
        #   self.c_s2_           -> razão c/s²               (Algoritmo 8)
        #   self.importancias_   -> array (M,) em %          (Algoritmo 9)
        self.classes_ = np.unique(y)
        raise NotImplementedError("Implemente os Algoritmos 5 e 6 (treino).")

    def predict(self, X):
        raise NotImplementedError("Implemente o Algoritmo 7 (predição).")


# ============================================================================
# Versões de referência (scikit-learn) -- mesma assinatura das classes acima
# ============================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


class RegLogMultinomialRef(BaseEstimator, ClassifierMixin):
    def __init__(self, tol=1e-6, max_iter=1000):
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        self.m_ = LogisticRegression(penalty=None, tol=self.tol,
                                     max_iter=self.max_iter).fit(X, y)
        self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(X)


class SVMRef(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, gamma=0.1):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        self.m_ = SVC(C=self.C, gamma=self.gamma, kernel="rbf").fit(X, y)
        self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(X)


class RandomForestRef(BaseEstimator, ClassifierMixin):
    def __init__(self, n_arvores=100, F=4, random_state=0):
        self.n_arvores = n_arvores
        self.F = F
        self.random_state = random_state

    def fit(self, X, y):
        self.m_ = RandomForestClassifier(
            n_estimators=self.n_arvores, max_features=self.F, oob_score=True,
            random_state=self.random_state).fit(X, y)
        self.classes_ = self.m_.classes_
        self.oob_error_ = 1.0 - self.m_.oob_score_
        # Importância por Gini (NÃO é a de permutação OOB do artigo; só para testar o gráfico)
        self.importancias_ = 100 * self.m_.feature_importances_
        return self

    def predict(self, X):
        return self.m_.predict(X)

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

    def softmax_ref(self, Z):
        """Z: (n, k) logits das classes 0..k-1. A classe de referência tem logit 0.
        Retorna as probabilidades das k primeiras classes: exp(z_i) / (1 + sum_j exp(z_j))."""
        mx    = np.maximum(Z.max(axis=1, keepdims=True), 0)     # estabilidade numérica
        expZ  = np.exp(Z - mx)
        denom = np.exp(-mx) + expZ.sum(axis=1, keepdims=True)   # = exp(-mx) * (1 + sum_j exp(z_j))
        return expZ / denom

    def fit(self, X, y):
        # Lembretes:
        #  - adicione uma coluna de 1s a X (intercepto) -- aqui dentro, não no pipeline;
        #  - a última classe (K-1) é a de referência, então Π é (m x k) com k = K-1;
        #  - guarde Π em self.Pi_ para usar no predict.
        self.classes_ = np.unique(y)
        y_idx    = np.searchsorted(self.classes_, y)           # 0..K-1
        n, K     = len(y_idx), len(self.classes_)
        k        = K - 1                                   # a classe K-1 é a referência

        Xb = np.hstack([np.ones((n, 1)), X])               # intercepto -> (n, m+1)
        m1 = Xb.shape[1]

        Y = np.eye(K)[y_idx][:, :k]                        # one-hot, só as k primeiras colunas -> (n, k)
        E = np.eye(k)
        U = np.ones((k, k))                                # 1·1ᵀ
        Minv = np.linalg.pinv(Xb.T @ Xb)                   # (XᵀX)⁻¹, calculada UMA vez -> (m+1, m+1)

        self.Pi = np.zeros((m1, k))

        for it in range(self.max_iter):
            Z  = Xb @ self.Pi 
            P = self.softmax_ref(Z)                       # (n, k), ver função abaixo
            grad = Xb.T @ (Y - P)                          # ∇L -> (m+1, k)

            if np.linalg.norm(grad) < self.tol:                 # (opcional: dividir a norma por n)
                break

            self.Pi = self.Pi + 2 * Minv @ grad @ (E + U)            # passo Lower Bound

        return self
        raise NotImplementedError("Implemente o Algoritmo 1 (treino).")

    def predict(self, X):
        n  = X.shape[0]
        Xb = np.hstack([np.ones((n, 1)), X])
        Z  = Xb @ self.Pi                                        # (n, k)
        Z  = np.hstack([Z, np.zeros((n, 1))])               # logit 0 para a classe de referência -> (n, K)
        # argmax das probabilidades == argmax dos logits (o denominador é comum a todas as classes)
        return self.classes_[np.argmax(Z, axis=1)]
        raise NotImplementedError("Implemente o Algoritmo 2 (predição).")


# ----------------------------------------------------------------------------
# 2. SVM multiclasse (C-SVC, kernel RBF, um-contra-um)
# ----------------------------------------------------------------------------
class SVM(BaseEstimator, ClassifierMixin):
    def __init__(self, C=1.0, gamma=0.1):
        self.C = C
        self.gamma = gamma
        
    def kernel_rbf(self, A, B, gamma):
        """A: (p, m), B: (q, m) -> matriz (p, q) com exp(-gamma * ||a - b||²)."""
        sq = (A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1)[None, :] - 2 * A @ B.T
        sq = np.maximum(sq, 0)                              # evita negativos por erro numérico
        return np.exp(-gamma * sq)
    def resolver_qp(self, Q, C, t, tol=1e-3, max_iter=100_000):
        """Q: (n, n) = np.outer(t, t) * K ;  t: (n,) com valores ±1 ;  retorna alpha (n,)."""
        n = len(t)
        alpha = np.zeros(n)
        G = -np.ones(n)                       # gradiente de f(α) = Qα − 1  (em α = 0)
        diagQ = np.diag(Q)
 
        for _ in range(max_iter):
            # --- 1. escolher o par (i, j) que mais viola as condições KKT -------------
            v = -t * G                                        # "violação" de cada amostra
            em_cima  = ((t > 0) & (alpha < C)) | ((t < 0) & (alpha > 0))   # I_up
            em_baixo = ((t > 0) & (alpha > 0)) | ((t < 0) & (alpha < C))   # I_low
            if not em_cima.any() or not em_baixo.any():
                break
            i = np.where(em_cima,  v, -np.inf).argmax()
            j = np.where(em_baixo, v, +np.inf).argmin()
 
            if v[i] - v[j] < tol:                             # KKT satisfeitas (dentro da tolerância)
                break

            # --- 2. passo ótimo ao longo de d_i = +t_i, d_j = −t_j (mantém tᵀα = 0) ------
            curvatura = diagQ[i] + diagQ[j] - 2 * t[i] * t[j] * Q[i, j]
            curvatura = max(curvatura, 1e-12)
            s = (v[i] - v[j]) / curvatura
 
            # --- 3. cortar o passo para respeitar 0 ≤ α ≤ C ------------------------------
            s_max_i = (C - alpha[i]) if t[i] > 0 else alpha[i]
            s_max_j = alpha[j]       if t[j] > 0 else (C - alpha[j])
            s = min(s, s_max_i, s_max_j)
 
            # --- 4. atualizar α e o gradiente --------------------------------------------
            d_i, d_j = t[i] * s, -t[j] * s
            alpha[i] += d_i
            alpha[j] += d_j
            G += Q[:, i] * d_i + Q[:, j] * d_j
 
        return alpha

    def fit(self, X, y):
        # Lembretes:
        #  - para cada par (a, b) resolva o dual (QP) -- pode usar scipy.optimize
        #    ou cvxopt/quadprog, ou implementar o SMO;
        #  - guarde, por par, (a, b, SV, alpha, t, b_ab) em self.classificadores_.
        self.classes_ = np.unique(y)
        y_idx    = np.searchsorted(self.classes_, y)
        K        = len(self.classes_)
        self.classificadores = []

        for a in range(K):
            for b_cls in range(a + 1, K):                   # pares (a, b_cls), a < b_cls
                mask  = (y_idx == a) | (y_idx == b_cls)
                X_ab  = X[mask]
                t     = np.where(y_idx[mask] == a, +1.0, -1.0)   # +1 para a, -1 para b_cls
                K_mat = self.kernel_rbf(X_ab, X_ab, self.gamma)       # (n_ab, n_ab)

                # --- Problema dual ---------------------------------------------------
                # max  sum(alpha) - 1/2 * alphaᵀ Q alpha ,   Q = (t tᵀ) * K_mat   (produto elemento a elemento)
                # s.a. 0 <= alpha <= C ,  tᵀ alpha = 0
                # Como os solvers minimizam:  min 1/2 alphaᵀ Q alpha - 1ᵀ alpha
                Q = np.outer(t, t) * K_mat
                alpha = self.resolver_qp(Q, self.C, t)                # <<< QP com limites [0, C] e restrição tᵀα = 0 >>>
                #     opções: scipy.optimize.minimize(method="SLSQP"), cvxopt.solvers.qp ou SMO próprio
 
                # --- Vetores de suporte e viés ----------------------------------------
                eps = 1e-5
                sv   = alpha > eps                          # máscara dos vetores de suporte
                livre = sv & (alpha < self.C - eps)              # 0 < alpha < C
                f_sem_b = K_mat @ (alpha * t)               # sum_r alpha_r t_r K(x_r, x_s), para todo s
                if livre.any():
                    b = np.mean(t[livre] - f_sem_b[livre])
                else:                                       # caso raro: sem SV livre
                    b = np.mean(t[sv] - f_sem_b[sv])

                self.classificadores.append({
                    "a": a, "b_cls": b_cls,
                    "X_sv":  X_ab[sv],                      # vetores de suporte
                    "coef":  (alpha * t)[sv],               # alpha_s * t_s
                    "b":     b,
                })

        return self    
        raise NotImplementedError("Implemente o Algoritmo 3 (treino).")

    def predict(self, X):
        n, K   = X.shape[0], len(self.classes_)
        votos  = np.zeros((n, K))
        linhas = np.arange(n)

        for clf in self.classificadores:
            f = self.kernel_rbf(X, clf["X_sv"], self.gamma) @ clf["coef"] + clf["b"]   # (n,)
            vencedora = np.where(f >= 0, clf["a"], clf["b_cls"])             # classe votada por amostra
            votos[linhas, vencedora] += 1

        return self.classes_[np.argmax(votos, axis=1)]           # empate -> menor índice (argmax)
        raise NotImplementedError("Implemente o Algoritmo 4 (predição).")


# ----------------------------------------------------------------------------
# 3. Random Forest (Forest-RI)
# ----------------------------------------------------------------------------
class RandomForest(BaseEstimator, ClassifierMixin):
    def __init__(self, n_arvores=100, F=4, random_state=0):
        self.n_arvores = n_arvores
        self.F = F
        self.random_state = random_state
        
    
    def treinar_floresta(self, X, y, n_arvores, F, random_state):
        rng      = np.random.default_rng(random_state)
        classes_ = np.unique(y)
        y_idx    = np.searchsorted(classes_, y)
        n, K     = X.shape[0], len(classes_)

        arvores, oob = [], []
        for k in range(n_arvores):
            idx      = rng.integers(0, n, size=n)           # bootstrap: com reposição, tamanho n
            mask_oob = np.ones(n, dtype=bool)
            mask_oob[idx] = False
            oob.append(np.where(mask_oob)[0])               # índices fora da amostra (≈ 1/3 das amostras)
            arvores.append(self.crescer_arvore(X[idx], y_idx[idx], F, K, rng))

        return arvores, oob, classes_, y_idx
    
    def crescer_arvore(self, X, y, F, K, rng):
        n, M = X.shape

        if len(np.unique(y)) == 1:                          # nó puro
            return ("folha", y[0])

        S = rng.choice(M, size=min(F, M), replace=False)    # F atributos sorteados

        contagem_pai = np.bincount(y, minlength=K)
        G_pai = 1 - np.sum((contagem_pai / n) ** 2)         # Gini do nó

        melhor_ganho, melhor_j, melhor_limiar = -np.inf, None, None

        for j in S:
            ordem = np.argsort(X[:, j])
            xs, ys = X[ordem, j], y[ordem]
            acum_E = np.cumsum(np.eye(K)[ys], axis=0)       # contagens acumuladas à esquerda (n, K)

            for i in range(n - 1):                          # corte entre as posições i e i+1
                if xs[i] == xs[i + 1]:                      # valores iguais: não há corte aqui
                    continue
                nE, nD = i + 1, n - (i + 1)
                cE = acum_E[i]
                cD = contagem_pai - cE
                G_E = 1 - np.sum((cE / nE) ** 2)
                G_D = 1 - np.sum((cD / nD) ** 2)
                ganho = G_pai - (nE / n) * G_E - (nD / n) * G_D        # ΔG

                if ganho > melhor_ganho:
                    melhor_ganho  = ganho
                    melhor_j      = j
                    melhor_limiar = (xs[i] + xs[i + 1]) / 2            # ponto médio

        if melhor_j is None:                                # nenhum corte válido entre os atributos sorteados
            return ("folha", np.argmax(contagem_pai))       # (alternativa: sortear novos atributos)

        esq = X[:, melhor_j] <= melhor_limiar
        return ("no", melhor_j, melhor_limiar,
                self.crescer_arvore(X[esq],  y[esq],  F, K, rng),
                self.crescer_arvore(X[~esq], y[~esq], F, K, rng))
    
    def prever_arvore(self, no, X):
        """Retorna, para cada linha de X, o índice da classe prevista pela árvore."""
        pred = np.empty(X.shape[0], dtype=int)
        for i, x in enumerate(X):
            atual = no
            while atual[0] == "no":
                _, j, limiar, esq, dir_ = atual
                atual = esq if x[j] <= limiar else dir_
            pred[i] = atual[1]
        return pred

    def estimativas_oob(self, X, y_idx, arvores, oob, K):
        n = len(y_idx)
        linhas = np.arange(n)

        # --- 1. votos OOB de cada amostra (só as árvores que NÃO a viram) ------------
        votos_oob = np.zeros((n, K))
        n_oob     = np.zeros(n)
        pred_oob  = []                                      # predição de cada árvore sobre seus OOB
        for arv, idx_oob in zip(arvores, oob):
            p = self.prever_arvore(arv, X[idx_oob])
            pred_oob.append(p)
            votos_oob[idx_oob, p] += 1
            n_oob[idx_oob]        += 1

        valido = n_oob > 0                                  # amostras que ficaram OOB em ao menos uma árvore
        Q = votos_oob[valido] / n_oob[valido, None]         # Q(x, j)
        yv, lin = y_idx[valido], np.arange(valido.sum())

        # --- 2. melhor classe errada ĵ e margem ---------------------------------------
        Q_sem_y = Q.copy()
        Q_sem_y[lin, yv] = -np.inf
        j_hat = np.argmax(Q_sem_y, axis=1)                  # ĵ(x, y)
        margem = Q[lin, yv] - Q[lin, j_hat]                 # Q(x,y) - Q(x,ĵ)

        erro_oob = np.mean(np.argmax(Q, axis=1) != yv)
        s_hat    = np.mean(margem)
        var_mr   = np.mean(margem ** 2) - s_hat ** 2

        # --- 3. desvio-padrão de cada árvore ---------------------------------------------
        j_hat_completo = np.full(n, -1)                     # ĵ indexado pelas amostras originais
        j_hat_completo[np.where(valido)[0]] = j_hat
        sd = []
        for p, idx_oob in zip(pred_oob, oob):
            p1 = np.mean(p == y_idx[idx_oob])
            p2 = np.mean(p == j_hat_completo[idx_oob])
            sd.append(np.sqrt(p1 + p2 + (p1 - p2) ** 2))

        rho_bar = var_mr / np.mean(sd) ** 2
        c_s2    = rho_bar / s_hat ** 2

        return erro_oob, s_hat, rho_bar, c_s2

    def importancia_variaveis(self, X, y_idx, arvores, oob, K, erro_oob, rng):
        n, M = X.shape
        linhas = np.arange(n)
        imp = np.zeros(M)

        for m in range(M):
            votos_perm = np.zeros((n, K))
            n_oob      = np.zeros(n)
            for arv, idx_oob in zip(arvores, oob):
                X_perm = X[idx_oob].copy()
                X_perm[:, m] = rng.permutation(X_perm[:, m])        # permuta só a coluna m
                p = self.prever_arvore(arv, X_perm)
                votos_perm[idx_oob, p] += 1
                n_oob[idx_oob]         += 1
            
            valido    = n_oob > 0
            erro_perm = np.mean(np.argmax(votos_perm[valido], axis=1) != y_idx[valido])
            imp[m]    = (erro_perm - erro_oob) / erro_oob * 100     # % de aumento do erro

        return imp

    def fit(self, X, y):
        # Algoritmo 5 (+ CrescerArvore, Algoritmo 6).
        # Opcional (se quiser os gráficos/relatórios correspondentes), defina ao final do fit:
        #   self.oob_error_      -> erro OOB                 (Algoritmo 8)
        #   self.strength_       -> força ŝ                  (Algoritmo 8)
        #   self.rho_            -> correlação média ρ̄       (Algoritmo 8)
        #   self.c_s2_           -> razão c/s²               (Algoritmo 8)
        #   self.importancias_   -> array (M,) em %          (Algoritmo 9)
        
        rng      = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        y_idx    = np.searchsorted(self.classes_, y)
        n, K     = X.shape[0], len(self.classes_)

        self.arvores, oob = [], []
        for k in range(self.n_arvores):
            idx      = rng.integers(0, n, size=n)           # bootstrap: com reposição, tamanho n
            mask_oob = np.ones(n, dtype=bool)
            mask_oob[idx] = False
            oob.append(np.where(mask_oob)[0])               # índices fora da amostra (≈ 1/3 das amostras)
            self.arvores.append(self.crescer_arvore(X[idx], y_idx[idx], self.F, K, rng))



        # Algoritmo 5: o corpo de treinar_floresta (pode ser um método/função auxiliar sua)
        self.arvores, oob, self.classes_, y_idx = self.treinar_floresta(
            X, y, self.n_arvores, self.F, self.random_state)
        K   = len(self.classes_)
        rng = np.random.default_rng(self.random_state)   # usado na permutação do Algoritmo 9
        (self.oob_error_, self.strength_,
         self.rho_, self.c_s2_) = self.estimativas_oob(X, y_idx, self.arvores, oob, K)   # Algoritmo 8
        self.importancias_ = self.importancia_variaveis(X, y_idx, self.arvores, oob, K,
                                                   self.oob_error_, rng)             # Algoritmo 9 (opcional)


        return self
        raise NotImplementedError("Implemente os Algoritmos 5 e 6 (treino).")

    def predict(self, X):
        n, K  = X.shape[0], len(self.classes_)
        votos = np.zeros((n, K))
        linhas = np.arange(n)
        for arv in self.arvores:
            votos[linhas, self.prever_arvore(arv, X)] += 1       # cada árvore dá um voto
        return self.classes_[np.argmax(votos, axis=1)]           # voto majoritário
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

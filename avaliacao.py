"""
avaliacao.py  --  carga dos dados, pré-processamento, validação cruzada,
métricas e gráficos. Você não precisa editar este arquivo.

Protocolo:
  * Stratified 10-Fold (mesmos folds para todos os modelos -> comparação pareada).
  * A padronização (z-score) é ajustada SOMENTE no treino de cada fold (Pipeline),
    evitando vazamento de informação para o teste.
  * Hiperparâmetros (quando há grade) escolhidos por validação cruzada INTERNA (3 folds),
    em cada fold externo, otimizando F1 macro (validação cruzada aninhada).
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

NOMES_ATRIBUTOS = ["mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc"]

# As classes raras do yeast (ex.: ERL, 5 amostras) disparam este aviso; é esperado.
warnings.filterwarnings("ignore", message=".*least populated class.*")


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
def carregar_yeast(caminho):
    """Lê o yeast (csv ou o .data original do UCI, com ou sem cabeçalho e
    com ou sem a coluna 'Sequence Name'). A última coluna é a classe."""
    df = pd.read_csv(caminho, header=None, sep=None, engine="python")
    if df.shape[1] == 1:                      # separador por espaços
        df = pd.read_csv(caminho, header=None, sep=r"\s+")

    # cabeçalho? (primeira linha sem nenhum valor numérico nas colunas de atributos)
    if not pd.to_numeric(df.iloc[0, :-1], errors="coerce").notna().any():
        df = df.iloc[1:].reset_index(drop=True)

    y_raw = df.iloc[:, -1].astype(str).str.strip().to_numpy()
    X_df = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    X_df = X_df.dropna(axis=1, how="all")     # remove a coluna de nomes das sequências
    if X_df.isna().any().any():
        raise ValueError("Há valores ausentes/não numéricos nos atributos.")

    X = X_df.to_numpy(dtype=float)
    nomes = NOMES_ATRIBUTOS if X.shape[1] == 8 else [f"x{i}" for i in range(X.shape[1])]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)               # inteiros 0..K-1
    return X, y, list(le.classes_), nomes


# ----------------------------------------------------------------------------
# Validação cruzada
# ----------------------------------------------------------------------------
def avaliar_modelo(estimador, grade, X, y, n_folds=10, seed=42, n_jobs=1, verbose=True):
    """Retorna dict com y_pred (predições out-of-fold), F1 macro e acurácia por fold,
    hiperparâmetros escolhidos em cada fold e o tempo."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    y_pred = np.empty_like(y)
    f1_folds, acc_folds, params = [], [], []

    for i, (tr, te) in enumerate(skf.split(X, y), start=1):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(estimador))])
        if grade:
            busca = GridSearchCV(
                pipe, {f"clf__{k}": v for k, v in grade.items()},
                scoring="f1_macro", n_jobs=n_jobs,
                cv=StratifiedKFold(3, shuffle=True, random_state=seed))
            busca.fit(X[tr], y[tr])
            modelo = busca.best_estimator_
            params.append({k.replace("clf__", ""): v for k, v in busca.best_params_.items()})
        else:
            modelo = pipe.fit(X[tr], y[tr])
            params.append({})

        pred = modelo.predict(X[te])
        y_pred[te] = pred
        f1_folds.append(f1_score(y[te], pred, average="macro", zero_division=0))
        acc_folds.append(accuracy_score(y[te], pred))
        if verbose:
            print(f"    fold {i:2d}/{n_folds}  F1-macro={f1_folds[-1]:.3f}  "
                  f"acc={acc_folds[-1]:.3f}  {params[-1]}")

    return dict(y_pred=y_pred, f1_folds=np.array(f1_folds),
                acc_folds=np.array(acc_folds), params=params)


def ajustar_final(estimador, grade_params, X, y):
    """Ajusta um modelo em TODOS os dados (padronizados), só para inspeção
    (importância de variáveis, estimativas OOB). Não entra na avaliação."""
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(estimador))])
    pipe.set_params(**{f"clf__{k}": v for k, v in grade_params.items()})
    return pipe.fit(X, y)


def hiperparametro_mais_escolhido(params):
    if not params or not params[0]:
        return {}
    return {k: pd.Series([p[k] for p in params]).mode().iloc[0] for k in params[0]}


# ----------------------------------------------------------------------------
# Tabelas
# ----------------------------------------------------------------------------
def tabela_resumo(resultados, y):
    linhas = []
    for nome, r in resultados.items():
        linhas.append({
            "Modelo": nome,
            "F1-macro (média±dp folds)": f"{r['f1_folds'].mean():.3f} ± {r['f1_folds'].std(ddof=1):.3f}",
            "F1-macro (predições agregadas)": round(f1_score(y, r["y_pred"], average="macro", zero_division=0), 3),
            "Acurácia (média±dp folds)": f"{r['acc_folds'].mean():.3f} ± {r['acc_folds'].std(ddof=1):.3f}",
        })
    return pd.DataFrame(linhas)


def tabela_por_classe(resultados, y, classes):
    """Precisão, revocação, F1 e suporte por classe, por modelo (predições agregadas)."""
    linhas = []
    for nome, r in resultados.items():
        p, rc, f, s = precision_recall_fscore_support(
            y, r["y_pred"], labels=range(len(classes)), zero_division=0)
        for c in range(len(classes)):
            linhas.append({"Modelo": nome, "Classe": classes[c], "Precisão": p[c],
                           "Revocação": rc[c], "F1": f[c], "Suporte": int(s[c])})
    return pd.DataFrame(linhas)


def testes_pareados(resultados):
    """Wilcoxon pareado entre os F1-macro por fold (indicativo; 10 folds têm pouco poder
    e as estimativas dos folds não são independentes)."""
    nomes = list(resultados)
    linhas = []
    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            a, b = resultados[nomes[i]]["f1_folds"], resultados[nomes[j]]["f1_folds"]
            try:
                p = wilcoxon(a, b).pvalue
            except ValueError:
                p = np.nan
            linhas.append({"Comparação": f"{nomes[i]} vs {nomes[j]}",
                           "Δ F1 médio": round(a.mean() - b.mean(), 4),
                           "p-valor (Wilcoxon)": round(p, 4) if p == p else p})
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------------
def _salvar(fig, pasta, nome, mostrar):
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, nome), dpi=200)
    if mostrar:
        plt.show()
    plt.close(fig)


def grafico_distribuicao_classes(y, classes, pasta, mostrar=False):
    contagem = np.bincount(y, minlength=len(classes))
    ordem = np.argsort(-contagem)
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar([classes[i] for i in ordem], contagem[ordem], color="#4C72B0")
    ax.bar_label(barras)
    ax.set_xlabel("Classe (localização subcelular)")
    ax.set_ylabel("Nº de amostras")
    ax.set_title("Distribuição das classes no dataset yeast")
    _salvar(fig, pasta, "distribuicao_classes.png", mostrar)


def grafico_matriz_confusao(y, y_pred, classes, nome_modelo, pasta, mostrar=False):
    cm = confusion_matrix(y, y_pred, labels=range(len(classes)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)   # normalizada por linha (revocação)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    ax.set_title(f"Matriz de confusão — {nome_modelo}\n(contagens; cor = proporção por linha)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    nome = "matriz_confusao_" + "".join(c if c.isalnum() else "_" for c in nome_modelo) + ".png"
    _salvar(fig, pasta, nome, mostrar)


def grafico_metricas_por_classe(df_classes, classes, pasta, mostrar=False):
    modelos = df_classes["Modelo"].unique()
    largura = 0.8 / len(modelos)
    x = np.arange(len(classes))
    fig, axs = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, metrica in zip(axs, ["Precisão", "Revocação", "F1"]):
        for k, m in enumerate(modelos):
            vals = df_classes[df_classes["Modelo"] == m][metrica].to_numpy()
            ax.bar(x + k * largura - 0.4 + largura / 2, vals, largura, label=m)
        ax.set_ylabel(metrica)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(ncol=len(modelos), loc="lower center", bbox_to_anchor=(0.5, 1.02))
    axs[-1].set_xticks(x, classes)
    axs[-1].set_xlabel("Classe")
    _salvar(fig, pasta, "metricas_por_classe.png", mostrar)


def grafico_f1_folds(resultados, pasta, mostrar=False):
    nomes = list(resultados)
    dados = [resultados[n]["f1_folds"] for n in nomes]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot(dados, tick_labels=nomes, showmeans=True)
    for k, d in enumerate(dados, start=1):
        ax.scatter(np.full(len(d), k) + np.random.default_rng(0).uniform(-0.08, 0.08, len(d)),
                   d, alpha=0.6, s=18, color="k", zorder=3)
    ax.set_ylabel("F1-macro por fold")
    ax.set_title("Distribuição do F1-macro nos 10 folds estratificados")
    ax.grid(axis="y", alpha=0.3)
    _salvar(fig, pasta, "f1_macro_folds.png", mostrar)


def grafico_importancia(modelo, nomes_atributos, pasta, mostrar=False):
    imp = getattr(modelo.named_steps["clf"], "importancias_", None)
    if imp is None:
        return False
    ordem = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([nomes_atributos[i] for i in ordem], np.asarray(imp)[ordem], color="#55A868")
    ax.set_xlabel("Importância (aumento % do erro OOB ao permutar)")
    ax.set_title("Importância de variáveis — Random Forest")
    _salvar(fig, pasta, "importancia_variaveis.png", mostrar)
    return True

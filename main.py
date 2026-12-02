"""
main.py -- roda o experimento completo e salva tabelas e gr√°ficos em ./resultados

    python main.py
"""
import os
import pandas as pd

import avaliacao as av
from modelos import (RegLogMultinomial, SVM, RandomForest,
                     RegLogMultinomialRef, SVMRef, RandomForestRef)

# ------------------------------ CONFIGURÁVEL ------------------------------
CAMINHO_CSV = "yeast.csv"
PASTA_SAIDA = "resultados"
USAR_REFERENCIA = True   # True: usa scikit-learn (para testar o pipeline). False: usa as SUAS classes
N_FOLDS = 10
SEED = 42
N_JOBS = 1               # use -1 para paralelizar a busca de hiperpar√¢metros
MOSTRAR_GRAFICOS = False # True: abre as figuras na tela além de salvar

# Grades de hiperpar√¢metros (vazia = sem busca). Chaves = nomes dos argumentos do __init__.
GRADES = {
    "Regressão Logística": {},
    "SVM (RBF)": {"C": [0.1, 1, 10, 100], "gamma": [0.01, 0.1, 1]},
    "Random Forest": {"F": [1, 4]},   # F do artigo: 1 ou floor(log2(8)+1) = 4
}
# --------------------------------------------------------------------------


def construir_modelos():
    if USAR_REFERENCIA:
        return {"Regressão Logística": RegLogMultinomialRef(),
                "SVM (RBF)": SVMRef(),
                "Random Forest": RandomForestRef(n_arvores=100)}
    return {"Regressão Logística": RegLogMultinomial(),
            "SVM (RBF)": SVM(),
            "Random Forest": RandomForest(n_arvores=100)}


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    X, y, classes, nomes_atributos = av.carregar_yeast(CAMINHO_CSV)
    print(f"Dados: {X.shape[0]} amostras, {X.shape[1]} atributos, {len(classes)} classes {classes}")
    av.grafico_distribuicao_classes(y, classes, PASTA_SAIDA, MOSTRAR_GRAFICOS)

    resultados = {}
    for nome, modelo in construir_modelos().items():
        print(f"\n>>> {nome}")
        resultados[nome] = av.avaliar_modelo(modelo, GRADES[nome], X, y,
                                             n_folds=N_FOLDS, seed=SEED, n_jobs=N_JOBS)
        av.grafico_matriz_confusao(y, resultados[nome]["y_pred"], classes, nome,
                                   PASTA_SAIDA, MOSTRAR_GRAFICOS)

    # Tabelas
    resumo = av.tabela_resumo(resultados, y)
    por_classe = av.tabela_por_classe(resultados, y, classes)
    testes = av.testes_pareados(resultados)
    resumo.to_csv(os.path.join(PASTA_SAIDA, "resumo.csv"), index=False)
    por_classe.to_csv(os.path.join(PASTA_SAIDA, "metricas_por_classe.csv"), index=False)
    testes.to_csv(os.path.join(PASTA_SAIDA, "testes_pareados.csv"), index=False)
    print("\n=== Resumo ===\n", resumo.to_string(index=False))
    print("\n=== Testes pareados (F1-macro por fold) ===\n", testes.to_string(index=False))

    # Gr√°ficos comparativos
    av.grafico_metricas_por_classe(por_classe, classes, PASTA_SAIDA, MOSTRAR_GRAFICOS)
    av.grafico_f1_folds(resultados, PASTA_SAIDA, MOSTRAR_GRAFICOS)

    # Inspe√ß√£o da Random Forest em todos os dados (OOB, import√¢ncia de vari√°veis)
    escolhido = av.hiperparametro_mais_escolhido(resultados["Random Forest"]["params"])
    rf = av.ajustar_final(construir_modelos()["Random Forest"], escolhido, X, y)
    clf = rf.named_steps["clf"]
    print(f"\nRandom Forest final (hiperparâmetros mais escolhidos: {escolhido})")
    for attr in ["oob_error_", "strength_", "rho_", "c_s2_"]:
        if hasattr(clf, attr):
            print(f"  {attr:12s} = {getattr(clf, attr):.4f}")
    if av.grafico_importancia(rf, nomes_atributos, PASTA_SAIDA, MOSTRAR_GRAFICOS):
        print("  Gráfico de importância salvo.")

    print(f"\nPronto. Resultados em ./{PASTA_SAIDA}/")


if __name__ == "__main__":
    main()

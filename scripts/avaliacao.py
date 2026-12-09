"""
avaliacao.py

Script de AVALIACAO cientifica do sistema, criado para atender as
orientacoes recebidas do orientador:

  1) Comparar mais de um modelo/algoritmo (Random Forest, KNN, MLP -
     os mesmos tipos usados nos trabalhos relacionados citados no TCC1:
     Loreto (2023) usou KNN, Silva (2022) usou MLP), registrando as
     MESMAS metricas para todos, permitindo comparacao justa.
  2) Usar validacao cruzada (cross-validation) em vez de depender de um
     unico split treino/teste.
  3) Ir alem da acuracia: calcular tambem loss (log loss), F1-score e
     AUC-ROC (multiclasse, one-vs-rest).
  4) Calcular metricas POR LETRA (nao so uma media global), para
     identificar quais letras o modelo confunde mais.
  5) Gerar uma matriz de confusao para visualizar quais letras sao
     confundidas entre si.
  6) Deixar pronta a analise "o desempenho varia por pessoa?" para
     quando o dataset tiver mais de uma pessoa (hoje o dataset e
     essencialmente de uma unica pessoa - o relatorio avisa isso
     explicitamente em vez de fingir uma analise que nao e possivel
     ainda).

Este script NAO substitui o treinamento.py (que gera o modelo usado em
producao pelo main.py). Ele existe para gerar o material de analise que
vai para o texto do TCC2 (tabelas, matriz de confusao, relatorio).

Atualizacao (TCC 2): alem da validacao cruzada aleatoria (a de antes), o
relatorio agora traz a validacao em BLOCOS DE TEMPO (quadros vizinhos
nunca ficam em treino e teste ao mesmo tempo), que e uma estimativa mais
honesta - ver dataset_utils.py. Tambem usa os atributos geometricos (e z,
quando o dataset tem) e aceita o modo "numeros".

Atualizacao (recomendacoes do orientador):
  - MCC (coeficiente de correlacao de Matthews) junto com acuracia/F1:
    resume a matriz de confusao inteira num numero de -1 a 1 e nao e
    "enganado" por classes com mais amostras.
  - CNN: uma rede convolucional 1D sobre os 21 pontos da mao
    (cnn_landmarks.py) entra na comparacao, se o PyTorch estiver
    instalado (pip install torch). Sem PyTorch, ela e pulada.
  - Todos os modelos tambem sao comparados na validacao em blocos de
    tempo, com media, desvio padrao e VARIANCIA entre as dobras e a
    diferenca entre acuracia de treino e de validacao (sobreajuste).
  - Curva de aprendizado: treina o Random Forest com 10%, 20%, ... 100%
    dos blocos de treino e mostra a acuracia de treino e de validacao,
    respondendo "mais dados melhoram o resultado?".

Saidas geradas em models/ (modo numeros: mesmo nome + "_numeros"):
  - relatorio_avaliacao.md      -> relatorio em markdown com todas as tabelas
  - comparacao_modelos.csv      -> tabela comparativa entre os modelos (cross-validation aleatoria)
  - comparacao_modelos_blocos.csv -> mesma comparacao na validacao em blocos (media/desvio/variancia)
  - desempenho_por_dobra.csv    -> resultado de cada modelo em cada dobra (base da variancia)
  - curva_aprendizado.csv/.png  -> curva de aprendizado (treino x validacao)
  - metricas_por_letra.csv      -> precisao/recall/F1/suporte de cada letra (holdout)
  - matriz_confusao.png         -> imagem da matriz de confusao (holdout)
  - matriz_confusao_blocos.png  -> matriz de confusao da validacao em blocos de tempo

Uso:
    python scripts/avaliacao.py                  # letras
    python scripts/avaliacao.py --modo numeros   # numeros 0-9
    python scripts/avaliacao.py --sem-cnn        # pula a CNN (mais rapido)
"""

import argparse

import sqlite3
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # nao precisa de tela para gerar a imagem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize

from dataset_utils import carregar_csv, grupos_temporais, linhas_com_z, matriz_features
from modos import MODOS
from cnn_landmarks import TORCH_DISPONIVEL, CNNLandmarks

RAIZ = Path(__file__).resolve().parent.parent
MODELS_DIR = RAIZ / "models"
DB_PATH = RAIZ / "sistema_libras.db"

FRACOES_CURVA = (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def obter_modelos(usar_z=False, incluir_cnn=True):
    """Modelos comparados. A CNN so entra se o PyTorch estiver instalado."""
    modelos = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "MLP (rede neural)": MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, random_state=42),
    }
    if incluir_cnn and TORCH_DISPONIVEL:
        modelos["CNN 1D (pontos da mao)"] = CNNLandmarks(usar_z=usar_z)
    elif incluir_cnn:
        print("Aviso: PyTorch nao instalado - a CNN foi pulada (pip install torch para incluir).")
    return modelos


# compatibilidade com codigo antigo que importava MODELOS
MODELOS = obter_modelos(incluir_cnn=False)


def carregar_dataset(csv_file=None, modo="letras"):
    csv_file = csv_file or MODOS[modo]["csv"]
    try:
        df = carregar_csv(csv_file)
    except FileNotFoundError:
        raise SystemExit(f"Arquivo nao encontrado: {csv_file}. Colete dados primeiro.")
    if "label" not in df.columns:
        raise SystemExit(
            "O CSV ainda esta no formato antigo (sem coluna 'label'/'pessoa'). "
            "Rode primeiro: python scripts/migrar_dataset.py --pessoa \"SeuNome\""
        )
    # mesmos atributos do treinamento.py: coordenadas normalizadas +
    # geometricos (+ z, se quase todas as amostras tiverem z)
    usar_z = bool(linhas_com_z(df).mean() >= 0.95)
    X = matriz_features(df, usar_geom=True, usar_z=usar_z)
    y = df["label"]
    pessoas = df["pessoa"] if "pessoa" in df.columns else None
    return df, X, y, pessoas


def comparar_modelos_cv(X, y, n_splits=5, modelos=None):
    """Roda validacao cruzada estratificada para cada modelo e devolve um
    DataFrame comparativo com as MESMAS metricas para todos: acuracia,
    F1 macro, MCC, log loss e AUC-ROC (one-vs-rest, macro)."""
    modelos = modelos if modelos is not None else MODELOS
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    scoring = {
        "acuracia": "accuracy",
        "f1_macro": "f1_macro",
        "mcc": make_scorer(matthews_corrcoef),
        "log_loss": "neg_log_loss",  # sklearn so tem a versao negativa pronta; invertemos o sinal depois
        "auc_roc_ovr": "roc_auc_ovr",
    }

    linhas = []
    for nome_modelo, modelo in modelos.items():
        print(f"Rodando validacao cruzada ({n_splits}-fold) para: {nome_modelo} ...")
        resultado = cross_validate(modelo, X, y, cv=cv, scoring=scoring, n_jobs=1)
        linhas.append({
            "modelo": nome_modelo,
            "acuracia_media": resultado["test_acuracia"].mean(),
            "acuracia_desvio": resultado["test_acuracia"].std(),
            "f1_macro_media": resultado["test_f1_macro"].mean(),
            "f1_macro_desvio": resultado["test_f1_macro"].std(),
            "mcc_media": resultado["test_mcc"].mean(),
            "mcc_desvio": resultado["test_mcc"].std(),
            "log_loss_media": -resultado["test_log_loss"].mean(),
            "auc_roc_ovr_media": resultado["test_auc_roc_ovr"].mean(),
        })

    return pd.DataFrame(linhas).sort_values("acuracia_media", ascending=False).reset_index(drop=True)


def avaliar_modelo_final_holdout(X, y):
    """Treina o modelo principal do projeto (Random Forest) em um split
    treino/teste estratificado e calcula metricas detalhadas por letra +
    matriz de confusao, para a analise qualitativa (quais letras
    confundem mais, etc)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    modelo = RandomForestClassifier(n_estimators=200, random_state=42)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)

    relatorio_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    df_relatorio = pd.DataFrame(relatorio_dict).transpose()

    classes = modelo.classes_
    y_test_bin = label_binarize(y_test, classes=classes)
    auc_por_classe = roc_auc_score(y_test_bin, y_proba, average=None, multi_class="ovr")
    df_relatorio.loc[[c for c in classes], "auc_roc"] = auc_por_classe

    loss_holdout = log_loss(y_test, y_proba, labels=classes)

    matriz = confusion_matrix(y_test, y_pred, labels=classes)

    return modelo, df_relatorio, matriz, classes, loss_holdout, y_test, y_pred


def avaliar_em_blocos(X, y, grupos, n_splits=5, y_pred=None):
    """Validacao cruzada em BLOCOS DE TEMPO (GroupKFold): cada dobra deixa
    de fora blocos contiguos de quadros, entao nao ha quadros quase
    identicos em treino e teste ao mesmo tempo. Devolve um dict com
    acuracia, F1 macro, MCC, relatorio por classe e matriz de confusao, ou
    None se nao houver grupos suficientes. Se y_pred (previsoes fora da
    dobra do Random Forest) ja tiver sido calculado em
    comparar_modelos_blocos(), ele e reaproveitado."""
    n_splits = min(n_splits, len(np.unique(grupos)))
    if n_splits < 2:
        return None
    if y_pred is None:
        y_pred = cross_val_predict(
            RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            X, y, cv=GroupKFold(n_splits=n_splits), groups=grupos,
        )
    classes = np.array(sorted(y.unique()))
    relatorio = pd.DataFrame(classification_report(y, y_pred, output_dict=True, zero_division=0)).transpose()
    return {
        "acuracia": float((y.to_numpy() == y_pred).mean()),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "mcc": float(matthews_corrcoef(y, y_pred)),
        "relatorio": relatorio,
        "matriz": confusion_matrix(y, y_pred, labels=classes),
        "classes": classes,
        "n_splits": n_splits,
    }


def _proba_alinhada(modelo, X, classes):
    """predict_proba com as colunas na ordem de `classes` (se uma classe
    faltou no treino daquela dobra, a coluna fica com zero)."""
    proba = modelo.predict_proba(X)
    saida = np.zeros((len(X), len(classes)))
    pos = {c: i for i, c in enumerate(classes)}
    for j, c in enumerate(modelo.classes_):
        saida[:, pos[c]] = proba[:, j]
    return saida


def comparar_modelos_blocos(X, y, grupos, modelos, n_splits=5):
    """Compara TODOS os modelos na validacao em blocos de tempo.

    Para cada modelo e cada dobra guarda: acuracia, F1 macro e MCC no
    conjunto de validacao, a acuracia no proprio conjunto de treino e o
    log loss. Com isso da para medir:
      - a media (desempenho esperado);
      - o desvio padrao e a VARIANCIA entre as dobras (o quanto o
        resultado muda quando mudam os dados de treino/teste);
      - a diferenca treino - validacao (sinal de sobreajuste/overfitting).
    O AUC-ROC e calculado uma vez sobre todas as previsoes fora da dobra.

    Devolve (df_resumo, df_por_dobra, previsoes_por_modelo)."""
    n_splits = min(n_splits, len(np.unique(grupos)))
    if n_splits < 2:
        return None, None, {}
    classes = np.array(sorted(y.unique()))
    y_np = y.to_numpy()
    dobras = list(GroupKFold(n_splits=n_splits).split(X, y, grupos))

    linhas_dobra, linhas_resumo, previsoes = [], [], {}
    for nome, modelo in modelos.items():
        print(f"Validacao em blocos ({n_splits} dobras) para: {nome} ...")
        y_pred = np.empty(len(y_np), dtype=object)
        proba = np.zeros((len(y_np), len(classes)))
        for k, (tr, te) in enumerate(dobras, start=1):
            m = clone(modelo).fit(X[tr], y_np[tr])
            p_te = _proba_alinhada(m, X[te], classes)
            pred_te = classes[p_te.argmax(axis=1)]
            pred_tr = m.predict(X[tr])
            y_pred[te], proba[te] = pred_te, p_te
            linhas_dobra.append({
                "modelo": nome,
                "dobra": k,
                "acuracia_treino": float((pred_tr == y_np[tr]).mean()),
                "acuracia": float((pred_te == y_np[te]).mean()),
                "f1_macro": float(f1_score(y_np[te], pred_te, average="macro")),
                "mcc": float(matthews_corrcoef(y_np[te], pred_te)),
                "log_loss": float(log_loss(y_np[te], np.clip(p_te, 1e-15, 1), labels=classes)),
            })
        previsoes[nome] = y_pred
        d = pd.DataFrame([l for l in linhas_dobra if l["modelo"] == nome])
        linhas_resumo.append({
            "modelo": nome,
            "acuracia_media": d["acuracia"].mean(),
            "acuracia_desvio": d["acuracia"].std(ddof=0),
            "acuracia_variancia": d["acuracia"].var(ddof=0),
            "f1_macro_media": d["f1_macro"].mean(),
            "f1_macro_desvio": d["f1_macro"].std(ddof=0),
            "mcc_media": d["mcc"].mean(),
            "mcc_desvio": d["mcc"].std(ddof=0),
            "mcc_variancia": d["mcc"].var(ddof=0),
            "log_loss_media": d["log_loss"].mean(),
            "log_loss_desvio": d["log_loss"].std(ddof=0),
            "auc_roc_ovr": float(roc_auc_score(label_binarize(y_np, classes=classes), proba,
                                               average="macro", multi_class="ovr")),
            "acuracia_treino_media": d["acuracia_treino"].mean(),
            "diferenca_treino_validacao": d["acuracia_treino"].mean() - d["acuracia"].mean(),
        })
    df_resumo = pd.DataFrame(linhas_resumo).sort_values("mcc_media", ascending=False).reset_index(drop=True)
    return df_resumo, pd.DataFrame(linhas_dobra), previsoes


def curva_aprendizado(X, y, grupos, modelo=None, fracoes=FRACOES_CURVA, n_splits=5, seed=42):
    """Curva de aprendizado em blocos de tempo.

    Para cada dobra do GroupKFold, o conjunto de validacao fica FIXO e o
    treino usa so uma fracao dos blocos de cada sessao de coleta (10%,
    20%, ... 100%). Mede a acuracia no treino e na validacao. Se a
    validacao ainda sobe no fim da curva, mais dados devem ajudar; se ja
    estabilizou, o ganho vira de dados mais DIVERSOS (outras pessoas,
    angulos, iluminacao), nao de mais quadros iguais."""
    modelo = modelo if modelo is not None else RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    n_splits = min(n_splits, len(np.unique(grupos)))
    if n_splits < 2:
        return None
    y_np = y.to_numpy()
    grupos = np.asarray(grupos)
    rng = np.random.default_rng(seed)
    linhas = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, grupos), start=1):
        g_tr = np.unique(grupos[tr])
        sessoes = g_tr // 1000
        # ordem aleatoria (fixa) dos blocos dentro de cada sessao
        ordem = {s: rng.permutation(g_tr[sessoes == s]) for s in np.unique(sessoes)}
        for f in fracoes:
            escolhidos = np.concatenate([b[: max(1, int(round(f * len(b))))] for b in ordem.values()])
            sub = tr[np.isin(grupos[tr], escolhidos)]
            m = clone(modelo).fit(X[sub], y_np[sub])
            linhas.append({
                "fracao": f,
                "dobra": k,
                "amostras_treino": len(sub),
                "acuracia_treino": float(m.score(X[sub], y_np[sub])),
                "acuracia_validacao": float(m.score(X[te], y_np[te])),
            })
        print(f"  curva de aprendizado: dobra {k}/{n_splits} concluida")
    d = pd.DataFrame(linhas)
    return d.groupby("fracao").agg(
        amostras_treino=("amostras_treino", "mean"),
        acuracia_treino_media=("acuracia_treino", "mean"),
        acuracia_treino_desvio=("acuracia_treino", lambda v: v.std(ddof=0)),
        acuracia_validacao_media=("acuracia_validacao", "mean"),
        acuracia_validacao_desvio=("acuracia_validacao", lambda v: v.std(ddof=0)),
    ).reset_index()


def salvar_curva_aprendizado_png(df_curva, caminho, titulo):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = df_curva["amostras_treino"]
    for col, rotulo, cor in (("acuracia_treino", "Treino", "#2a6fdb"),
                             ("acuracia_validacao", "Validação (blocos de tempo)", "#e07a1f")):
        m = df_curva[f"{col}_media"] * 100
        dp = df_curva[f"{col}_desvio"] * 100
        ax.plot(x, m, marker="o", color=cor, label=rotulo)
        ax.fill_between(x, m - dp, m + dp, color=cor, alpha=0.18)
    ax.set_xlabel("Amostras usadas no treino")
    ax.set_ylabel("Acurácia (%)")
    ax.set_title(titulo)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def pares_mais_confundidos(matriz, classes, top_n=8):
    """Retorna os pares de letras (real, prevista) mais confundidos entre
    si (fora da diagonal principal), para a analise 'existem letras que
    sao frequentemente confundidas?'."""
    pares = []
    for i, real in enumerate(classes):
        for j, prevista in enumerate(classes):
            if i != j and matriz[i, j] > 0:
                pares.append((real, prevista, int(matriz[i, j])))
    pares.sort(key=lambda x: x[2], reverse=True)
    return pares[:top_n]


def salvar_matriz_confusao_png(matriz, classes, caminho, titulo="Matriz de confusao - Random Forest (conjunto de teste)"):
    fig, ax = plt.subplots(figsize=(11, 11))
    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(titulo)
    plt.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def analisar_por_pessoa(df, X, y, pessoas):
    """Se o dataset tiver mais de uma pessoa, treina em N-1 pessoas e
    testa na pessoa restante (validacao 'leave-one-person-out'), o jeito
    correto de responder 'o modelo generaliza para outras pessoas, ou so
    decorou uma pessoa especifica?'. Se so houver uma pessoa no dataset,
    explica isso no relatorio em vez de fingir uma analise."""
    pessoas_unicas = sorted(pessoas.dropna().unique()) if pessoas is not None else []

    if len(pessoas_unicas) < 2:
        return None, pessoas_unicas

    linhas = []
    for pessoa_teste in pessoas_unicas:
        idx_teste = pessoas == pessoa_teste
        idx_treino = ~idx_teste

        if idx_teste.sum() == 0 or idx_treino.sum() == 0:
            continue

        modelo = RandomForestClassifier(n_estimators=200, random_state=42)
        modelo.fit(X[idx_treino.to_numpy()], y[idx_treino])
        acc = modelo.score(X[idx_teste.to_numpy()], y[idx_teste])
        linhas.append({"pessoa_teste": pessoa_teste, "amostras_teste": int(idx_teste.sum()), "acuracia": acc})

    return pd.DataFrame(linhas), pessoas_unicas


def registrar_comparacao_no_db(df_comparacao, df_blocos=None):
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS logs_avaliacao (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                data_avaliacao TEXT,
                modelo TEXT,
                acuracia_media REAL,
                f1_macro_media REAL,
                log_loss_media REAL,
                auc_roc_ovr_media REAL
            )
        ''')
        # colunas novas (bancos criados antes desta versao nao as tem)
        existentes = {c[1] for c in cursor.execute("PRAGMA table_info(logs_avaliacao)")}
        for coluna, tipo in (("validacao", "TEXT"), ("mcc_media", "REAL"),
                             ("acuracia_desvio", "REAL"), ("acuracia_variancia", "REAL")):
            if coluna not in existentes:
                cursor.execute(f"ALTER TABLE logs_avaliacao ADD COLUMN {coluna} {tipo}")
        data_atual = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        linhas = [("aleatoria", l, l["auc_roc_ovr_media"]) for _, l in df_comparacao.iterrows()]
        if df_blocos is not None:
            linhas += [("blocos de tempo", l, l["auc_roc_ovr"]) for _, l in df_blocos.iterrows()]
        for validacao, linha, auc in linhas:
            cursor.execute(
                """INSERT INTO logs_avaliacao
                   (data_avaliacao, modelo, validacao, acuracia_media, acuracia_desvio, acuracia_variancia,
                    f1_macro_media, mcc_media, log_loss_media, auc_roc_ovr_media)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (data_atual, linha["modelo"], validacao, linha["acuracia_media"], linha["acuracia_desvio"],
                 linha["acuracia_desvio"] ** 2, linha["f1_macro_media"], linha["mcc_media"],
                 linha["log_loss_media"], auc),
            )
        conn.commit()
        conn.close()
        print("Comparacao de modelos registrada no SQLite (tabela logs_avaliacao).")
    except sqlite3.OperationalError as e:
        print(f"Aviso: nao foi possivel gravar a comparacao no SQLite ({e}). "
              f"Os arquivos de relatorio (CSV/MD) foram gerados normalmente.")


def escrever_relatorio_md(caminho, df, df_comparacao, df_relatorio_letras, matriz, classes,
                           loss_holdout, pares_confundidos, df_pessoa, pessoas_unicas, blocos=None,
                           descricao_atributos="", df_blocos=None, df_curva=None, sufixo=""):
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("# Relatorio de avaliacao - Sistema de Reconhecimento de Libras\n\n")
        f.write(f"Gerado em {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")

        f.write("## 1. Resumo do dataset\n\n")
        f.write(f"- Total de amostras: {len(df)}\n")
        f.write(f"- Letras/classes distintas: {df['label'].nunique()}\n")
        if "pessoa" in df.columns:
            f.write(f"- Pessoas distintas no dataset: {df['pessoa'].nunique()} ({', '.join(pessoas_unicas) if pessoas_unicas else df['pessoa'].unique()[0]})\n")
        if descricao_atributos:
            f.write(f"- Atributos usados: {descricao_atributos}\n")
        f.write("\n### Amostras por letra\n\n")
        contagem = df["label"].value_counts().sort_index()
        f.write("| Letra | Amostras |\n|---|---|\n")
        for letra, qtd in contagem.items():
            f.write(f"| {letra} | {qtd} |\n")

        f.write("\n## 2. Comparacao entre modelos (validacao cruzada 5-fold)\n\n")
        f.write("Mesmas metricas calculadas para todos os modelos, sobre o dataset inteiro:\n\n")
        f.write("| Modelo | Acuracia | F1 (macro) | MCC | Log Loss | AUC-ROC (OvR) |\n")
        f.write("|---|---|---|---|---|---|\n")
        for _, linha in df_comparacao.iterrows():
            f.write(f"| {linha['modelo']} | {linha['acuracia_media']*100:.2f}% (+/- {linha['acuracia_desvio']*100:.2f}) "
                     f"| {linha['f1_macro_media']:.4f} | {linha['mcc_media']:.4f} | {linha['log_loss_media']:.4f} "
                     f"| {linha['auc_roc_ovr_media']:.4f} |\n")
        f.write(
            "\nMCC (coeficiente de correlacao de Matthews): vai de -1 a 1 (1 = acerta tudo, 0 = igual a "
            "chutar). Usa a matriz de confusao inteira, entao nao fica inflado quando uma classe tem "
            "mais amostras que as outras.\n"
        )

        f.write("\n### 2.1 Comparacao entre modelos na validacao em blocos de tempo\n\n")
        if df_blocos is None:
            f.write("Nao foi possivel calcular (poucos grupos de amostras).\n")
        else:
            f.write(
                "Mesmos modelos, agora deixando de fora blocos inteiros de tempo em cada dobra "
                "(estimativa mais proxima do uso real). Media +/- desvio padrao entre as 5 dobras; "
                "a variancia e o desvio padrao ao quadrado. 'Treino' e a acuracia no proprio "
                "conjunto de treino; a diferenca treino - validacao indica sobreajuste.\n\n"
            )
            f.write("| Modelo | Acuracia | Variancia (pp^2) | F1 (macro) | MCC | Log Loss | AUC-ROC | Treino | Treino - validacao |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for _, l in df_blocos.iterrows():
                f.write(
                    f"| {l['modelo']} | {l['acuracia_media']*100:.2f}% (+/- {l['acuracia_desvio']*100:.2f}) "
                    f"| {l['acuracia_variancia']*1e4:.2f} | {l['f1_macro_media']:.4f} (+/- {l['f1_macro_desvio']:.4f}) "
                    f"| {l['mcc_media']:.4f} (+/- {l['mcc_desvio']:.4f}) | {l['log_loss_media']:.4f} "
                    f"| {l['auc_roc_ovr']:.4f} | {l['acuracia_treino_media']*100:.2f}% "
                    f"| {l['diferenca_treino_validacao']*100:.2f} pp |\n"
                )
            f.write(f"\nResultado de cada dobra: `desempenho_por_dobra{sufixo}.csv`.\n")

        f.write("\n### 2.2 Random Forest na validacao em blocos de tempo (por classe)\n\n")
        if blocos is None:
            f.write("Nao foi possivel calcular (poucos grupos de amostras).\n")
        else:
            f.write(
                "As amostras sao gravadas em sequencia e quadros vizinhos ficam quase identicos; "
                "na validacao aleatoria acima eles aparecem em treino e teste ao mesmo tempo, o que "
                "torna o resultado otimista. Aqui, cada dobra deixa de fora blocos inteiros de tempo "
                f"(GroupKFold, {blocos['n_splits']} dobras), estimativa mais proxima do uso real "
                "(Random Forest):\n\n"
            )
            f.write(f"- Acuracia (blocos de tempo): {blocos['acuracia']*100:.2f}%\n")
            f.write(f"- F1 macro (blocos de tempo): {blocos['f1_macro']:.4f}\n")
            f.write(f"- MCC (blocos de tempo): {blocos['mcc']:.4f}\n\n")
            rel = blocos["relatorio"]
            f.write("| Classe | Precisao | Recall | F1-score | Suporte |\n|---|---|---|---|---|\n")
            for letra in blocos["classes"]:
                linha = rel.loc[letra]
                f.write(f"| {letra} | {linha['precision']:.3f} | {linha['recall']:.3f} | "
                         f"{linha['f1-score']:.3f} | {int(linha['support'])} |\n")
            pares_b = pares_mais_confundidos(blocos["matriz"], blocos["classes"])
            if pares_b:
                f.write("\nConfusoes mais frequentes na validacao em blocos de tempo:\n\n")
                f.write("| Classe real | Confundida com | Quantidade |\n|---|---|---|\n")
                for real, prevista, qtd in pares_b:
                    f.write(f"| {real} | {prevista} | {qtd} |\n")
            f.write("\nVeja `matriz_confusao_blocos` (imagem) para o mapa completo.\n")

        f.write("\n## 3. Metricas por letra (modelo Random Forest, conjunto de teste holdout 20%)\n\n")
        f.write(f"Log loss no holdout: {loss_holdout:.4f}\n\n")
        f.write("| Letra | Precisao | Recall | F1-score | AUC-ROC | Suporte |\n|---|---|---|---|---|---|\n")
        for letra in classes:
            linha = df_relatorio_letras.loc[letra]
            f.write(f"| {letra} | {linha['precision']:.3f} | {linha['recall']:.3f} | {linha['f1-score']:.3f} "
                     f"| {linha.get('auc_roc', float('nan')):.3f} | {int(linha['support'])} |\n")

        acc_geral = df_relatorio_letras.loc["accuracy", "precision"] if "accuracy" in df_relatorio_letras.index else None
        f.write(f"\n**Piores letras (menor F1-score):**\n\n")
        piores = df_relatorio_letras.loc[list(classes)].sort_values("f1-score").head(5)
        for letra, linha in piores.iterrows():
            f.write(f"- {letra}: F1 = {linha['f1-score']:.3f}\n")

        f.write("\n**Melhores letras (maior F1-score):**\n\n")
        melhores = df_relatorio_letras.loc[list(classes)].sort_values("f1-score", ascending=False).head(5)
        for letra, linha in melhores.iterrows():
            f.write(f"- {letra}: F1 = {linha['f1-score']:.3f}\n")

        f.write("\n## 4. Letras mais confundidas entre si\n\n")
        if pares_confundidos:
            f.write("| Letra real | Confundida com | Quantidade de vezes (no teste) |\n|---|---|---|\n")
            for real, prevista, qtd in pares_confundidos:
                f.write(f"| {real} | {prevista} | {qtd} |\n")
        else:
            f.write("Nenhuma confusao relevante encontrada no conjunto de teste.\n")
        f.write("\nVeja a imagem `matriz_confusao.png` para o mapa completo de confusoes.\n")

        f.write("\n## 5. O desempenho varia de acordo com a pessoa?\n\n")
        if df_pessoa is None:
            f.write(
                "**Ainda nao e possivel responder isso com confianca**: o dataset atual tem "
                f"praticamente uma unica pessoa registrada ({', '.join(pessoas_unicas) if pessoas_unicas else 'desconhecida'}). "
                "O orientador pediu a coleta de sinais de 3 ou 4 pessoas diferentes justamente para "
                "permitir esta analise (testar se o modelo generaliza para maos/estilos diferentes, "
                "em vez de ter decorado as caracteristicas de uma unica pessoa). Assim que houver dados "
                "de mais pessoas, basta rodar este script novamente: essa secao passa a ser preenchida "
                "automaticamente com uma validacao 'deixe uma pessoa de fora' (treina com todas as "
                "pessoas menos uma, testa na pessoa deixada de fora).\n"
            )
        else:
            f.write("Validacao 'deixe uma pessoa de fora' (treina com as demais pessoas, testa na pessoa indicada):\n\n")
            f.write("| Pessoa (teste) | Amostras de teste | Acuracia |\n|---|---|---|\n")
            for _, linha in df_pessoa.iterrows():
                f.write(f"| {linha['pessoa_teste']} | {linha['amostras_teste']} | {linha['acuracia']*100:.2f}% |\n")

        f.write("\n## 6. Aumentar a quantidade de dados melhora os resultados? (curva de aprendizado)\n\n")
        if df_curva is None:
            f.write("Nao foi possivel calcular (poucos grupos de amostras).\n")
        else:
            f.write(
                "Random Forest treinado com uma fracao dos blocos de treino de cada sessao, sempre "
                "validado nos mesmos blocos deixados de fora (5 dobras, media +/- desvio padrao):\n\n"
            )
            f.write("| Fracao do treino | Amostras (media) | Acuracia treino | Acuracia validacao |\n|---|---|---|---|\n")
            for _, l in df_curva.iterrows():
                f.write(f"| {l['fracao']*100:.0f}% | {l['amostras_treino']:.0f} "
                         f"| {l['acuracia_treino_media']*100:.2f}% (+/- {l['acuracia_treino_desvio']*100:.2f}) "
                         f"| {l['acuracia_validacao_media']*100:.2f}% (+/- {l['acuracia_validacao_desvio']*100:.2f}) |\n")
            ini, fim = df_curva.iloc[0], df_curva.iloc[-1]
            penult = df_curva.iloc[-2] if len(df_curva) > 1 else ini
            ganho_total = (fim["acuracia_validacao_media"] - ini["acuracia_validacao_media"]) * 100
            ganho_final = (fim["acuracia_validacao_media"] - penult["acuracia_validacao_media"]) * 100
            gap = (fim["acuracia_treino_media"] - fim["acuracia_validacao_media"]) * 100
            f.write(
                f"\nDe {ini['fracao']*100:.0f}% para 100% dos dados a acuracia de validacao mudou "
                f"{ganho_total:+.2f} pontos percentuais; no ultimo trecho da curva "
                f"({penult['fracao']*100:.0f}% -> 100%) mudou {ganho_final:+.2f} pp. "
                f"Com todos os dados, a diferenca treino - validacao e de {gap:.2f} pp "
                "(o treino fica perto de 100% porque o Random Forest praticamente memoriza o treino; "
                "uma diferenca grande indica variancia alta/sobreajuste, uma diferenca pequena com "
                "acuracia baixa indicaria vies alto/modelo simples demais).\n"
            )
            f.write(f"\nImagem: `curva_aprendizado{sufixo}.png`.\n")
        f.write(
            "\nObservacao: a curva mede o efeito de MAIS QUADROS da mesma pessoa. O efeito de mais "
            "PESSOAS so aparece na secao 5, depois da coleta com outros voluntarios.\n"
        )

    print(f"Relatorio salvo em: {caminho}")


def main(modo="letras", incluir_cnn=True):
    cfg = MODOS[modo]
    sufixo = cfg["sufixo_arquivos"]
    MODELS_DIR.mkdir(exist_ok=True)

    print(f"=== Avaliacao - modo: {cfg['nome']} ===")
    print("Carregando o dataset e calculando os atributos...")
    df, X, y, pessoas = carregar_dataset(modo=modo)
    print(f"{len(df)} amostras, {y.nunique()} classes distintas, {X.shape[1]} atributos por amostra.")

    usa_z = bool(linhas_com_z(df).mean() >= 0.95)
    descricao_atributos = (
        f"{X.shape[1]} (42 coordenadas normalizadas + atributos geometricos"
        f"{' + profundidade z' if usa_z else ''})"
    )

    modelos = obter_modelos(usar_z=usa_z, incluir_cnn=incluir_cnn)

    df_comparacao = comparar_modelos_cv(X, y, modelos=modelos)
    df_comparacao.to_csv(MODELS_DIR / f"comparacao_modelos{sufixo}.csv", index=False)
    print("\n=== Comparacao entre modelos (cross-validation aleatoria) ===")
    print(df_comparacao.to_string(index=False))

    print("\nValidacao em BLOCOS DE TEMPO (todos os modelos)...")
    grupos = grupos_temporais(df)
    df_blocos, df_dobras, previsoes = comparar_modelos_blocos(X, y, grupos, modelos)
    if df_blocos is not None:
        df_blocos.to_csv(MODELS_DIR / f"comparacao_modelos_blocos{sufixo}.csv", index=False)
        df_dobras.to_csv(MODELS_DIR / f"desempenho_por_dobra{sufixo}.csv", index=False)
        print("\n=== Comparacao entre modelos (blocos de tempo) ===")
        print(df_blocos[["modelo", "acuracia_media", "acuracia_desvio", "mcc_media",
                         "diferenca_treino_validacao"]].to_string(index=False))
    blocos = avaliar_em_blocos(X, y, grupos, y_pred=previsoes.get("RandomForest"))
    if blocos is not None:
        print(f"Acuracia em blocos de tempo: {blocos['acuracia'] * 100:.2f}%  |  F1 macro: {blocos['f1_macro']:.4f}")
        salvar_matriz_confusao_png(
            blocos["matriz"], blocos["classes"], MODELS_DIR / f"matriz_confusao_blocos{sufixo}.png",
            titulo="Matriz de confusao - Random Forest (validacao em blocos de tempo)")
        print(f"Matriz de confusao (blocos) salva em: {MODELS_DIR / f'matriz_confusao_blocos{sufixo}.png'}")

    print("\nAvaliando o modelo Random Forest em detalhe (holdout 20%)...")
    modelo, df_relatorio_letras, matriz, classes, loss_holdout, y_test, y_pred = avaliar_modelo_final_holdout(X, y)
    df_relatorio_letras.to_csv(MODELS_DIR / f"metricas_por_letra{sufixo}.csv")

    salvar_matriz_confusao_png(matriz, classes, MODELS_DIR / f"matriz_confusao{sufixo}.png")
    print(f"Matriz de confusao salva em: {MODELS_DIR / f'matriz_confusao{sufixo}.png'}")

    pares_confundidos = pares_mais_confundidos(matriz, classes)

    print("\nCurva de aprendizado (Random Forest, blocos de tempo)...")
    df_curva = curva_aprendizado(X, y, grupos)
    if df_curva is not None:
        df_curva.to_csv(MODELS_DIR / f"curva_aprendizado{sufixo}.csv", index=False)
        salvar_curva_aprendizado_png(
            df_curva, MODELS_DIR / f"curva_aprendizado{sufixo}.png",
            titulo=f"Curva de aprendizado - Random Forest ({cfg['nome'].lower()})")
        print(df_curva.to_string(index=False))

    print("\nAnalisando desempenho por pessoa (se houver mais de uma no dataset)...")
    df_pessoa, pessoas_unicas = analisar_por_pessoa(df, X, y, pessoas)

    escrever_relatorio_md(
        MODELS_DIR / f"relatorio_avaliacao{sufixo}.md",
        df, df_comparacao, df_relatorio_letras, matriz, classes,
        loss_holdout, pares_confundidos, df_pessoa, pessoas_unicas,
        blocos=blocos, descricao_atributos=descricao_atributos,
        df_blocos=df_blocos, df_curva=df_curva, sufixo=sufixo,
    )

    registrar_comparacao_no_db(df_comparacao, df_blocos)

    print("\nConcluido! Arquivos gerados em models/:")
    print(f"  - relatorio_avaliacao{sufixo}.md")
    print(f"  - comparacao_modelos{sufixo}.csv / comparacao_modelos_blocos{sufixo}.csv")
    print(f"  - desempenho_por_dobra{sufixo}.csv")
    print(f"  - curva_aprendizado{sufixo}.csv / .png")
    print(f"  - metricas_por_letra{sufixo}.csv")
    print(f"  - matriz_confusao{sufixo}.png")
    print(f"  - matriz_confusao_blocos{sufixo}.png")


def _parse_args():
    parser = argparse.ArgumentParser(description="Avalia o classificador estatico (letras ou numeros).")
    parser.add_argument("--modo", choices=list(MODOS), default="letras", help="'letras' (padrao) ou 'numeros'")
    parser.add_argument("--sem-cnn", action="store_true", help="nao inclui a CNN (mais rapido)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(modo=args.modo, incluir_cnn=not args.sem_cnn)

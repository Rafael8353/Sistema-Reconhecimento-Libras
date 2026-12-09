# Relatorio de avaliacao - Sistema de Reconhecimento de Libras

Gerado em 08/12/2026 23:25:53

## 1. Resumo do dataset

- Total de amostras: 7303
- Letras/classes distintas: 23
- Pessoas distintas no dataset: 1 (Rafael)
- Atributos usados: 62 (42 coordenadas normalizadas + atributos geometricos)

### Amostras por letra

| Letra | Amostras |
|---|---|
| A | 243 |
| B | 246 |
| C | 241 |
| D | 246 |
| E | 254 |
| F | 515 |
| G | 335 |
| H | 254 |
| I | 364 |
| K | 274 |
| L | 407 |
| M | 371 |
| N | 364 |
| O | 264 |
| P | 263 |
| Q | 279 |
| R | 412 |
| S | 283 |
| T | 437 |
| U | 431 |
| V | 272 |
| W | 267 |
| Y | 281 |

## 2. Comparacao entre modelos (validacao cruzada 5-fold)

Mesmas metricas calculadas para todos os modelos, sobre o dataset inteiro:

| Modelo | Acuracia | F1 (macro) | MCC | Log Loss | AUC-ROC (OvR) |
|---|---|---|---|---|---|
| CNN 1D (pontos da mao) | 99.53% (+/- 0.13) | 0.9960 | 0.9951 | 0.0232 | 0.9999 |
| RandomForest | 99.44% (+/- 0.12) | 0.9950 | 0.9941 | 0.0558 | 1.0000 |
| MLP (rede neural) | 99.11% (+/- 0.21) | 0.9925 | 0.9907 | 0.0338 | 0.9999 |
| KNN (k=5) | 98.85% (+/- 0.26) | 0.9906 | 0.9880 | 0.0929 | 0.9991 |

MCC (coeficiente de correlacao de Matthews): vai de -1 a 1 (1 = acerta tudo, 0 = igual a chutar). Usa a matriz de confusao inteira, entao nao fica inflado quando uma classe tem mais amostras que as outras.

### 2.1 Comparacao entre modelos na validacao em blocos de tempo

Mesmos modelos, agora deixando de fora blocos inteiros de tempo em cada dobra (estimativa mais proxima do uso real). Media +/- desvio padrao entre as 5 dobras; a variancia e o desvio padrao ao quadrado. 'Treino' e a acuracia no proprio conjunto de treino; a diferenca treino - validacao indica sobreajuste.

| Modelo | Acuracia | Variancia (pp^2) | F1 (macro) | MCC | Log Loss | AUC-ROC | Treino | Treino - validacao |
|---|---|---|---|---|---|---|---|---|
| CNN 1D (pontos da mao) | 98.80% (+/- 0.60) | 0.36 | 0.9884 (+/- 0.0072) | 0.9874 (+/- 0.0063) | 0.0569 | 0.9998 | 99.95% | 1.15 pp |
| RandomForest | 97.95% (+/- 0.80) | 0.64 | 0.9810 (+/- 0.0086) | 0.9785 (+/- 0.0084) | 0.1266 | 0.9997 | 100.00% | 2.05 pp |
| MLP (rede neural) | 97.70% (+/- 0.87) | 0.75 | 0.9795 (+/- 0.0080) | 0.9759 (+/- 0.0091) | 0.0885 | 0.9995 | 99.82% | 2.12 pp |
| KNN (k=5) | 96.82% (+/- 0.75) | 0.56 | 0.9733 (+/- 0.0063) | 0.9668 (+/- 0.0077) | 0.4809 | 0.9940 | 99.36% | 2.54 pp |

Resultado de cada dobra: `desempenho_por_dobra.csv`.

### 2.2 Random Forest na validacao em blocos de tempo (por classe)

As amostras sao gravadas em sequencia e quadros vizinhos ficam quase identicos; na validacao aleatoria acima eles aparecem em treino e teste ao mesmo tempo, o que torna o resultado otimista. Aqui, cada dobra deixa de fora blocos inteiros de tempo (GroupKFold, 5 dobras), estimativa mais proxima do uso real (Random Forest):

- Acuracia (blocos de tempo): 97.95%
- F1 macro (blocos de tempo): 0.9826
- MCC (blocos de tempo): 0.9785

| Classe | Precisao | Recall | F1-score | Suporte |
|---|---|---|---|---|
| A | 0.996 | 1.000 | 0.998 | 243 |
| B | 0.988 | 1.000 | 0.994 | 246 |
| C | 0.996 | 0.992 | 0.994 | 241 |
| D | 1.000 | 0.992 | 0.996 | 246 |
| E | 0.981 | 1.000 | 0.990 | 254 |
| F | 0.947 | 0.938 | 0.942 | 515 |
| G | 0.979 | 0.997 | 0.988 | 335 |
| H | 0.984 | 0.988 | 0.986 | 254 |
| I | 0.997 | 0.992 | 0.994 | 364 |
| K | 0.993 | 0.978 | 0.985 | 274 |
| L | 1.000 | 0.978 | 0.989 | 407 |
| M | 0.983 | 0.960 | 0.971 | 371 |
| N | 0.957 | 0.986 | 0.972 | 364 |
| O | 0.989 | 1.000 | 0.994 | 264 |
| P | 0.989 | 0.996 | 0.992 | 263 |
| Q | 1.000 | 0.989 | 0.995 | 279 |
| R | 0.973 | 0.973 | 0.973 | 412 |
| S | 0.989 | 0.996 | 0.993 | 283 |
| T | 0.936 | 0.936 | 0.936 | 437 |
| U | 0.963 | 0.968 | 0.965 | 431 |
| V | 0.952 | 0.949 | 0.950 | 272 |
| W | 1.000 | 1.000 | 1.000 | 267 |
| Y | 1.000 | 1.000 | 1.000 | 281 |

Confusoes mais frequentes na validacao em blocos de tempo:

| Classe real | Confundida com | Quantidade |
|---|---|---|
| F | T | 28 |
| T | F | 27 |
| M | N | 13 |
| V | U | 13 |
| U | R | 9 |
| R | V | 8 |
| L | G | 7 |
| N | M | 5 |

Veja `matriz_confusao_blocos` (imagem) para o mapa completo.

## 3. Metricas por letra (modelo Random Forest, conjunto de teste holdout 20%)

Log loss no holdout: 0.0551

| Letra | Precisao | Recall | F1-score | AUC-ROC | Suporte |
|---|---|---|---|---|---|
| A | 1.000 | 1.000 | 1.000 | 1.000 | 49 |
| B | 1.000 | 1.000 | 1.000 | 1.000 | 49 |
| C | 1.000 | 1.000 | 1.000 | 1.000 | 48 |
| D | 1.000 | 0.959 | 0.979 | 1.000 | 49 |
| E | 0.981 | 1.000 | 0.990 | 1.000 | 51 |
| F | 0.990 | 0.990 | 0.990 | 1.000 | 103 |
| G | 1.000 | 1.000 | 1.000 | 1.000 | 67 |
| H | 1.000 | 1.000 | 1.000 | 1.000 | 51 |
| I | 0.973 | 0.973 | 0.973 | 1.000 | 73 |
| K | 1.000 | 1.000 | 1.000 | 1.000 | 55 |
| L | 1.000 | 1.000 | 1.000 | 1.000 | 81 |
| M | 1.000 | 1.000 | 1.000 | 1.000 | 74 |
| N | 1.000 | 1.000 | 1.000 | 1.000 | 73 |
| O | 1.000 | 1.000 | 1.000 | 1.000 | 53 |
| P | 1.000 | 1.000 | 1.000 | 1.000 | 53 |
| Q | 1.000 | 1.000 | 1.000 | 1.000 | 56 |
| R | 0.976 | 0.988 | 0.982 | 1.000 | 82 |
| S | 0.966 | 1.000 | 0.983 | 1.000 | 57 |
| T | 1.000 | 0.989 | 0.994 | 1.000 | 88 |
| U | 0.988 | 0.965 | 0.976 | 1.000 | 86 |
| V | 0.982 | 1.000 | 0.991 | 1.000 | 54 |
| W | 1.000 | 1.000 | 1.000 | 1.000 | 53 |
| Y | 1.000 | 1.000 | 1.000 | 1.000 | 56 |

**Piores letras (menor F1-score):**

- I: F1 = 0.973
- U: F1 = 0.976
- D: F1 = 0.979
- R: F1 = 0.982
- S: F1 = 0.983

**Melhores letras (maior F1-score):**

- A: F1 = 1.000
- B: F1 = 1.000
- C: F1 = 1.000
- G: F1 = 1.000
- L: F1 = 1.000

## 4. Letras mais confundidas entre si

| Letra real | Confundida com | Quantidade de vezes (no teste) |
|---|---|---|
| D | I | 2 |
| I | S | 2 |
| U | R | 2 |
| F | E | 1 |
| R | U | 1 |
| T | F | 1 |
| U | V | 1 |

Veja a imagem `matriz_confusao.png` para o mapa completo de confusoes.

## 5. O desempenho varia de acordo com a pessoa?

**Ainda nao e possivel responder isso com confianca**: o dataset atual tem praticamente uma unica pessoa registrada (Rafael). O orientador pediu a coleta de sinais de 3 ou 4 pessoas diferentes justamente para permitir esta analise (testar se o modelo generaliza para maos/estilos diferentes, em vez de ter decorado as caracteristicas de uma unica pessoa). Assim que houver dados de mais pessoas, basta rodar este script novamente: essa secao passa a ser preenchida automaticamente com uma validacao 'deixe uma pessoa de fora' (treina com todas as pessoas menos uma, testa na pessoa deixada de fora).

## 6. Aumentar a quantidade de dados melhora os resultados? (curva de aprendizado)

Random Forest treinado com uma fracao dos blocos de treino de cada sessao, sempre validado nos mesmos blocos deixados de fora (5 dobras, media +/- desvio padrao):

| Fracao do treino | Amostras (media) | Acuracia treino | Acuracia validacao |
|---|---|---|---|
| 10% | 730 | 100.00% (+/- 0.00) | 84.62% (+/- 3.08) |
| 20% | 1339 | 100.00% (+/- 0.00) | 88.59% (+/- 2.70) |
| 35% | 2068 | 100.00% (+/- 0.00) | 93.39% (+/- 0.86) |
| 50% | 2920 | 100.00% (+/- 0.00) | 95.10% (+/- 1.19) |
| 65% | 3772 | 100.00% (+/- 0.00) | 96.04% (+/- 0.88) |
| 80% | 4503 | 100.00% (+/- 0.00) | 96.77% (+/- 0.96) |
| 100% | 5842 | 100.00% (+/- 0.00) | 97.95% (+/- 0.80) |

De 10% para 100% dos dados a acuracia de validacao mudou +13.32 pontos percentuais; no ultimo trecho da curva (80% -> 100%) mudou +1.18 pp. Com todos os dados, a diferenca treino - validacao e de 2.05 pp (o treino fica perto de 100% porque o Random Forest praticamente memoriza o treino; uma diferenca grande indica variancia alta/sobreajuste, uma diferenca pequena com acuracia baixa indicaria vies alto/modelo simples demais).

Imagem: `curva_aprendizado.png`.

Observacao: a curva mede o efeito de MAIS QUADROS da mesma pessoa. O efeito de mais PESSOAS so aparece na secao 5, depois da coleta com outros voluntarios.

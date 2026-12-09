# Relatorio de avaliacao - Sistema de Reconhecimento de Libras

Gerado em 08/12/2026 23:27:30

## 1. Resumo do dataset

- Total de amostras: 1973
- Letras/classes distintas: 10
- Pessoas distintas no dataset: 1 (Rafael)
- Atributos usados: 87 (42 coordenadas normalizadas + atributos geometricos + profundidade z)

### Amostras por letra

| Letra | Amostras |
|---|---|
| 0 | 152 |
| 1 | 121 |
| 2 | 200 |
| 3 | 195 |
| 4 | 207 |
| 5 | 210 |
| 6 | 220 |
| 7 | 335 |
| 8 | 144 |
| 9 | 189 |

## 2. Comparacao entre modelos (validacao cruzada 5-fold)

Mesmas metricas calculadas para todos os modelos, sobre o dataset inteiro:

| Modelo | Acuracia | F1 (macro) | MCC | Log Loss | AUC-ROC (OvR) |
|---|---|---|---|---|---|
| MLP (rede neural) | 99.59% (+/- 0.12) | 0.9956 | 0.9955 | 0.0265 | 0.9992 |
| RandomForest | 99.34% (+/- 0.30) | 0.9931 | 0.9926 | 0.0643 | 0.9995 |
| CNN 1D (pontos da mao) | 99.19% (+/- 0.44) | 0.9916 | 0.9910 | 0.0324 | 0.9996 |
| KNN (k=5) | 98.99% (+/- 0.70) | 0.9887 | 0.9887 | 0.0893 | 0.9985 |

MCC (coeficiente de correlacao de Matthews): vai de -1 a 1 (1 = acerta tudo, 0 = igual a chutar). Usa a matriz de confusao inteira, entao nao fica inflado quando uma classe tem mais amostras que as outras.

### 2.1 Comparacao entre modelos na validacao em blocos de tempo

Mesmos modelos, agora deixando de fora blocos inteiros de tempo em cada dobra (estimativa mais proxima do uso real). Media +/- desvio padrao entre as 5 dobras; a variancia e o desvio padrao ao quadrado. 'Treino' e a acuracia no proprio conjunto de treino; a diferenca treino - validacao indica sobreajuste.

| Modelo | Acuracia | Variancia (pp^2) | F1 (macro) | MCC | Log Loss | AUC-ROC | Treino | Treino - validacao |
|---|---|---|---|---|---|---|---|---|
| CNN 1D (pontos da mao) | 99.09% (+/- 0.52) | 0.27 | 0.9907 (+/- 0.0054) | 0.9898 (+/- 0.0058) | 0.0432 | 0.9995 | 99.95% | 0.86 pp |
| RandomForest | 98.99% (+/- 0.51) | 0.26 | 0.9853 (+/- 0.0134) | 0.9887 (+/- 0.0056) | 0.1098 | 0.9994 | 100.00% | 1.01 pp |
| MLP (rede neural) | 98.83% (+/- 0.38) | 0.14 | 0.9874 (+/- 0.0048) | 0.9870 (+/- 0.0042) | 0.0515 | 0.9990 | 99.94% | 1.10 pp |
| KNN (k=5) | 95.34% (+/- 3.35) | 11.22 | 0.9460 (+/- 0.0380) | 0.9494 (+/- 0.0350) | 0.5606 | 0.9917 | 99.53% | 4.19 pp |

Resultado de cada dobra: `desempenho_por_dobra_numeros.csv`.

### 2.2 Random Forest na validacao em blocos de tempo (por classe)

As amostras sao gravadas em sequencia e quadros vizinhos ficam quase identicos; na validacao aleatoria acima eles aparecem em treino e teste ao mesmo tempo, o que torna o resultado otimista. Aqui, cada dobra deixa de fora blocos inteiros de tempo (GroupKFold, 5 dobras), estimativa mais proxima do uso real (Random Forest):

- Acuracia (blocos de tempo): 98.99%
- F1 macro (blocos de tempo): 0.9893
- MCC (blocos de tempo): 0.9886

| Classe | Precisao | Recall | F1-score | Suporte |
|---|---|---|---|---|
| 0 | 0.986 | 0.954 | 0.970 | 152 |
| 1 | 1.000 | 1.000 | 1.000 | 121 |
| 2 | 1.000 | 1.000 | 1.000 | 200 |
| 3 | 1.000 | 0.995 | 0.997 | 195 |
| 4 | 0.995 | 0.995 | 0.995 | 207 |
| 5 | 0.986 | 1.000 | 0.993 | 210 |
| 6 | 0.995 | 0.995 | 0.995 | 220 |
| 7 | 0.988 | 0.991 | 0.990 | 335 |
| 8 | 0.993 | 0.965 | 0.979 | 144 |
| 9 | 0.959 | 0.989 | 0.974 | 189 |

Confusoes mais frequentes na validacao em blocos de tempo:

| Classe real | Confundida com | Quantidade |
|---|---|---|
| 0 | 9 | 7 |
| 8 | 7 | 3 |
| 9 | 0 | 2 |
| 3 | 4 | 1 |
| 4 | 5 | 1 |
| 6 | 7 | 1 |
| 7 | 5 | 1 |
| 7 | 6 | 1 |

Veja `matriz_confusao_blocos` (imagem) para o mapa completo.

## 3. Metricas por letra (modelo Random Forest, conjunto de teste holdout 20%)

Log loss no holdout: 0.0465

| Letra | Precisao | Recall | F1-score | AUC-ROC | Suporte |
|---|---|---|---|---|---|
| 0 | 0.968 | 1.000 | 0.984 | 1.000 | 30 |
| 1 | 1.000 | 1.000 | 1.000 | 1.000 | 24 |
| 2 | 1.000 | 1.000 | 1.000 | 1.000 | 40 |
| 3 | 1.000 | 0.974 | 0.987 | 1.000 | 39 |
| 4 | 0.976 | 0.976 | 0.976 | 1.000 | 42 |
| 5 | 0.955 | 1.000 | 0.977 | 1.000 | 42 |
| 6 | 1.000 | 1.000 | 1.000 | 1.000 | 44 |
| 7 | 1.000 | 1.000 | 1.000 | 1.000 | 67 |
| 8 | 1.000 | 0.966 | 0.982 | 1.000 | 29 |
| 9 | 1.000 | 0.974 | 0.987 | 1.000 | 38 |

**Piores letras (menor F1-score):**

- 4: F1 = 0.976
- 5: F1 = 0.977
- 8: F1 = 0.982
- 0: F1 = 0.984
- 9: F1 = 0.987

**Melhores letras (maior F1-score):**

- 1: F1 = 1.000
- 2: F1 = 1.000
- 7: F1 = 1.000
- 6: F1 = 1.000
- 3: F1 = 0.987

## 4. Letras mais confundidas entre si

| Letra real | Confundida com | Quantidade de vezes (no teste) |
|---|---|---|
| 3 | 4 | 1 |
| 4 | 5 | 1 |
| 8 | 5 | 1 |
| 9 | 0 | 1 |

Veja a imagem `matriz_confusao.png` para o mapa completo de confusoes.

## 5. O desempenho varia de acordo com a pessoa?

**Ainda nao e possivel responder isso com confianca**: o dataset atual tem praticamente uma unica pessoa registrada (Rafael). O orientador pediu a coleta de sinais de 3 ou 4 pessoas diferentes justamente para permitir esta analise (testar se o modelo generaliza para maos/estilos diferentes, em vez de ter decorado as caracteristicas de uma unica pessoa). Assim que houver dados de mais pessoas, basta rodar este script novamente: essa secao passa a ser preenchida automaticamente com uma validacao 'deixe uma pessoa de fora' (treina com todas as pessoas menos uma, testa na pessoa deixada de fora).

## 6. Aumentar a quantidade de dados melhora os resultados? (curva de aprendizado)

Random Forest treinado com uma fracao dos blocos de treino de cada sessao, sempre validado nos mesmos blocos deixados de fora (5 dobras, media +/- desvio padrao):

| Fracao do treino | Amostras (media) | Acuracia treino | Acuracia validacao |
|---|---|---|---|
| 10% | 197 | 100.00% (+/- 0.00) | 70.80% (+/- 7.37) |
| 20% | 389 | 100.00% (+/- 0.00) | 92.30% (+/- 3.16) |
| 35% | 586 | 100.00% (+/- 0.00) | 97.26% (+/- 1.03) |
| 50% | 789 | 100.00% (+/- 0.00) | 97.41% (+/- 1.45) |
| 65% | 992 | 100.00% (+/- 0.00) | 98.23% (+/- 0.99) |
| 80% | 1188 | 100.00% (+/- 0.00) | 98.53% (+/- 0.87) |
| 100% | 1578 | 100.00% (+/- 0.00) | 98.99% (+/- 0.51) |

De 10% para 100% dos dados a acuracia de validacao mudou +28.18 pontos percentuais; no ultimo trecho da curva (80% -> 100%) mudou +0.46 pp. Com todos os dados, a diferenca treino - validacao e de 1.01 pp (o treino fica perto de 100% porque o Random Forest praticamente memoriza o treino; uma diferenca grande indica variancia alta/sobreajuste, uma diferenca pequena com acuracia baixa indicaria vies alto/modelo simples demais).

Imagem: `curva_aprendizado_numeros.png`.

Observacao: a curva mede o efeito de MAIS QUADROS da mesma pessoa. O efeito de mais PESSOAS so aparece na secao 5, depois da coleta com outros voluntarios.

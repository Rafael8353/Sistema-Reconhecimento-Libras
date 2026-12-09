# Tradutor de Libras em tempo real

Aplicativo desktop que reconhece, pela webcam, o alfabeto manual da Língua Brasileira de Sinais (Libras) e os numerais de 0 a 9, escreve as letras na tela e as fala em voz alta. Roda localmente, sem internet, luvas ou sensores.

Trabalho de Conclusão de Curso do Curso Superior de Tecnologia em Sistemas para Internet do IFSul, Câmpus Charqueadas.

![Tela Traduzir](assets/tela_traduzir.png)

**Quer ajudar a pesquisa?** O modelo hoje foi treinado com os sinais de uma única pessoa. Contribuições de outras pessoas ajudam o sistema a reconhecer mãos e jeitos de sinalizar diferentes. Veja [Como contribuir com dados](#como-contribuir-com-dados).

## O que o sistema reconhece

| Tipo | Sinais |
| --- | --- |
| Letras estáticas | A–Z, exceto J, X e Z (23 letras) |
| Letras com movimento | J, X, Z e Ç |
| Numerais | 0 a 9 |

## Como funciona

1. A câmera captura a imagem e o **MediaPipe Hands** encontra 21 pontos da mão.
2. Os pontos são **normalizados** (o pulso vira a origem e o tamanho da mão é padronizado), então a posição e a distância da mão não importam.
3. Um classificador **Random Forest** (scikit-learn) diz qual sinal aqueles pontos formam.
4. A letra só é escrita e falada quando fica **estável** por alguns quadros, o que evita letras erradas piscando na tela.

Nenhuma imagem é salva: o sistema guarda apenas as coordenadas dos pontos da mão.

## Instalação

Funciona em **Windows, Mac** (Apple Silicon ou Intel) **e Linux**. O jeito recomendado é pelo **Miniconda**, que instala sozinho a versão certa do Python e todas as bibliotecas, sem mexer no que já existe no computador.

### 1. Instale o Miniconda e baixe o projeto

1. Instale o **Miniconda** seguindo o guia oficial do seu sistema, com imagens de cada tela: [Windows](https://www.anaconda.com/docs/getting-started/miniconda/install/windows-gui-install), [Mac](https://www.anaconda.com/docs/getting-started/miniconda/install/mac-gui-install) ou [Linux](https://www.anaconda.com/docs/getting-started/miniconda/install/linux-install). No Mac, escolha o instalador do seu processador (Apple Silicon/M1–M4 ou Intel). Pode aceitar as opções padrão.
2. Baixe o projeto: no GitHub, clique em **Code → Download ZIP** e extraia, ou, com o Git instalado:

```bash
git clone https://github.com/Rafael8353/Sistema-Reconhecimento-Libras.git
```

### 2. Abra o programa

| Sistema | Como abrir |
| --- | --- |
| **Windows** | Dê dois cliques em `iniciar.bat`, na pasta do projeto |
| **Mac** | Dê dois cliques em `iniciar.command`. Se o Mac bloquear, abra **Ajustes do Sistema → Privacidade e Segurança** e clique em **Abrir Mesmo Assim**, ou abra o Terminal, digite `bash ` e arraste o arquivo `iniciar.sh` para a janela |
| **Linux** | No terminal, dentro da pasta do projeto: `bash iniciar.sh` |

Na **primeira vez**, o arquivo cria o ambiente `libras` e instala as bibliotecas (de 5 a 10 minutos, com internet). Nas próximas, só abre o programa.

**Preferir o terminal?** Os mesmos passos, em qualquer sistema:

```bash
conda env create -f environment.yml
conda activate libras
python scripts/gui_app.py
```

### Avisos por sistema

- **Mac:** na primeira vez que ligar a câmera, o Mac pede permissão. Se o vídeo não aparecer, abra **Ajustes do Sistema → Privacidade e Segurança → Câmera**, ative o **Terminal** (ou o VS Code, se rodar por ele) e abra o programa de novo. A voz usa o comando `say` do Mac; para falar em português, instale a voz *Luciana* em **Ajustes do Sistema → Acessibilidade → Conteúdo Falado**.
- **Linux:** para ter voz, instale o espeak-ng (`sudo apt install espeak-ng`). A interface pode aparecer com fontes mais simples que no Windows e no Mac.
- **Sem Miniconda (só Windows):** com o [Python 3.11](https://www.python.org/downloads/release/python-3119/) instalado, rode `py -3.11 -m venv .venv`, depois `.venv\Scripts\python -m pip install -r requirements.txt` e abra com `.venv\Scripts\python scripts\gui_app.py`.

> No Mac e no Linux o projeto usa o MediaPipe 0.10.21, porque a versão 0.10.14, usada no Windows, não existe para Mac. Os modelos treinados são os mesmos; se o reconhecimento parecer pior nesses sistemas, treinar de novo na tela **Treinar** ajusta o modelo à versão instalada.

## Como usar

Clique em **▶ Ligar câmera**, no canto inferior esquerdo, e use as telas da barra lateral:

| Tela | Para que serve |
| --- | --- |
| **Traduzir** | Mostre um sinal para a câmera. A letra aparece em destaque e vai sendo escrita no texto. Escolha *Letras* ou *Números* no canto superior direito. Para J, X, Z e Ç, clique em *Sinal com movimento* e faça o sinal depois do aviso. Se o sistema errar, toque na letra certa em *Errou? Toque na letra certa*. |
| **Coletar** | Grava amostras novas: escreva seu nome, escolha a letra e clique em *Salvar amostra* (ou aperte a barra de espaço). |
| **Treinar** | Treina os modelos com as amostras coletadas e gera os relatórios de avaliação. |
| **Ajustes** | Câmera, resolução, confiança mínima e estabilidade do reconhecimento. |

![Tela Coletar](assets/tela_coletar.png)

![Tela Treinar](assets/tela_treinar.png)

**Dicas:** luz de frente (não de costas), fundo liso, a mão inteira dentro do vídeo e o sinal firme por meio segundo.

## Como contribuir com dados

Leva cerca de 30 minutos. Você só precisa de uma conta no GitHub e de uma webcam.

### 1. Faça um fork e instale

No topo desta página, clique em **Fork** para criar uma cópia do projeto na sua conta. Depois siga a [Instalação](#instalação) usando o endereço do **seu** fork no `git clone`.

### 2. Colete seus sinais

Abra o aplicativo, ligue a câmera e vá até a tela **Coletar**.

Não conhece ou não lembra algum sinal? Use estes vídeos de referência:

- [Alfabeto em Libras](https://www.youtube.com/watch?v=ARX0sl6apCw)
- [Números em Libras](https://www.youtube.com/watch?v=TFtme0cvf28): colete só os números **cardinais** (de 0 a 9). Os números quantitativos que aparecem no vídeo não são usados no projeto.

Depois:

1. Em **Pessoa**, escreva seu primeiro nome ou um apelido. Use sempre o mesmo nome.
2. **Letras:** para cada letra, faça o sinal e aperte a barra de espaço até juntar cerca de **100 amostras**. Enquanto aperta, mexa a mão de leve: um pouco mais perto e mais longe, um pouco girada para os lados.
3. **Números:** faça o mesmo para 0 a 9, cerca de **100 amostras** cada.
4. **Movimento (J, X, Z, Ç):** clique em *Gravar movimento*, espere o aviso *Prepare-se* e faça o sinal completo. Grave cerca de **10 vezes** cada letra.

Gravou uma amostra errada? Clique em **Desfazer última** logo em seguida.

### 3. Exporte as amostras

Ainda na tela Coletar, com o seu nome no campo Pessoa, clique em **Exportar minhas amostras**. Seus dados são copiados para a pasta `contribuicoes/<seu-nome>/`.

Pelo terminal, o equivalente é:

```bash
python scripts/contribuicoes.py exportar --pessoa "Seu Nome"
```

### 4. Envie o Pull Request

Envie **somente** a pasta `contribuicoes/` (os arquivos de `data/` e `models/` mudam na sua máquina quando você coleta ou treina, e não devem ir no PR):

```bash
git checkout -b dados-seu-nome
git add contribuicoes/
git commit -m "Dados de Seu Nome"
git push origin dados-seu-nome
```

No GitHub, abra o seu fork e clique em **Compare & pull request**.

### Privacidade

Nenhuma imagem é enviada. Os arquivos contêm só as coordenadas dos pontos da mão, a letra feita e o nome que você escreveu no campo Pessoa. Ao abrir o Pull Request, você concorda que esses dados fiquem públicos neste repositório e sejam usados na pesquisa do TCC.

## Para o mantenedor: incorporar contribuições

Depois de aceitar um Pull Request:

```bash
git pull
python scripts/contribuicoes.py importar
```

O comando junta as amostras de `contribuicoes/` aos arquivos de `data/`, com backup automático, e não duplica uma pessoa que já foi importada. Em seguida, na tela **Treinar**, clique em **Treinar** e em **Gerar relatório** para cada tipo de sinal. Com mais de uma pessoa na base, o relatório passa a mostrar também o desempenho por pessoa.

## Resultados atuais

Validação cruzada em blocos de tempo, que mantém trechos inteiros de gravação fora do treino e é mais próxima do uso real. Base atual: 9.310 amostras de uma pessoa.

| Conjunto | Amostras | Acurácia (Random Forest) |
| --- | --- | --- |
| Letras estáticas | 7.303 | 97,95% |
| Numerais | 1.973 | 98,99% |

As confusões mais comuns são entre sinais parecidos, como F e T, M e N, e U, V e R.

O relatório completo fica em [`models/relatorio_avaliacao.md`](models/relatorio_avaliacao.md). Ele traz:

- comparação entre Random Forest, KNN, MLP e uma rede neural convolucional (CNN 1D sobre os 21 pontos da mão), com acurácia, F1, MCC, log loss e AUC-ROC;
- média, desvio padrão e variância de cada modelo entre as dobras da validação, e a diferença entre a acurácia de treino e de validação;
- curva de aprendizado ([`models/curva_aprendizado.png`](models/curva_aprendizado.png)), que mostra quanto a acurácia melhora com mais dados;
- métricas por letra e matrizes de confusão.

Na validação em blocos, a CNN chegou a 98,80% nas letras, acima do Random Forest. O programa continua usando o Random Forest porque ele não exige o PyTorch, que é uma biblioteca grande, e treina em segundos.

## Estrutura do projeto

```
├── assets/                  prints usados neste README
├── contribuicoes/           amostras enviadas por colaboradores (uma pasta por pessoa)
├── data/
│   ├── dados.csv            letras estáticas
│   ├── dados_numeros.csv    numerais
│   └── dados_dinamicos.csv  letras com movimento
├── models/                  modelos treinados (.pkl), relatórios e matrizes de confusão
├── scripts/
│   ├── gui_app.py           aplicativo (interface gráfica)
│   ├── motor_reconhecimento.py  reconhecimento em tempo real
│   ├── normalizacao.py      normalização e atributos da mão
│   ├── treinamento.py       treino de letras e numerais
│   ├── treinamento_dinamico.py  treino dos sinais com movimento
│   ├── avaliacao.py         comparação de modelos e relatórios
│   ├── cnn_landmarks.py     rede convolucional usada na comparação (opcional)
│   ├── contribuicoes.py     exportar e importar contribuições de dados
│   └── ...                  módulos de apoio (coleta, voz, modos, etc.)
├── environment.yml          ambiente do Miniconda (Python 3.11 + bibliotecas)
├── requirements.txt         bibliotecas e versões
├── iniciar.bat              abre o programa no Windows
├── iniciar.command          abre o programa no Mac (dois cliques)
└── iniciar.sh               abre o programa no Mac e no Linux (terminal)
```

O arquivo `sistema_libras.db` (SQLite, com o histórico de treinos e avaliações) é criado automaticamente na primeira vez que um modelo é treinado.

<details>
<summary>Comandos de terminal (opcional)</summary>

| Comando | O que faz |
| --- | --- |
| `python scripts/treinamento.py` | Treina o modelo de letras (`--modo numeros` para os numerais) |
| `python scripts/treinamento_dinamico.py` | Treina o modelo dos sinais com movimento |
| `python scripts/avaliacao.py` | Gera o relatório de avaliação (`--modo numeros` para os numerais, `--sem-cnn` para pular a CNN) |
| `python scripts/remover_amostras.py --letra A --pessoa Nome` | Apaga amostras de uma letra, com backup |
| `python scripts/main.py` | Versão simples do tradutor, numa janela do OpenCV |

A CNN só entra no relatório se o PyTorch estiver instalado (`pip install torch`). Sem ele, o relatório é gerado normalmente com os outros três modelos.

</details>

## Autoria

Rafael da Silveira Gonçales · Orientador: Prof. Dr. Rodolfo Migon Favaretto
Instituto Federal Sul-rio-grandense (IFSul), Câmpus Charqueadas

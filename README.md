# Deep Learning na Marcação a Mercado: Uma Abordagem de Validação em Janela Deslizante para Títulos do Tesouro Direto

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras 2.15](https://img.shields.io/badge/Keras-2.15-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Unifesspa](https://img.shields.io/badge/TCC-Sistemas%20de%20Informa%C3%A7%C3%A3o%20%7C%20Unifesspa-16807A)](https://unifesspa.edu.br/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Repositório oficial contendo os algoritmos, o *pipeline* de engenharia de dados, os gráficos em alta resolução (300 DPI) e os scripts de simulação experimental desenvolvidos para o Trabalho de Conclusão de Curso (TCC) apresentado à **Faculdade de Sistemas de Informação (FSI)** da **Universidade Federal do Sul e Sudeste do Pará (Unifesspa)**.

- **Autor:** Youri Matheus Costhaisme
- **Orientador:** Prof. Dr. Adam Dreyton Ferreira dos Santos
- **Local e Ano:** Marabá – PA, 2026
- **Ativo Avaliado:** NTN-B Principal — Tesouro IPCA+ 2035 (vencimento em 15/05/2035)
- **Período Histórico:** 02/01/2020 a 28/05/2026 (**1.595 pregões contínuos**)

---

## Visão Geral da Pesquisa

Esta pesquisa investiga, desenvolve e valida um arcabouço computacional de Aprendizado Profundo (*Deep Learning*) integrado a filtros estatísticos descritivos para automatizar estratégias de **marcação a mercado** no título público **Tesouro IPCA+ 2035 (NTN-B Principal)**.

Para superar as falhas recorrentes em estudos que utilizam particionamento estático (*Hold-out*), o sistema implementa:

1. **Isolamento Estrito contra Vazamento de Dados (*Data Leakage*):** Padronização estatística via *Z-Score* ajustada exclusivamente dentro da janela ativa de treinamento (`fit_transform` no treino e `transform` no teste).
2. **Validação em Janela Deslizante (*Walk-Forward Validation*):** Execução ao longo de **55 janelas móveis** (treino de 500 pregões, *lookback* de 20 pregões e passo de teste cego de 20 pregões), totalizando **1.095 pregões fora da amostra** (jan/2022 a mai/2026), com expurgo explícito da sessão computacional (`clear_session()`) a cada iteração para mitigar a deriva de conceito (*concept drift*).
3. **Benchmarking de Paradigmas Neurais:** Confronto controlado entre redes recorrentes sequenciais (**GRU** e **LSTM**) e modelos não sequenciais baseados em autoatenção (**Transformers**).
4. **Regra do Sinal Combinado ($Q_1$ e $Q_3$):** Filtro qualitativo sobre subjanela móvel retrospectiva de 60 pregões $[t-60, t-1]$ que exige rompimento estrito dos quartis pela taxa real confirmado pela predição neural dentro de uma banda de tolerância adaptativa de **10% do Intervalo Interquartil** ($\delta_t = 0,10 \times IQR_t$).
5. **Auditoria Fiduciária (*Backtesting*):** Simulação financeira sobre o Preço Unitário (PU) real de compra com capital inicial de **R$ 10.000,00**, contrastando a gestão ativa guiada por IA frente à estratégia passiva (*Buy and Hold*).

---

## Arquitetura do Pipeline Experimental

O ecossistema computacional foi modularizado em seis etapas sequenciais com semente aleatória fixada (`seed = 42`):

1. **Ingestão e ETL (`TesouroDataFetcher`):** Unificação automatizada das planilhas históricas legadas (`.xls`) da Secretaria do Tesouro Nacional (2020–2026), filtragem da aba `NTN-B Princ 150535`, conversão cronológica estrita no padrão brasileiro (`dayfirst=True`), deduplicação de datas e preenchimento de feriados via *Forward Fill* (**1.595 pregões**).
2. **Pré-processamento e Escalonamento Dinâmico (`DataProcessor`):** Padronização *Z-Score* restrita ao conjunto de treinamento e estruturação em tensores tridimensionais `(N, 20, 1)`.
3. **Fábrica de Modelos (`ModelFactory`):**
   - **GRU:** 50 unidades recorrentes (2 portões lógicos), regularização $L_2$ ($\lambda = 0,01$), *Dropout* (30%), camada densa ReLU (25 neurônios) e saída linear.
   - **LSTM:** 50 unidades recorrentes (3 portões lógicos + Célula de Estado $C_t$), regularização $L_2$ ($\lambda = 0,01$), *Dropout* (30%), camada densa ReLU (25 neurônios) e saída linear.
   - **Transformer:** 2 blocos codificadores com *Multi-Head Self-Attention* (4 cabeças, dimensão 64), conexões residuais, *Layer Normalization*, *GlobalAveragePooling1D*, camada densa ReLU (32 neurônios), *Dropout* (30%) e saída linear.
4. **Motor *Walk-Forward* (`WalkForwardEngine`):** Re-treinamento iterativo em 55 janelas móveis (20 épocas por janela, *batch size* = 32, otimizador *Adam* com $lr = 0,001$ e função de perda MSE).
5. **Avaliador Estatístico e Sinal Combinado (`Evaluator`):** Reversão de escala, cálculo de RMSE, MAE e MAPE, e classificação dos pregões em `COMPRA EXCELENTE`, `VENDA` ou `NEUTRO / AGUARDAR`.
6. **Simulador Financeiro (`FinancialSimulator`):** Conversão dos alertas da arquitetura vencedora (GRU) em operações reais pelo Preço Unitário (PU) da NTN-B Principal 2035.

---

## Principais Resultados Empíricos

### 1. Benchmarking Arquitetural (1.095 Pregões Fora da Amostra)

| Arquitetura Avaliada | Paradigma Computacional | RMSE | MAE | MAPE (%) | Classificação |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GRU** | Recorrente Sequencial Simplificado (2 portões lógicos) | `0,000856` | `0,000636` | **1,00%** | **1º Lugar (Superior)** |
| **LSTM** | Recorrente Sequencial (3 portões + Célula $C_t$) | `0,001069` | `0,000797` | **1,25%** | **2º Lugar (Competitivo)** |
| **Transformers** | Não Sequencial (*Multi-Head Self-Attention*) | `0,009028` | `0,007711` | **11,96%** | **3º Lugar (Degradação Severa)** |

### 2. Distribuição do Sinal Combinado (Arquitetura GRU)

- **NEUTRO / AGUARDAR:** 430 pregões (`39,3%`) — proteção contra *overtrading* em lateralização.
- **COMPRA EXCELENTE:** 419 pregões (`38,3%`) — rompimentos superiores da curva de juros ($y_t > Q_{3,t}$ e $\hat{y}_t \ge Q_{3,t} - \delta_t$).
- **VENDA:** 246 pregões (`22,5%`) — compressões da curva de juros ($y_t < Q_{1,t}$ e $\hat{y}_t \le Q_{1,t} + \delta_t$).

### 3. Simulação Financeira Fiduciária (*Backtesting* — Jan/2022 a Mai/2026)

| Estratégia Operacional Simulada | Capital Inicial (R$) | Capital Final (R$) | Resultado Líquido (R$) | ROI (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Alocação Passiva (*Buy and Hold*)** | R$ 10.000,00 | R$ 13.181,77 | +R$ 3.181,77 | **+31,82%** |
| **Gestão Ativa Guiada por IA (GRU)** | R$ 10.000,00 | R$ 11.967,75 | +R$ 1.967,75 | **+19,68%** |
| **Diferencial (*Alpha* Operacional)** | – | -R$ 1.214,02 | -R$ 1.214,02 | **-12,14 p.p.** |

> **Conclusão Científica:** A estratégia ativa executou **9 ciclos operacionais completos** com **88,9% de acerto** (8 operações lucrativas e apenas 1 negativa). O diferencial de `-12,14 p.p.` frente ao *Buy and Hold* demonstra que a elevada acurácia na previsão de taxas (`MAPE = 1,00%`) é condição necessária, porém insuficiente para superar o carrego composto da renda fixa longa sem a remuneração do caixa ocioso (*cash drag*, ex.: alocação em Tesouro Selic nos intervalos neutros), a incorporação matemática da duração (*duration*)/convexidade e travas dinâmicas de proteção (*stop-loss*).

---

## Estrutura do Repositório

```text
tcc-tesouro-ipca-deep-learning/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Monografia_Marcacao_a_Mercado_WalkForward.ipynb
├── data/
│   └── raw/
│       └── NTN-B_Principal_2020.xls ... NTN-B_Principal_2026.xls
└── figures/
    ├── Figura_4_Serie_Historica_Corrigida.png
    ├── Figura_5_Walk_Forward_Corrigida.png
    ├── Figura_6_Desempenho_GRU_Atualizada.png
    ├── Figura_7_Sinais_Compra_Excelente.png
    └── Figura_8_Benchmarking_3_Arquiteturas.png
```

---

## Como Reproduzir os Experimentos

### Opção 1: Google Colab (Recomendado)

1. Faça o upload do notebook `notebooks/Monografia_Marcacao_a_Mercado_WalkForward.ipynb` no Google Colab.
2. Envie os 7 arquivos históricos oficiais (`.xls`) da pasta `data/raw/` para o diretório de trabalho (ou monte o Google Drive).
3. Execute todas as células sequencialmente (*Ambiente de execução > Executar tudo*).

### Opção 2: Execução Local

```bash
git clone [https://github.com/costhaisme/tcc-tesouro-ipca-deep-learning.git](https://github.com/costhaisme/tcc-tesouro-ipca-deep-learning.git)
cd tcc-tesouro-ipca-deep-learning
python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Monografia_Marcacao_a_Mercado_WalkForward.ipynb
```

> **Nota de Reprodutibilidade Computacional:** Embora as sementes aleatórias estejam fixadas (`seed = 42` em NumPy e TensorFlow), reexecuções do motor *Walk-Forward* em diferentes instâncias de CPU/GPU do Google Colab podem apresentar pequenas variações estocásticas de ponto flutuante (da ordem de ±0,05 p.p. no MAPE das camadas recorrentes), preservando integralmente o ranking arquitetural (`GRU < LSTM << Transformers`) e as conclusões fiduciárias da monografia.

---

## Referência dos Dados

Os microdados históricos utilizados neste repositório são públicos e disponibilizados pela Secretaria do Tesouro Nacional (STN) por meio do portal oficial do [Tesouro Direto](https://www.tesourodireto.com.br).

## Citação Acadêmica

Caso utilize este código ou metodologia em sua pesquisa, cite como:

```bibtex
@thesis{costhaisme2026deeplearning,
  author  = {Costhaisme, Youri Matheus},
  title   = {Deep Learning na Marcação a Mercado: Uma Abordagem de Validação em Janela Deslizante para Títulos do Tesouro Direto},
  school  = {Universidade Federal do Sul e Sudeste do Pará (Unifesspa)},
  year    = {2026},
  address = {Marabá, PA},
  type    = {Trabalho de Conclusão de Curso (Bacharelado em Sistemas de Informação)},
  note    = {Orientador: Prof. Dr. Adam Dreyton Ferreira dos Santos}
}
```

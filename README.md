# Deep Learning na Marcação a Mercado: Uma Abordagem de Validação em Janela Deslizante para Títulos do Tesouro Direto

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.15-orange.svg)](https://www.tensorflow.org/)
[![Unifesspa](https://img.shields.io/badge/TCC-Sistemas%20de%20Informa%C3%A7%C3%A3o%20%7C%20Unifesspa-green.svg)](https://unifesspa.edu.br/)

Repositório oficial do Trabalho de Conclusão de Curso (Bacharelado em Sistemas de Informação — **Universidade Federal do Sul e Sudeste do Pará / Unifesspa**).

* **Autor:** Youri Matheus Costhaisme
* **Orientador:** Prof. Dr. Adam Dreyton Ferreira dos Santos
* **Ativo Avaliado:** NTN-B Principal — Tesouro IPCA+ 2035 (vencimento em 15/05/2035)
* **Período Histórico:** 02/01/2020 a 28/05/2026 (**1.595 pregões contínuos**)

---

## Visão Geral do Projeto

Este estudo investiga a aplicação de arquiteturas de Aprendizado Profundo (*Deep Learning*) na previsão contínua das taxas de juros reais do Tesouro IPCA+ 2035 e na automação de sinais táticos de **marcação a mercado**. Para eliminar falhas recorrentes em validações estáticas (*Hold-out*) — como vazamento de dados (*data leakage*), viés de antecipação (*look-ahead bias*) e obsolescência diante de mudanças de regime macroeconômico (*concept drift*) —, o pipeline implementa um motor de **Validação em Janela Deslizante (*Walk-Forward Validation*)** com escalonamento *Z-Score* isolado na janela de treinamento e expurgo iterativo de sessão em memória.

As projeções numéricas são acopladas a um filtro estatístico qualitativo (**Sinal Combinado**), fundamentado em quartis históricos móveis ($Q_1$ e $Q_3$ em janela de 60 pregões) com banda de tolerância adaptativa de 10% do Intervalo Interquartil (IQR), e auditadas em um módulo de **simulação financeira fiduciária (*Backtesting*)** sobre o Preço Unitário (PU) real do título.

---

## Arquitetura do Pipeline

1. **Ingestão e ETL (`TesouroDataFetcher`):** Unificação dos arquivos anuais legados (`.xls`) da Secretaria do Tesouro Nacional (2020–2026), padronização cronológica brasileira (`dayfirst=True`), deduplicação e preenchimento de feriados via *Forward Fill* (1.595 pregões).
2. **Pré-processamento sem *Data Leakage* (`DataProcessor`):** Padronização *Z-Score* ajustada exclusivamente no bloco de treinamento ativo e estruturação em tensores 3D `(N, 20, 1)`.
3. **Fábrica de Modelos (`ModelFactory`):** Implementação comparativa de três paradigmas neurais — **GRU**, **LSTM** e **Transformers** (*Multi-Head Self-Attention*) — com regularização $L_2$ ($\lambda = 0,01$), *Dropout* de 30%, função de perda MSE e otimizador *Adam* ($lr = 0,001$).
4. **Motor *Walk-Forward* (`WalkForwardEngine`):** 55 janelas móveis (treino de 500 pregões, teste cego de 20 pregões, *lookback* de 20 pregões, 20 épocas por janela), totalizando **1.095 pregões fora da amostra** (janeiro/2022 a maio/2026).
5. **Filtro Tático (`Evaluator`):** Regra do **Sinal Combinado** sobre quartis móveis de 60 pregões ($Q_1$, $Q_3$ e $\delta_t = 0,10 \times IQR_t$).
6. **Simulador Financeiro (`FinancialSimulator`):** *Backtesting* sobre o PU de compra com capital inicial de **R$ 10.000,00**, comparando a estratégia ativa guiada por IA frente à alocação passiva (*Buy and Hold*).

---

## Resultados Consolidados

### 1. Benchmarking Arquitetural (1.095 Pregões Fora da Amostra)

| Arquitetura | Paradigma | RMSE | MAE | MAPE (%) | Classificação |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GRU** | Recorrente Sequencial (2 portões lógicos) | `0,000856` | `0,000636` | **1,00%** | **1º Lugar (Superior)** |
| **LSTM** | Recorrente Sequencial (3 portões + $C_t$) | `0,001069` | `0,000797` | **1,25%** | **2º Lugar (Competitivo)** |
| **Transformers** | Não Sequencial (*Multi-Head Self-Attention*) | `0,009028` | `0,007711` | **11,96%** | **3º Lugar (Degradação Severa)** |

### 2. Distribuição do Sinal Combinado (Arquitetura GRU)

* **NEUTRO / AGUARDAR:** 430 pregões (`39,3%`) — proteção contra *overtrading* em lateralização.
* **COMPRA EXCELENTE:** 419 pregões (`38,3%`) — rompimentos superiores da curva de juros ($y_t > Q_{3,t}$ e $\hat{y}_t \ge Q_{3,t} - \delta_t$).
* **VENDA:** 246 pregões (`22,5%`) — compressões da curva de juros ($y_t < Q_{1,t}$ e $\hat{y}_t \le Q_{1,t} + \delta_t$).

### 3. Simulação Financeira Fiduciária (*Backtesting* — Jan/2022 a Mai/2026)

| Estratégia Operacional | Capital Inicial | Capital Final | Resultado Líquido | ROI (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Alocação Passiva (*Buy and Hold*)** | R$ 10.000,00 | R$ 13.181,77 | +R$ 3.181,77 | **+31,82%** |
| **Gestão Ativa Guiada por IA (GRU)** | R$ 10.000,00 | R$ 11.967,75 | +R$ 1.967,75 | **+19,68%** |
| **Diferencial (*Alpha* Operacional)** | — | -R$ 1.214,02 | -R$ 1.214,02 | **-12,14 p.p.** |

> **Achado Fiduciário:** A gestão ativa executou **9 ciclos completos** com **88,9% de acerto** (8 operações lucrativas e 1 negativa). O diferencial de `-12,14 p.p.` frente ao *Buy and Hold* decorre do custo de oportunidade do caixa ocioso sem remuneração (*cash drag*) nos períodos fora do mercado e da exposição à *duration* sem trava de *stop-loss* durante a abertura fiscal do fim de 2024.

---

## Como Reproduzir os Experimentos

### Opção 1: Google Colab (Recomendado)
1. Faça o upload do notebook `notebooks/Monografia_Marcacao_a_Mercado_WalkForward.ipynb` no Google Colab.
2. Envie os 7 arquivos históricos `.xls` da pasta `data/raw/` para o diretório de trabalho (ou monte o Google Drive).
3. Execute todas as células sequencialmente (*Runtime > Run all*).

### Opção 2: Execução Local
```bash
git clone [https://github.com/costhaisme/tcc-tesouro-ipca-deep-learning.git](https://github.com/costhaisme/tcc-tesouro-ipca-deep-learning.git)
cd tcc-tesouro-ipca-deep-learning
python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Monografia_Marcacao_a_Mercado_WalkForward.ipynb

---

## Citação Acadêmica
@monography{costhaisme2026deeplearning,
  author  = {Youri Matheus Costhaisme},
  title   = {Deep Learning na Marcação a Mercado: Uma Abordagem de Validação em Janela Deslizante para Títulos do Tesouro Direto},
  school  = {Universidade Federal do Sul e Sudeste do Pará (Unifesspa)},
  year    = {2026},
  address = {Marabá, PA},
  note    = {Trabalho de Conclusão de Curso (Bacharelado em Sistemas de Informação). Orientador: Prof. Dr. Adam Dreyton Ferreira dos Santos}
}

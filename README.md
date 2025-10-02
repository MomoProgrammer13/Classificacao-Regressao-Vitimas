# Análise de Modelos para Triagem de Vítimas

Este projeto desenvolve e avalia um classificador e um regressor para a triagem de vítimas em cenários de desastre, como parte da Tarefa 1 de Sistemas Inteligentes.

O script `main.py` automatiza todo o processo, incluindo a geração de dados, treinamento de modelos, validação cruzada e avaliação final.

## Modelos Implementados

1.  **Classificador (CART)**: Utiliza uma Árvore de Decisão para classificar a vítima na categoria de triagem `tri` (0 a 3) com base nos seus 10 primeiros sinais vitais.
2.  **Regressor (MLP)**: Utiliza uma Rede Neural (Multi-layer Perceptron) para estimar a probabilidade de sobrevivência (`sobr`) da vítima, também com base nos sinais vitais.

---

## Fluxo de Execução Automatizado

O script `main.py` executa as seguintes etapas em sequência:

1.  **Geração de Dados**: Cria dois datasets sintéticos usando `gerar_dados_vitimas.py`:
    - `dataset/data.csv`: Para treino e validação (5000 amostras).
    - `dataset/1000v.csv`: Para teste cego (1000 amostras).
2.  **Análise do Classificador CART**:
    - Avalia 3 parametrizações distintas (`P1`, `P2`, `P3`) usando validação cruzada (k=5).
    - Mede o desempenho com **F1-Score**.
    - Imprime tabelas de resultados (por fold, médias e variâncias) para análise de viés/variância.
    - Seleciona a melhor parametrização, retreina o modelo e o avalia no dataset de teste cego.
3.  **Análise do Regressor MLP**:
    - Repete o processo para 3 arquiteturas de rede neural.
    - Mede o desempenho com **MSE Negativo**.
    - Imprime as tabelas de resultados correspondentes.
    - Seleciona, retreina e testa o melhor modelo de regressão.

---

## Como Usar

### 1. Requisitos

- Python 3.8+

### 2. Instalar Dependências

Para instalar as bibliotecas necessárias (`pandas`, `scikit-learn`, etc.), execute:

```bash
pip install -r requirements.txt
```

### 3. Executar a Análise Completa

Para rodar todo o fluxo de trabalho, basta executar o script principal:

```bash
python main.py
```

O terminal exibirá todos os resultados, tabelas e análises finais, prontos para serem utilizados no relatório da tarefa.

---

## Estrutura de Arquivos

```
.
├── dataset/
│   ├── data.csv            # Gerado para treino/validação
│   └── 1000v.csv           # Gerado para teste cego
├── T01_classif_regr_Gabriel_Fanha.pdf # Relatório da Tarefa 1
├── gerar_dados_vitimas.py  # Script para gerar dados sintéticos
├── main.py                 # Orquestrador principal da análise
├── requirements.txt        # Dependências do projeto
└── README.md               # Este documento
```

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import make_scorer, f1_score, confusion_matrix, classification_report, mean_squared_error
from gerar_dados_vitimas import gerar_dataset_vitimas # Importa a função

def run_classifier():

    print("--- Gerando Datasets Sintéticos ---")

    gerar_dataset_vitimas(
        n_vitimas=5000,
        tipo_acidente='rodoviario',
        nivel_ruido=0.05,
        seed=42,
        output_csv_path='dataset/data.csv'
    )

    gerar_dataset_vitimas(
        n_vitimas=1000,
        tipo_acidente='aereo',
        nivel_ruido=0.08,
        seed=101,
        output_csv_path='dataset/1000v.csv'
    )
    print("-" * 20)


    try:
        df = pd.read_csv('dataset/data.csv')
        df_test = pd.read_csv('dataset/1000v.csv')
        print("Datasets 'data.csv' e '1000v.csv' carregados com sucesso!\n")
    except FileNotFoundError as e:
        print(f"Erro: Arquivo não encontrado. Verifique se 'data.csv' e '1000v.csv' estão no diretório 'dataset'.")
        print(f"Detalhe: {e}")
        return

    features = ['idade', 'fc', 'fr', 'pas', 'spo2', 'temp', 'pr', 'sg', 'fx', 'queim']
    target = 'tri'

    X_train_full = df[features]
    y_train_full = df[target]
    X_test_final = df_test[features]
    y_test_final = df_test[target]


    print("--- Iniciando Análise do Classificador CART ---")

    # Três parametrizações para o Decision Tree
    params = {
        'P1': {'max_depth': 5, 'min_samples_split': 5, 'criterion': 'gini'},
        'P2': {'max_depth': 10, 'min_samples_split': 20, 'criterion': 'gini'},
        'P3': {'max_depth': None, 'min_samples_split': 50, 'criterion': 'gini'}
    }

    n_folds = 5
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    results = {}
    scoring = {'f1_macro': make_scorer(f1_score, average='macro')}

    print(f"Utilizando Validação Cruzada com k={n_folds} folds.\n")

    for name, p in params.items():
        print(f"Avaliando Parametrização {name}: {p}")
        clf = DecisionTreeClassifier(random_state=42, **p)


        cv_results = cross_validate(clf, X_train_full, y_train_full, cv=kf, scoring=scoring, return_train_score=True)
        results[name] = cv_results


        print_fold_results(name, cv_results)


    print("\n--- Comparativo das Parametrizações (Médias e Variâncias) ---")
    print_summary_results(results)


    best_param_name = max(results, key=lambda name: np.mean(results[name]['test_f1_macro']))
    best_params = params[best_param_name]
    print(f"\n--- Escolha da Melhor Parametrização ---")
    print(f"A melhor parametrização escolhida foi a '{best_param_name}': {best_params}")
    print("Justificativa: Esta parametrização obteve a maior média de F1-Score no conjunto de validação,")
    print("indicando um bom equilíbrio entre viés e variância (boa capacidade de generalização).\n")


    print("--- Teste Final com o Melhor Modelo ---")
    print(f"Retreinando o modelo com a parametrização '{best_param_name}' usando todo o dataset de treino...")

    best_clf = DecisionTreeClassifier(random_state=42, **best_params)
    best_clf.fit(X_train_full, y_train_full)

    print("Realizando predição no dataset de teste cego (1000v.csv)...")
    y_pred_final = best_clf.predict(X_test_final)


    print("\n--- Resultados do Teste Cego ---")


    print("Matriz de Confusão:")
    cm = confusion_matrix(y_test_final, y_pred_final)
    print(cm)


    print("\nRelatório de Classificação:")
    report = classification_report(y_test_final, y_pred_final)
    print(report)

    final_f1 = f1_score(y_test_final, y_pred_final, average='macro')
    print(f"F1-Score Final (Macro): {final_f1:.4f}")

def run_regressor():
    """
    Executa a análise completa do regressor MLP, incluindo validação cruzada,
    seleção de modelo e teste final.
    """
    print("\n" + "="*60)
    print("||" + " INICIANDO ANÁLISE DO REGRESSOR MLP ".center(56) + "||")
    print("="*60 + "\n")


    try:
        df = pd.read_csv('dataset/data.csv')
        df_test = pd.read_csv('dataset/1000v.csv')
    except FileNotFoundError:
        print("Erro: Datasets não encontrados. Execute a geração de dados primeiro.")
        return

    features = ['idade', 'fc', 'fr', 'pas', 'spo2', 'temp', 'pr', 'sg', 'fx', 'queim']
    target_reg = 'sobr' # Alvo para o regressor

    X_train_full = df[features]
    y_train_full_reg = df[target_reg]
    X_test_final = df_test[features]
    y_test_final_reg = df_test[target_reg]

    # --- 2. Definição das Parametrizações e Validação Cruzada ---
    print("--- Iniciando Análise do Regressor MLP ---")

    params_reg = {
        'P1': {'hidden_layer_sizes': (50,), 'max_iter': 500, 'alpha': 0.001},
        'P2': {'hidden_layer_sizes': (100, 50), 'max_iter': 500, 'alpha': 0.01},
        'P3': {'hidden_layer_sizes': (20, 20, 20), 'max_iter': 500, 'alpha': 0.1}
    }

    n_folds = 5
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    results_reg = {}

    scoring_reg = {'neg_mse': make_scorer(mean_squared_error, greater_is_better=False)}

    print(f"Utilizando Validação Cruzada com k={n_folds} folds.\n")

    for name, p in params_reg.items():
        print(f"Avaliando Parametrização {name}: {p}")
        reg = MLPRegressor(random_state=42, **p)

        cv_results = cross_validate(reg, X_train_full, y_train_full_reg, cv=kf, scoring=scoring_reg, return_train_score=True)
        results_reg[name] = cv_results

        print_fold_results_regressor(name, cv_results)


    print("\n--- Comparativo das Parametrizações (Médias e Variâncias do MSE Negativo) ---")
    print_summary_results_regressor(results_reg)



    best_param_name_reg = max(results_reg, key=lambda name: np.mean(results_reg[name]['test_neg_mse']))
    best_params_reg = params_reg[best_param_name_reg]
    print(f"\n--- Escolha da Melhor Parametrização ---")
    print(f"A melhor parametrização escolhida foi a '{best_param_name_reg}': {best_params_reg}")
    print("Justificativa: Esta parametrização obteve a maior média de MSE Negativo na validação,")
    print("indicando o menor erro de predição e um bom equilíbrio entre viés e variância.\n")


    print("--- Teste Final com o Melhor Modelo ---")
    print(f"Retreinando o modelo com a parametrização '{best_param_name_reg}' usando todo o dataset de treino...")

    best_reg = MLPRegressor(random_state=42, **best_params_reg)
    best_reg.fit(X_train_full, y_train_full_reg)

    print("Realizando predição no dataset de teste cego (1000v.csv)...")
    y_pred_final_reg = best_reg.predict(X_test_final)


    print("\n--- Resultados do Teste Cego (Regressor) ---")
    final_mse = mean_squared_error(y_test_final_reg, y_pred_final_reg)
    print(f"MSE Final: {final_mse:.4f}")
    print(f"MSE Negativo Final: {-final_mse:.4f}")


def print_fold_results(param_name, cv_results):
    """Imprime a tabela de resultados para cada fold de uma parametrização."""
    train_scores = cv_results['train_f1_macro']
    val_scores = cv_results['test_f1_macro']

    header = f"f-score {param_name:<10}" + "".join([f"Mod. K={i+1:<5}" for i in range(len(train_scores))]) + "Média      Variância"
    print(header)
    print("-" * len(header))

    train_line = f"Treino    " + "".join([f"{score:<10.4f}" for score in train_scores]) + f"{np.mean(train_scores):<10.4f} {np.var(train_scores):<10.4f}"
    val_line =   f"Validação " + "".join([f"{score:<10.4f}" for score in val_scores])   + f"{np.mean(val_scores):<10.4f}   {np.var(val_scores):<10.4f}"

    print(train_line)
    print(val_line)
    print("\n")

def print_fold_results_regressor(param_name, cv_results):
    """Imprime a tabela de resultados de MSE para cada fold de uma parametrização."""
    train_scores = cv_results['train_neg_mse']
    val_scores = cv_results['test_neg_mse']

    header = f"MSE Neg. {param_name:<8}" + "".join([f"Mod. K={i+1:<8}" for i in range(len(train_scores))]) + "Média       Variância"
    print(header)
    print("-" * len(header))

    train_line = f"Treino    " + "".join([f"{score:<11.4f}" for score in train_scores]) + f"{np.mean(train_scores):<11.4f} {np.var(train_scores):<10.4f}"
    val_line =   f"Validação " + "".join([f"{score:<11.4f}" for score in val_scores])   + f"{np.mean(val_scores):<11.4f} {np.var(val_scores):<10.4f}"

    print(train_line)
    print(val_line)
    print("\n")

def print_summary_results(results):
    """Imprime as tabelas comparativas de médias e variâncias."""
    param_names = list(results.keys())

    # Tabela de Médias
    print("--- Comparação das Médias do F1-Score ---")
    header_mean = "MÉDIA f-score " + "".join([f"{name:<10}" for name in param_names])
    print(header_mean)
    print("-" * len(header_mean))

    mean_train_line = "Treino        " + "".join([f"{np.mean(results[name]['train_f1_macro']):<10.4f}" for name in param_names])
    mean_val_line =   "Validação     " + "".join([f"{np.mean(results[name]['test_f1_macro']):<10.4f}" for name in param_names])
    print(mean_train_line)
    print(mean_val_line)

    # Tabela de Variâncias
    print("\n--- Comparação das Variâncias do F1-Score ---")
    header_var = "VAR f-score   " + "".join([f"{name:<10}" for name in param_names])
    print(header_var)
    print("-" * len(header_var))

    var_train_line = "Treino        " + "".join([f"{np.var(results[name]['train_f1_macro']):<10.4f}" for name in param_names])
    var_val_line =   "Validação     " + "".join([f"{np.var(results[name]['test_f1_macro']):<10.4f}" for name in param_names])
    print(var_train_line)
    print(var_val_line)

def print_summary_results_regressor(results):
    """Imprime as tabelas comparativas de médias e variâncias do MSE Negativo."""
    param_names = list(results.keys())


    print("--- Comparação das Médias do MSE Negativo ---")
    header_mean = "MÉDIA MSE Neg. " + "".join([f"{name:<11}" for name in param_names])
    print(header_mean)
    print("-" * len(header_mean))

    mean_train_line = "Treino         " + "".join([f"{np.mean(results[name]['train_neg_mse']):<11.4f}" for name in param_names])
    mean_val_line =   "Validação      " + "".join([f"{np.mean(results[name]['test_neg_mse']):<11.4f}" for name in param_names])
    print(mean_train_line)
    print(mean_val_line)

    # Tabela de Variâncias
    print("\n--- Comparação das Variâncias do MSE Negativo ---")
    header_var = "VAR MSE Neg.   " + "".join([f"{name:<11}" for name in param_names])
    print(header_var)
    print("-" * len(header_var))

    var_train_line = "Treino         " + "".join([f"{np.var(results[name]['train_neg_mse']):<11.4f}" for name in param_names])
    var_val_line =   "Validação      " + "".join([f"{np.var(results[name]['test_neg_mse']):<11.4f}" for name in param_names])
    print(var_train_line)
    print(var_val_line)


if __name__ == "__main__":
    run_classifier()
    run_regressor()

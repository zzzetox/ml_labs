import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
import time

warnings.filterwarnings('ignore')

# 1. Загрузка данных для варианта 21 (Smartphone-Based Recognition of Human Activities and Postural Transitions)
print("Загрузка данных для варианта 21...")
try:
    # Загрузка обучающей выборки (используем sep='\s+' вместо delim_whitespace)
    X_train = pd.read_csv('Train/X_train.txt', sep='\s+', header=None)
    y_train = pd.read_csv('Train/y_train.txt', sep='\s+', header=None).values.ravel()
    
    # Загрузка тестовой выборки
    X_test = pd.read_csv('Test/X_test.txt', sep='\s+', header=None)
    y_test = pd.read_csv('Test/y_test.txt', sep='\s+', header=None).values.ravel()
    
    print("Данные успешно загружены из папок Train/ и Test/")
except FileNotFoundError:
    # Абсолютные пути на случай запуска из другой директории
    X_train = pd.read_csv(r'C:\Users\Егор\lab4\Train\X_train.txt', sep='\s+', header=None)
    y_train = pd.read_csv(r'C:\Users\Егор\lab4\Train\y_train.txt', sep='\s+', header=None).values.ravel()
    
    X_test = pd.read_csv(r'C:\Users\Егор\lab4\Test\X_test.txt', sep='\s+', header=None)
    y_test = pd.read_csv(r'C:\Users\Егор\lab4\Test\y_test.txt', sep='\s+', header=None).values.ravel()
    print("Данные успешно загружены по абсолютному пути!")

print(f"Обучающая выборка: {X_train.shape[0]} строк, {X_train.shape[1]} признаков.")
print(f"Тестовая выборка: {X_test.shape[0]} строк, {X_test.shape[1]} признаков.")

# 2. Разделение уже выполнено авторами датасета на Train и Test, 
# дополнительных манипуляций с train_test_split не требуется.

# 3. Масштабирование признаков (StandardScaler)
print("\nМасштабирование признаков...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Обучение модели Perceptron
print("\n--- Perceptron ---")
perceptron = Perceptron(random_state=42, max_iter=1000)
perceptron.fit(X_train_scaled, y_train)
y_pred_perc = perceptron.predict(X_test_scaled)
print(f"Точность Perceptron: {accuracy_score(y_test, y_pred_perc):.4f}")

# 5. Базовая модель MLPClassifier
print("\n--- MLPClassifier (базовая) ---")
mlp = MLPClassifier(hidden_layer_sizes=(30,), max_iter=300, random_state=42)
mlp.fit(X_train_scaled, y_train)
y_pred_mlp = mlp.predict(X_test_scaled)
print(f"Точность MLPClassifier (базовая): {accuracy_score(y_test, y_pred_mlp):.4f}")

# 6. Эксперименты с гиперпараметрами MLP
print("\n--- Запуск экспериментов (перебор параметров) ---")
solvers = ['adam', 'sgd', 'lbfgs']
learning_rates = [0.001, 0.01, 0.1]
alphas = [0.001, 0.01, 0.1]

results = []
total = len(solvers) * len(learning_rates) * len(alphas)
counter = 0

for solver in solvers:
    for lr in learning_rates:
        for alpha in alphas:
            counter += 1
            start = time.time()
            
            model = MLPClassifier(
                hidden_layer_sizes=(30,),
                solver=solver,
                learning_rate_init=lr,
                alpha=alpha,
                max_iter=200,  # Ограничено для ускорения вычислений на большом датасете
                random_state=42
            )
            model.fit(X_train_scaled, y_train)
            score = model.score(X_test_scaled, y_test)
            
            results.append({
                'Оптимизатор': solver,
                'Скорость обучения': lr,
                'Регуляризация': alpha,
                'Точность': round(score, 4)
            })
            print(f"[{counter}/{total}] Оптимизатор: {solver}, lr: {lr}, alpha: {alpha} -> Точность: {score:.4f}")

# 7. Итоги экспериментов
results_df = pd.DataFrame(results)
print("\n--- Итоговая таблица результатов ---")
print(results_df.to_string(index=False))

best = results_df.loc[results_df['Точность'].idxmax()]
print(f"\nЛучшая комбинация параметров:\n{best.to_dict()}")

# 8. Построение графика
plt.figure(figsize=(10, 6))
alpha_fixed = 0.001
for solver in solvers:
    subset = results_df[(results_df['Оптимизатор'] == solver) & (results_df['Регуляризация'] == alpha_fixed)]
    if not subset.empty:
        plt.plot(subset['Скорость обучения'], subset['Точность'], marker='o', label=f'Оптимизатор: {solver}')

plt.title('Зависимость точности MLP от скорости обучения для разных оптимизаторов (alpha=0.001)')
plt.xlabel('Скорость обучения')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)
plt.show()
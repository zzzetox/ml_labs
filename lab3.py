import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Настройка отображения графиков
plt.rcParams['figure.figsize'] = (8, 5)

# ==========================================
# 0. Загрузка данных
# ==========================================
# Используем почасовые данные аренды велосипедов из файла, который лежит в папке lab3
data = pd.read_csv('hour.csv')

# Выбираем признаки и целевую переменную ('cnt' - количество аренд)
features = ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']
target = 'cnt'

X = data[features].values
y = data[target].values

print("Размер датасета:", X.shape)

# ==========================================
# 1. Собственная функция разделения выборки (без train_test_split)
# ==========================================
def custom_train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    
    test_len = int(len(X) * test_size)
    test_idx = indices[:test_len]
    train_idx = indices[test_len:]
    
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X_train, X_test, y_train, y_test = custom_train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Обучающая выборка: {X_train.shape[0]} строк")
print(f"Тестовая выборка: {X_test.shape[0]} строк")

# ==========================================
# 2. Обучение модели линейной регрессии
# ==========================================
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

# ==========================================
# 3. Проверка точности модели на тестовой выборке
# ==========================================
y_pred = lin_reg.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Линейная регрессия ---")
print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.4f}")

# ==========================================
# 4. Полиномиальная регрессия и графики
# ==========================================
degrees = [1, 2, 3]  # Степени полинома
train_r2_poly = []
test_r2_poly = []

for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    
    train_r2_poly.append(r2_score(y_train, model.predict(X_train_poly)))
    test_r2_poly.append(r2_score(y_test, model.predict(X_test_poly)))

plt.figure()
plt.plot(degrees, train_r2_poly, marker='o', label='Train R2')
plt.plot(degrees, test_r2_poly, marker='s', label='Test R2')
plt.xlabel('Степень полинома')
plt.ylabel('Точность (R2 Score)')
plt.title('Полиномиальная регрессия')
plt.legend()
plt.grid(True)
plt.show()

# ==========================================
# 5. Регуляризация (Ridge) и графики
# ==========================================
alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
train_r2_ridge = []
test_r2_ridge = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)
    
    train_r2_ridge.append(r2_score(y_train, ridge.predict(X_train)))
    test_r2_ridge.append(r2_score(y_test, ridge.predict(X_test)))

plt.figure()
plt.semilogx(alphas, train_r2_ridge, marker='o', label='Train R2')
plt.semilogx(alphas, test_r2_ridge, marker='s', label='Test R2')
plt.xlabel('Коэффициент регуляризации (alpha)')
plt.ylabel('Точность (R2 Score)')
plt.title('Ridge регуляризация')
plt.legend()
plt.grid(True)
plt.show()
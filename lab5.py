import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. Загрузка и предобработка данных (датасет wiki4HE.csv)
print("Загрузка данных для варианта 21 (wiki4HE)...")
try:
    df = pd.read_csv('wiki4HE.csv', sep=None, engine='python')
except FileNotFoundError:
    df = pd.read_csv(r'C:\Users\Егор\lab5\wiki4HE.csv', sep=None, engine='python')

# Заменяем символы '?' на NaN, так как в датасете пропуски обозначены вопросительным знаком
df.replace('?', np.nan, inplace=True)

# Преобразуем все колонки в числовой формат, заполняя пропуски медианными значениями
df = df.apply(pd.to_numeric, errors='coerce')
df.fillna(df.median(), inplace=True)

X = df.values # Матрица признаков
print(f"Данные успешно загружены! Размерность матрицы: {X.shape[0]} строк, {X.shape[1]} признаков.")

# 2. Масштабирование признаков (Scaling)
print("Масштабирование признаков (MinMaxScaler)...")
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 3. Алгоритмы кластеризации
print("Запуск алгоритмов кластеризации (KMeans, Agglomerative, DBSCAN)...")
# KMeans
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

# Agglomerative (Иерархическая кластеризация)
agglo = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels_agglo = agglo.fit_predict(X_scaled)

# DBSCAN (Плотностная кластеризация)
# Подберем параметр eps под масштаб признаков
dbscan = DBSCAN(eps=1.5, min_samples=5) 
labels_dbscan = dbscan.fit_predict(X_scaled)

# 4. Оценка качества (Silhouette Score)
print("\n--- Результаты оценки качества (Silhouette Score) ---")
print(f"KMeans Silhouette: {silhouette_score(X_scaled, labels_kmeans):.3f}")
print(f"Agglomerative Silhouette: {silhouette_score(X_scaled, labels_agglo):.3f}")

# Для DBSCAN игнорируем шум (-1)
mask = labels_dbscan != -1
if len(set(labels_dbscan[mask])) > 1:
    print(f"DBSCAN Silhouette: {silhouette_score(X_scaled[mask], labels_dbscan[mask]):.3f} (шум: {list(labels_dbscan).count(-1)} объектов)")
else:
    print("DBSCAN нашел только 1 кластер или сплошной шум, попробуйте скорректировать eps.")

# 5. Визуализация (Снижение размерности до 2D с помощью PCA)
print("\nПостроение графика...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Настраиваем фигуру
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Сравнение алгоритмов кластеризации (датасет wiki4HE)\nСнижение размерности через PCA', 
             fontsize=16, fontweight='bold')

models = [
    (labels_kmeans, 'KMeans (k=4)'),
    (labels_agglo, 'Agglomerative (k=4)'),
    (labels_dbscan, 'DBSCAN (eps=1.5)')
]

for ax, (labels, title) in zip(axes, models):
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', s=20, alpha=0.8)
    
    ax.set_xlabel('Главная компонента 1 (PCA)')
    ax.set_ylabel('Главная компонента 2 (PCA)')
    ax.set_title(title, fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)

    unique_labels = sorted(set(labels))
    if len(unique_labels) > 10:
        unique_labels = unique_labels[:10]

    handles = []
    for label in unique_labels:
        color = 'red' if label == -1 else plt.cm.viridis((label + 1) / max(1, max(unique_labels)))
        label_name = 'Шум (выбросы)' if label == -1 else f'Кластер {label}'
        handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                                  markersize=8, label=label_name))
    
    ax.legend(handles=handles, loc='upper right', fontsize=9)

plt.tight_layout()
plt.subplots_adjust(top=0.82)
plt.show()
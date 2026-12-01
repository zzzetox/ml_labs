import numpy as np, tensorflow as tf
from keras import layers, models
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

# 1. Загрузка данных и применение 3 алгоритмов кластеризации
print("Загрузка и кластеризация данных...")
states = [l.strip() for l in open('stateabbr.txt') if l.strip()]
raw = [l.strip().split(',') for l in open('plants.data', encoding='utf-8') if l.strip()]
X = np.array([np.isin(states, r[1:]).astype('float32') for r in raw])

y_kmeans = KMeans(n_clusters=10, n_init=10, random_state=42).fit_predict(X) # Алгоритм 1
y_agglo = AgglomerativeClustering(n_clusters=10).fit_predict(X)             # Алгоритм 2
y_dbscan = DBSCAN(eps=3, min_samples=5).fit_predict(X)                      # Алгоритм 3

# Выбираем K-Means
y_train = y_kmeans
X_train = X.reshape(-1, 6, 11, 1) # Превращаем вектор в картинку (66 штатов = 6*11)

# 2. Создание модели сверточной сети (CNN)
print("Создание модели...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(6, 11, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax') # 10 кластеров
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 3. Обучение модели
print("Начинаем обучение...")
model.fit(X_train, y_train, epochs=3, validation_split=0.2)

# 4. Сохранение модели в файл
model.save('my_model.h5')
print("Модель успешно сохранена в файл 'my_model.h5'!")

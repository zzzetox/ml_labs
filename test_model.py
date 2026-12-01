import numpy as np, tensorflow as tf
from sklearn.cluster import KMeans

# 1. Загрузка сохраненной модели из файла
print("Загрузка модели из файла...")
model = tf.keras.models.load_model('my_model.h5')
states = [l.strip() for l in open('stateabbr.txt') if l.strip()]

# 2. Загрузка данных для проверки
print("\nПодготовка тестовых данных...")
raw = [l.strip().split(',') for l in open('plants.data', encoding='utf-8') if l.strip()]
X_test = np.array([np.isin(states, r[1:]).astype('float32') for r in raw]).reshape(-1, 6, 11, 1)
y_test = KMeans(n_clusters=10, n_init=10, random_state=42).fit_predict(X_test.reshape(-1, 66))

# 3. Проверка точности классификатора на всех тестовых данных
print("\nПроверка точности на всей тестовой выборке:")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Точность модели: {test_acc * 100:.2f}%")

# 4. Проверка на одной конкретной картинке
print("\nПроверка на одном случайном растении:")
index = 42 # Берем 42-ю картинку из теста
image = X_test[index]
true_label = y_test[index]

# Делаем предсказание
prediction = model.predict(np.expand_dims(image, axis=0), verbose=0)
predicted_label = np.argmax(prediction)

print(f"Настоящий кластер: {true_label}")
print(f"Модель предсказала: {predicted_label}")

if true_label == predicted_label:
    print("Модель угадала!")
else:
    print("Модель ошиблась.")

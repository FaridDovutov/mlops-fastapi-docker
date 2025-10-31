import pickle
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Подготовка данных (простой пример)
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 5, 4, 5]) 

# 2. Обучение модели
model = LinearRegression()
model.fit(X, y)

# 3. Сериализация (сохранение) модели
model_filename = 'model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(model, file)

print(f"Модель сохранена в файл: {model_filename}")
print(f"Пример предсказания: {model.predict([[6]])}")


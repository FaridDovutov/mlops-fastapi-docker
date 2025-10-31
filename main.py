import pickle
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

# --- 1. Определение версии модели и загрузка ---
MODEL_VERSION = "1.0.0"

try:
    # Загрузка обученной модели
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    print("Модель успешно загружена.")
except FileNotFoundError:
    print("Ошибка: Файл 'model.pkl' не найден. Убедитесь, что вы его создали.")
    model = None # Чтобы приложение могло запуститься, но /predict будет выдавать ошибку

# --- 2. Инициализация FastAPI ---
app = FastAPI(
    title="ML Deployment Service",
    description="API для предсказаний простой линейной регрессии"
)

# --- 3. Pydantic модель для валидации входных данных ---
# Модель принимает одно числовое поле 'feature_1'
class InputData(BaseModel):
    feature_1: float

# --- 4. Эндпоинт GET /health ---
@app.get("/health", tags=["Monitoring"])
def health_check():
    """Проверка состояния сервиса."""
    return {"status": "success"}

# --- 5. Эндпоинт POST /predict ---
@app.post("/predict", tags=["Prediction"])
def predict(data: InputData):
    """
    Принимает входные данные и возвращает предсказание модели.
    
    Входные данные:
    - feature_1: Числовой признак (float).
    """
    if model is None:
        return {"error": "Модель не загружена. Проверьте 'model.pkl'."}
        
    try:
        # Преобразование Pydantic модели в numpy массив для модели
        input_data = np.array([[data.feature_1]])
        
        # Получение предсказания
        prediction = model.predict(input_data)[0]
        
        return {
            "prediction": float(prediction),
            "model_version": MODEL_VERSION
        }
    except Exception as e:
        return {"error": f"Ошибка при предсказании: {str(e)}", "model_version": MODEL_VERSION}
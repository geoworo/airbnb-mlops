# Airbnb MLOps

## Курсовой проект ML/DLOps

End-to-end проект MLOps для предсказания стоимости жилья в Airbnb с выдачей предсказаний через REST API и запуском одной командой с помощью Docker.

**Стек:** python (c библиотеками pandas, sklearn и другими), Docker (Batch, Compose, Volume), FastAPI.

### Структура проекта:

```
├── app/
│   ├── app.py              -> пайплайн и сохранение модели
│   └── api.py              -> сервис на основе FastAPI
│   └── streamlit_app.py    -> стримлит-сервис
├── feature/
│   ├── data.ipynb          -> чтение данных из S3
│   ├── training.ipynb      -> обучение модели
│   ├── pipeline.ipynb      -> обертка в пайплайн
│   ├── model.pkl           -> обученная модель в pickle формате
│   ├── mlflow.ipynb        -> логирование в mlflow
│   ├── comparison.ipynb    -> сравнение моделей
├── Dockerfile
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

### Задачи:

1. Чтение данных из хранилища S3.
2. Предобработка данных: масштабирование, one-hot-encoding, заполнение пропусков.
3. Обучение и оценка модели регрессии для предсказания цены на Airbnb в ноутбуке **feature/training.ipynb**.
4. Выбор наиболее подходящей модели на основе MAE и R2.
5. Создание пайплайна с полной обработкой и обучением выбранной модели в ноутбуке **feature/pipeline.ipynb**. 
6. Сохранение весов модели в формате pickle - файл **feature/model.pkl**.
7. Перенесение кода из ipynb файлов в py файл **app/app.py**.
8. Инкорпорация Docker для автоматического чтения данных, обучения и сохранения пайплайна модели в отдельном volume - файл **Dockerfile**.
9. Разработка сервиса на FastAPI с загрузкой пайплана из volume - **app/api.py**.
10. Подключение отдельного Dockerfile для API - **Dockerfile.api** и формулирование compose в **compose.yaml**.
11. Добавление локального логирования MLFlow в файле **feature/mlflow.ipynb**.
12. Обертка обучения функциями и тестирование функций в pytest: **tests/full_test_py**.
13. Внедрение CI с помощью github actions и workflow, автоматически запускающим тесты.
14. Разработка локального Streamlit-сервиса с анализом результатов предсказаний: **app/streamlist_app.py**.
15. Сравнение нескольких различных моделей с помощью бустрепа в **feature/comparison.ipynb**.

### Использование:

1. Добавить в корень проекта .env файл с необходимыми ACCESS_KEY, KEY_ID, S3_BUCKET, S3_KEY.
2. Запустить проект с помощью ```docker compose up --build```.
3. Отправить данные на POST /predict.

**Пример запроса:**

```

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "latitude": 51.494197,
      "longitude": -0.202216,
      "accommodates": 3,
      "bathrooms": 1.0,
      "bedrooms": 1.0,
      "beds": 2.0,
      "minimum_nights": 1.0,
      "neighbourhood_cleansed": "Kensington and Chelsea",
      "property_type": "Entire rental unit",
      "room_type": "Entire home/apt"
    }
  }'

```

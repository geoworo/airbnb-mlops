import pandas as pd
import os
import pickle
from botocore.exceptions import BotoCoreError, ClientError
from pathlib import Path
import boto3
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor

LOCAL_PATH = Path("data/train.csv")
KEY_ID = os.getenv('KEY_ID')
ACCESS_KEY = os.getenv('ACCESS_KEY')
S3_BUCKET = os.getenv('S3_BUCKET')
S3_KEY = os.getenv('S3_KEY')

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=KEY_ID,
    aws_secret_access_key=ACCESS_KEY,
    region_name="ru-central1",
)

def read_s3_csv(bucket, key):

    response = s3.get_object(Key=key, Bucket=bucket)
    return pd.read_csv(response['Body'])

def read_data(bucket, key, local_path=None):
   
   try:
      return read_s3_csv(bucket, key)
   except (BotoCoreError, ClientError, OSError) as e:
      if local_path:
         print(f'Reading data failed with {type(e).__name__}')
         print(f'Attempting local data at {local_path}')
         try:
            df = pd.read_csv(local_path)
            return df
         except FileNotFoundError as e:
            raise e 
      else:
         raise e

df = read_data(S3_BUCKET, S3_KEY, LOCAL_PATH)

X, y = df.drop(columns=['price']), df['price']

X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, random_state=42)

cats = ['neighbourhood_cleansed', 'property_type', 'room_type']
nums = ['latitude', 'longitude', 'accommodates',
       'bathrooms', 'bedrooms', 'beds', 'minimum_nights']

num_prep = Pipeline([
    ('fill', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])

cat_prep = Pipeline([
    ('fill', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

prep = ColumnTransformer([
    ('num', num_prep, nums),
    ('cat', cat_prep, cats)
], remainder='drop')

pipe = Pipeline([
    ('prepare', prep),
    ('model', GradientBoostingRegressor(random_state=42))
])

param_grid = {
    'model__loss': ['squared_error', 'absolute_error'],
    'model__n_estimators': [50, 100, 200],
    'model__learning_rate': [0.05, 0.1],
    'model__max_depth': [3, 5, 7]
}

grid = GridSearchCV(estimator=pipe, param_grid=param_grid, cv=5, scoring='neg_mean_absolute_error')

grid.fit(X_train, y_train)

def scores(y_true, y_pred):
    mse = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f'MAE = {mse:.3f}')
    print(f'R2 = {r2:.3f}')

scores(y_val, grid.best_estimator_.predict(X_val))
scores(y_test, grid.best_estimator_.predict(X_test))

os.makedirs("/app/models", exist_ok=True)
with open("/app/models/model.pkl", "wb") as file:
  pickle.dump(grid.best_estimator_, file)

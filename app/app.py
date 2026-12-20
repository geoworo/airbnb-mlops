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

S3_BUCKET = os.getenv('S3_BUCKET')
S3_KEY = os.getenv('S3_KEY')
LOCAL_PATH = Path("data/train.csv")

def read_s3_csv(bucket, key):

    KEY_ID = os.getenv('KEY_ID')
    ACCESS_KEY = os.getenv('ACCESS_KEY')

    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=KEY_ID,
        aws_secret_access_key=ACCESS_KEY,
        region_name="ru-central1",
    )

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

def scores(y_true, y_pred):
    mse = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f'MAE = {mse:.3f}')
    print(f'R2 = {r2:.3f}')

def build_pipeline():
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
            ('model', GradientBoostingRegressor(learning_rate=0.05, loss='absolute_error', max_depth=7, n_estimators=100, random_state=42))
        ])
    return pipe

def train(X, y):

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=42)

    pipe = build_pipeline()

    pipe.fit(X_train, y_train)

    scores(y_val, pipe.predict(X_val))
    scores(y_test, pipe.predict(X_test))

    return pipe

if __name__ == "__main__":
    df = read_data(S3_BUCKET, S3_KEY, LOCAL_PATH)
    X, y = df.drop(columns=['price']), df['price']
    model = train(X, y)

    os.makedirs("/app/models", exist_ok=True)
    with open("/app/models/model.pkl", "wb") as file:
      pickle.dump(model, file)

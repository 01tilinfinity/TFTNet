import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


def main():
    df = pd.read_json('data/challenger_match_infos.json')
    df = df.dropna(subset=['info'])

    df_units = df['info'].apply(
        lambda x: [p['units'] for p in x['participants']]
        if isinstance(x['participants'], list) else np.nan
    ).dropna().explode().reset_index(drop=True)

    units_list = []
    for i in range(len(df_units)):
        units_list.extend(df_units.iloc[i])

    df_units = pd.DataFrame(units_list)
    df_units = df_units[['character_id']]
    df_units = pd.get_dummies(df_units)

    df_placement = df['info'].apply(
        lambda x: [p.get('placement', np.nan) for p in x['participants']]
        if isinstance(x['participants'], list) else np.nan
    ).dropna().explode().reset_index(drop=True)

    df_units['placement'] = df_placement
    df_units = df_units.dropna()

    X = df_units.drop(columns=['placement'])
    y = df_units['placement']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBRegressor(n_estimators=5, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    print(f'Mean Squared Error: {mse}')

    feature_importances = model.feature_importances_
    indices = np.argsort(feature_importances)[-10:]


if __name__ == "__main__":
    main()

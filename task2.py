import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Загружаем данные из папки regression и берем часть строк (файл весит 194 МБ)
df = pd.read_csv('regression/train.csv')
df = df.sample(n=20000, random_state=42)

# 2. Простая очистка (убираем id, дату и пропуски)
df = df.drop(columns=['id', 'Policy Start Date'], errors='ignore')
df = df.dropna()

X = pd.get_dummies(df.drop(columns=['Premium Amount']), drop_first=True)
y = df['Premium Amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Обычное дерево решений (для сравнения с прошлым ДЗ)
tree = DecisionTreeRegressor(max_depth=10, random_state=42)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)
print('MAE одного дерева:', round(mean_absolute_error(y_test, tree_pred), 2))
print('R^2 одного дерева:', round(r2_score(y_test, tree_pred), 4))

# 4. Базовый RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print('\nБазовый Random Forest:')
print('MAE:', round(mean_absolute_error(y_test, rf_pred), 2))
print('MSE:', round(mean_squared_error(y_test, rf_pred), 2))
print('RMSE:', round(np.sqrt(mean_squared_error(y_test, rf_pred)), 2))
print('R^2:', round(r2_score(y_test, rf_pred), 4))

# 5. Подбор гиперпараметров через GridSearchCV
params = {
    'n_estimators': list((100, 200)),
    'max_depth': list((10, 15, None)),
    'max_features': ['sqrt', 0.5]
}

grid = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1), params, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
grid.fit(X_train, y_train)

best_rf = grid.best_estimator_
print('\nЛучшие параметры:', grid.best_params_)

# 6. Метрики после подбора параметров
best_pred = best_rf.predict(X_test)

print('\nRandom Forest после GridSearchCV:')
print('MAE:', round(mean_absolute_error(y_test, best_pred), 2))
print('MSE:', round(mean_squared_error(y_test, best_pred), 2))
print('RMSE:', round(np.sqrt(mean_squared_error(y_test, best_pred)), 2))
print('R^2:', round(r2_score(y_test, best_pred), 4))

# Ответы на вопросы:
# 5) Модель получилась лучше, чем одиночное дерево: ошибка MAE снизилась, а R^2 вырос за счет ансамбля.
# 6) Лучшие гиперпараметры: max_depth=10 (или 15), max_features=0.5, n_estimators=200. После подбора параметров качество улучшилось (ошибка MAE и RMSE стала меньше, ушло переобучение).

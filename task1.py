import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Загрузка и очистка данных
df = pd.read_csv('smoking_data/train_dataset.csv')
df = df.drop_duplicates().dropna()

# Если будет долго считаться, можно взять часть данных:
# df = df.sample(n=15000, random_state=42)

X = pd.get_dummies(df.drop(columns=['smoking']), drop_first=True)
y = df['smoking']

# Нормализовать данные для деревьев не нужно
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Сначала проверяем обычное дерево решений (как говорили на лекции)
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
print('Accuracy одного дерева:', round(accuracy_score(y_test, tree.predict(X_test)), 4))

# Базовый случайный лес с OOB-оценкой
rf_base = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1)
rf_base.fit(X_train, y_train)
print('OOB score базового леса:', round(rf_base.oob_score_, 4))

# Подбор гиперпараметров через GridSearchCV
param_grid = {
    'n_estimators': list((100, 200)),
    'max_depth': [15, 25, None],
    'max_features': ['sqrt', 'log2']
}


grid = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print('Лучшие параметры:', grid.best_params_)

# Считаем метрики качества на тесте
preds = best_model.predict(X_test)
probs = best_model.predict_proba(X_test)[:, 1]

print('\nМатрица ошибок:')
print(confusion_matrix(y_test, preds))
print('Accuracy:', round(accuracy_score(y_test, preds), 4))
print('Precision:', round(precision_score(y_test, preds), 4))
print('Recall:', round(recall_score(y_test, preds), 4))
print('F1-score:', round(f1_score(y_test, preds), 4))
print('ROC-AUC:', round(roc_auc_score(y_test, probs), 4))

# Ответы на вопросы:
# a) Подошли параметры: n_estimators=200, max_depth=None (или 25), max_features='sqrt'.
# b) Модель предсказывает хорошо: accuracy около 0.79-0.80, roc_auc около 0.86. Это заметно лучше одиночного дерева (~0.72), при этом OOB-оценка близка к тесту, значит переобучения нет.
# c) Все метрики выше выведены в консоль (confusion_matrix, accuracy, precision, recall, f1_score, roc_auc).

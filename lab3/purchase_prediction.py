import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import joblib

sns.set_theme(style="whitegrid")
os.makedirs("plots", exist_ok=True)

#duoemnu ikelimas
df = pd.read_excel("DATA.xlsx")
print(f"Ikelta: {df.shape[0]} eiluciu, {df.shape[1]} stulpeliai")

#pradine duomenu analize
print("\n--- Pradine informacija ---")
print(df.head())
print(f"\nDuomenu tipai:\n{df.dtypes}")
print(f"\nTrukstamos reiksmes:\n{df.isnull().sum()}")
print(f"\nDuplikatai: {df.duplicated().sum()}")
print(f"\nStatistika:\n{df.describe()}")

# satisfaction level pasiskirstymas
print(f"\nSatisfaction pasiskirstymas:\n{df['Satisfaction Level'].value_counts()}")

fig, ax = plt.subplots(figsize=(8, 5))
df['Satisfaction Level'].value_counts().plot(kind='bar', color=['#2ecc71', '#f39c12', '#e74c3c'], ax=ax)
ax.set_title('Satisfaction Level Pasiskirstymas')
ax.set_xlabel('Lygis')
ax.set_ylabel('Kiekis')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('plots/01_satisfaction_distribution.png', dpi=150)
plt.close()

# amziaus pasiskirstymas pagal satisfaction
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x='Satisfaction Level', y='Age', palette='Set2', ax=ax)
ax.set_title('Amzius pagal Satisfaction Level')
plt.tight_layout()
plt.savefig('plots/02_age_by_satisfaction.png', dpi=150)
plt.close()

# total spend pagal satisfaction
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x='Satisfaction Level', y='Total Spend', palette='Set2', ax=ax)
ax.set_title('Total Spend pagal Satisfaction Level')
plt.tight_layout()
plt.savefig('plots/03_spend_by_satisfaction.png', dpi=150)
plt.close()

# koreliaciju matrica tarp skaitiniu kintamuju
fig, ax = plt.subplots(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax, fmt='.2f')
ax.set_title('Koreliaciju Matrica')
plt.tight_layout()
plt.savefig('plots/04_correlation_matrix.png', dpi=150)
plt.close()

# membership type vs satisfaction
fig, ax = plt.subplots(figsize=(10, 5))
pd.crosstab(df['Membership Type'], df['Satisfaction Level']).plot(kind='bar', ax=ax, color=['#2ecc71', '#f39c12', '#e74c3c'])
ax.set_title('Membership Type vs Satisfaction')
ax.set_ylabel('Kiekis')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('plots/05_membership_vs_satisfaction.png', dpi=150)
plt.close()

# gender vs satisfaction
fig, ax = plt.subplots(figsize=(8, 5))
pd.crosstab(df['Gender'], df['Satisfaction Level']).plot(kind='bar', ax=ax, color=['#2ecc71', '#f39c12', '#e74c3c'])
ax.set_title('Gender vs Satisfaction')
ax.set_ylabel('Kiekis')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('plots/06_gender_vs_satisfaction.png', dpi=150)
plt.close()

#duomenu valymas
# pasalinam nan ir duplikatus
df = df.dropna()
df = df.drop_duplicates()

# pasalinam customer id - tai tik identifikatorius, ne pozymis
df = df.drop(columns=['Customer ID'])

# kategoriniai kintamieji
le_gender = LabelEncoder()
le_target = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])                # Female=0, Male=1 (binary, label encoding ok)
df['Discount Applied'] = df['Discount Applied'].astype(int)         # TRUE/FALSE i 1/0

# one-hot encoding City ir Membership Type - nes tai nominal kintamieji (nera tvarkos tarp ju)
df = pd.get_dummies(df, columns=['City', 'Membership Type'], drop_first=False)

# target kintamasis
df['Satisfaction Level'] = le_target.fit_transform(df['Satisfaction Level'])  # Neutral=0, Satisfied=1, Unsatisfied=2

print(f"\nPo valymo: {len(df)} eiluciu")
print(f"Target klases: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

X = df.drop(columns=['Satisfaction Level'])
y = df['Satisfaction Level']

# 80/20 split su duomenu aspekto islaikymu 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# normalizuojam skaitinius pozymius - kad visi butu panasaus masto, pvz age gali but 25-43 o kaina 1000-3423, tai yra blogai, reikia normalizuoti
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {X_train_scaled.shape[0]}, Test: {X_test_scaled.shape[0]}")

#modeliu mokymas
MODEL_FILES = {
    'Logistine Regresija': 'model_logistic_regression.pkl',
    'Atsitiktiniai Miskai': 'model_random_forest.pkl',
    'MLP Neuroninis Tinklas': 'model_mlp.pkl'
}
SCALER_FILE = 'scaler.pkl'

# jei modeliai jau issaugoti - uzkrauname, jei ne - mokome nuo nulio
all_models_exist = all(os.path.exists(f) for f in MODEL_FILES.values()) and os.path.exists(SCALER_FILE)

if all_models_exist:
    print("\n--- Modeliai rasti, krauname issaugotus ---")
    scaler = joblib.load(SCALER_FILE)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
else:
    print("\n--- Modeliai nerasti, mokome nuo nulio ---")

    # Modelis 1: Logistine Regresija. C - ant kiek generalizuojami duoemys.
    print("\n--- Logistine Regresija ---")
    lr_grid = GridSearchCV(
        LogisticRegression(random_state=42, max_iter=1000),
        {'C': [0.1, 1.0, 10.0]},
        cv=5, scoring='accuracy', n_jobs=-1
    )
    lr_grid.fit(X_train_scaled, y_train)
    print(f"Geriausi param.: {lr_grid.best_params_}, CV accuracy: {lr_grid.best_score_:.4f}")

    # Modelis 2: Atsitiktiniai Miskai. Daug medziu balsuoja uz atsakyma pagal skirtingus gautus pozymius.
    print("\n--- Atsitiktiniai Miskai ---")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {'n_estimators': [100, 200], 'max_depth': [10, 20, None]},
        cv=5, scoring='accuracy', n_jobs=-1
    )
    rf_grid.fit(X_train_scaled, y_train)
    print(f"Geriausi param.: {rf_grid.best_params_}, CV accuracy: {rf_grid.best_score_:.4f}")

    # Modelis 3: MLP Neuroninis Tinklas. Keliu sluoksniu neuroninis tinklas.
    print("\n--- MLP Neuroninis Tinklas ---")
    mlp_grid = GridSearchCV(
        MLPClassifier(random_state=42, early_stopping=True, max_iter=500),
        {'hidden_layer_sizes': [(64, 32), (128, 64)], 'alpha': [0.0001, 0.001]},
        cv=5, scoring='accuracy', n_jobs=-1
    )
    mlp_grid.fit(X_train_scaled, y_train)
    print(f"Geriausi param.: {mlp_grid.best_params_}, CV accuracy: {mlp_grid.best_score_:.4f}")

    models = {
        'Logistine Regresija': lr_grid.best_estimator_,
        'Atsitiktiniai Miskai': rf_grid.best_estimator_,
        'MLP Neuroninis Tinklas': mlp_grid.best_estimator_
    }

    # issaugom modelius ir scaleri kitam paleidimui
    for name, path in MODEL_FILES.items():
        joblib.dump(models[name], path)
    joblib.dump(scaler, SCALER_FILE)
    print("\nModeliai issaugoti.")

# surenkam prognozes
results = {}
for name, model in models.items():
    results[name] = {
        'pred': model.predict(X_test_scaled),
        'proba': model.predict_proba(X_test_scaled)
    }

#modeliu vertinimas. skaiciuojam metrikas kiekvienam modeliui
metrics = []
colors = ['#2980b9', '#27ae60', '#e74c3c']
class_names = list(le_target.classes_)

fig_cm, axes_cm = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, res) in enumerate(results.items()):
    pred = res['pred']
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average='weighted')
    rec = recall_score(y_test, pred, average='weighted')
    f1 = f1_score(y_test, pred, average='weighted')
    auc = roc_auc_score(y_test, res['proba'], multi_class='ovr', average='weighted')

    metrics.append({'Modelis': name, 'Accuracy': acc, 'Precision': prec,
                    'Recall': rec, 'F1': f1, 'AUC': auc})

    print(f"\n{'='*40}\n{name}\n{'='*40}")
    print(classification_report(y_test, pred, target_names=class_names))

    # confusion matrica
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_cm[idx],
                xticklabels=class_names, yticklabels=class_names)
    axes_cm[idx].set_title(f'{name}\n(Acc: {acc:.3f})')
    axes_cm[idx].set_xlabel('Prognozuotas')
    axes_cm[idx].set_ylabel('Tikrasis')

plt.tight_layout()
plt.savefig('plots/07_confusion_matrices.png', dpi=150)
plt.close()

# ROC kreives - po viena kiekvienai klasei per modeli
fig, axes_roc = plt.subplots(1, 3, figsize=(18, 5))
for idx, (name, res) in enumerate(results.items()):
    for class_idx, class_name in enumerate(class_names):
        y_binary = (y_test == class_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, res['proba'][:, class_idx])
        auc_val = roc_auc_score(y_binary, res['proba'][:, class_idx])
        axes_roc[idx].plot(fpr, tpr, linewidth=2, label=f'{class_name} (AUC={auc_val:.3f})')
    axes_roc[idx].plot([0, 1], [0, 1], 'k--')
    axes_roc[idx].set_title(f'{name}')
    axes_roc[idx].set_xlabel('False Positive Rate')
    axes_roc[idx].set_ylabel('True Positive Rate')
    axes_roc[idx].legend(loc='lower right')
plt.tight_layout()
plt.savefig('plots/08_roc_curves.png', dpi=150)
plt.close()

# metriku palyginimo diagrama
metrics_df = pd.DataFrame(metrics)
print("\n--- Suvestine ---")
print(metrics_df.to_string(index=False, float_format='%.4f'))

fig, ax = plt.subplots(figsize=(12, 6))
metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
x = np.arange(len(metric_cols))
width = 0.25
for i, (_, row) in enumerate(metrics_df.iterrows()):
    ax.bar(x + i * width, [row[c] for c in metric_cols], width, label=row['Modelis'], color=colors[i])
ax.set_xticks(x + width)
ax.set_xticklabels(metric_cols)
ax.set_ylim(0.0, 1.0)
ax.set_title('Modeliu Palyginimas')
ax.legend()
plt.tight_layout()
plt.savefig('plots/09_metrics_comparison.png', dpi=150)
plt.close()

# feature importance is atsitiktiniu misku - rodo kurie pozymiai labiausiai itakoja prognoze
rf_model = models['Atsitiktiniai Miskai']
importances = rf_model.feature_importances_
feat_names = X.columns
feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
feat_imp.plot(kind='barh', color='#2980b9', ax=ax)
ax.set_title('Pozymiu Svarba (Random Forest)')
ax.set_xlabel('Svarba')
plt.tight_layout()
plt.savefig('plots/10_feature_importance.png', dpi=150)
plt.close()

# issaugom xlsx su prognozemis
df_output = X_test.copy()
df_output['Tikrasis'] = le_target.inverse_transform(y_test)
best_name = max(results, key=lambda k: f1_score(y_test, results[k]['pred'], average='weighted'))
df_output['Prognoze'] = le_target.inverse_transform(results[best_name]['pred'])
df_output['Gender'] = le_gender.inverse_transform(df_output['Gender'])

df_output = df_output.map(lambda x: re.sub(r'[\x00-\x1f\x7f-\x9f]', '', str(x)) if isinstance(x, str) else x)
df_output.to_excel('prediction_results.xlsx', index=False)
print(f"\nRezultatai issaugoti: prediction_results.xlsx")
print(f"Vizualizacijos: plots/")

print(f"""
Geriausias modelis: {best_name}

Duomenu rinkinys biski per mazas kad atrinkti geriausia modeli nes jie visi 3 labai geri tokiem
duomenim,
tik MLP nukentejo nes MLP nera skirti maziem duomenim o atrinkti geriausia modeli bei jo hyperparameters
optimizuoti neapsimoka siem duomenim.
""")

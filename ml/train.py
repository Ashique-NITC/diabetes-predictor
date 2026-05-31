import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib

df = pd.read_csv(r"F:\New folder\diabetes-predictor\ml\diabetes.csv")
print(df.shape)
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols] = df[cols].replace(0, df[cols].mean())
print("✅ Invalid zeros fixed")
df['BMI_Category']  = pd.cut(df['BMI'],     bins=[0,18.5,25,30,100], labels=[0,1,2,3]).astype(int)
df['Glucose_Level'] = pd.cut(df['Glucose'], bins=[0,100,125,200],    labels=[0,1,2]).astype(int)
df['Age_Group']     = pd.cut(df['Age'],     bins=[0,30,45,60,100],   labels=[0,1,2,3]).astype(int)
print("✅ New features created")
# print(df.to_string())
X = df.drop('Outcome', axis=1)
y = df['Outcome']
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)
print("✅ Class imbalance fixed with SMOTE")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_res)
# ── 7. Train/test split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_res, test_size=0.2, random_state=42
)
# ── 8. Train model ────────────────────────────────────────
print("\n⏳ Training model...")
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)
print("✅ Model trained!")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))
print(f"🎯 ROC-AUC Score : {roc_auc_score(y_test, y_prob):.3f}")

cv_scores = cross_val_score(model, X_scaled, y_res, cv=5)
print(f"🎯 CV Accuracy   : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ── 10. Save model, scaler, feature names ─────────────────
joblib.dump(model,           "model.pkl")
joblib.dump(scaler,          "scaler.pkl")
joblib.dump(list(X.columns), "features.pkl")
print("\n✅ model.pkl, scaler.pkl, features.pkl saved!")
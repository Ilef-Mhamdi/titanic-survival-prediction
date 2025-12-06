"""
Titanic Survival Prediction - COMPLETE ML Pipeline
Kaggle Competition: Machine Learning from Disaster
Expected Score: ~82% 
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
sns.set_style('whitegrid')
plt.style.use('seaborn-v0_8')

print("🚀 Starting Titanic Survival Prediction Pipeline...\n")

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================
print("📊 Step 1: Loading datasets...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(f"Train shape: {train.shape} | Test shape: {test.shape}")
print(f"Missing values:\n{train.isnull().sum()}\n")

# =============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA) + VISUALIZATIONS
# =============================================================================
print("📈 Step 2: Exploratory Data Analysis...")

# Survival rate overview
print(f"Overall survival rate: {train['Survived'].mean():.2%}")

# Create EDA plots (TEMPORARY columns for visualization only)
train_eda = train.copy()  # Use copy to avoid modifying original
train_eda['AgeGroup'] = pd.cut(train_eda['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
train_eda['FareGroup'] = pd.qcut(train_eda['Fare'].fillna(train_eda['Fare'].median()), q=3, labels=['Low', 'Medium', 'High'])
train_eda['FamilySize'] = train_eda['SibSp'] + train_eda['Parch'] + 1

# Create EDA plots
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Titanic Survival EDA', fontsize=16)

# 1. Survival by Gender
sns.countplot(data=train_eda, x='Sex', hue='Survived', ax=axes[0,0])
axes[0,0].set_title('Survival by Gender')

# 2. Survival by Passenger Class
sns.countplot(data=train_eda, x='Pclass', hue='Survived', ax=axes[0,1])
axes[0,1].set_title('Survival by Class')

# 3. Survival by Age Group
sns.countplot(data=train_eda, x='AgeGroup', hue='Survived', ax=axes[0,2])
axes[0,2].set_title('Survival by Age Group')

# 4. Survival by Fare Group
sns.countplot(data=train_eda, x='FareGroup', hue='Survived', ax=axes[1,0])
axes[1,0].set_title('Survival by Fare Group')

# 5. Family size vs Survival
sns.countplot(data=train_eda, x='FamilySize', hue='Survived', ax=axes[1,1])
axes[1,1].set_title('Survival by Family Size')

# 6. Embarked vs Survival
sns.countplot(data=train_eda, x='Embarked', hue='Survived', ax=axes[1,2])
axes[1,2].set_title('Survival by Port of Embarkation')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ EDA plots saved: eda_plots.png")

# =============================================================================
# STEP 3: DATA PREPROCESSING PIPELINE (CLEAN DATA ONLY)
# =============================================================================
print("\n🔧 Step 3: Data Preprocessing...")

def preprocess_data(df, is_train=True):
    """
    Complete preprocessing pipeline - NUMBERS ONLY for models
    """
    df = df.copy()
    
    # Drop irrelevant columns
    cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop([col for col in cols_to_drop if col in df.columns], axis=1)
    
    # Handle missing values
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    if 'Embarked' in df.columns:
        df['Embarked'].fillna('S', inplace=True)
    
    # Encode categorical variables
    df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
    
    # One-hot encode Embarked
    if 'Embarked' in df.columns:
        df = pd.get_dummies(df, columns=['Embarked'], prefix='Emb')
    
    # Create engineered features (NUMBERS ONLY)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    return df

# Apply preprocessing to CLEAN original data (no EDA columns)
train_processed = preprocess_data(train, is_train=True)
test_processed = preprocess_data(test, is_train=False)

print("✅ Preprocessing complete!")
print(f"Processed train shape: {train_processed.shape}")
print(f"Processed test shape: {test_processed.shape}")
print("Sample features:", train_processed.columns.tolist())

# =============================================================================
# STEP 4: MODEL TRAINING & COMPARISON
# =============================================================================
print("\n🤖 Step 4: Training Models...")

# Prepare features and target (NUMBERS ONLY)
X = train_processed.drop('Survived', axis=1)
y = train_processed['Survived']

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale numerical features
scaler = StandardScaler()
num_cols = ['Age', 'Fare', 'FamilySize', 'SibSp', 'Parch']
# Only scale columns that exist
num_cols = [col for col in num_cols if col in X_train.columns]
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_val[num_cols] = scaler.transform(X_val[num_cols])
test_processed[num_cols] = scaler.transform(test_processed[num_cols])

# Model comparison with cross-validation
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

print("\n📊 Cross-Validation Results:")
cv_results = {}
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    cv_results[name] = cv_scores.mean()
    print(f"{name}: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

# Train final models
trained_models = {}
predictions_val = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    y_pred = model.predict(X_val)
    predictions_val[name] = y_pred
    acc = accuracy_score(y_val, y_pred)
    print(f"{name} Validation Accuracy: {acc:.3f}")

# Best model
best_model_name = max(cv_results, key=cv_results.get)
best_model = trained_models[best_model_name]
print(f"\n🏆 Best model: {best_model_name} (CV: {cv_results[best_model_name]:.3f})")

# =============================================================================
# STEP 5: VISUALIZATIONS - MODEL EVALUATION
# =============================================================================
print("\n📊 Step 5: Model Evaluation Visualizations...")

# Confusion Matrix + Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Confusion Matrix for best model
ConfusionMatrixDisplay.from_predictions(y_val, predictions_val[best_model_name], ax=axes[0])
axes[0].set_title(f'Confusion Matrix - {best_model_name}')

# Feature Importance (Random Forest)
if 'Random Forest' in trained_models:
    rf_model = trained_models['Random Forest']
    feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)
    feat_imp.tail(10).plot(kind='barh', ax=axes[1], color='skyblue')
    axes[1].set_title('Top 10 Feature Importances')
    axes[1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ Model evaluation plots saved: model_evaluation.png")

# =============================================================================
# STEP 6: KAGGLE SUBMISSION
# =============================================================================
print("\n📤 Step 6: Generating Kaggle Submission...")

# Generate predictions using best model
test_predictions = best_model.predict(test_processed)

# Create submission file
passenger_ids = pd.read_csv('test.csv')['PassengerId']
submission = pd.DataFrame({
    'PassengerId': passenger_ids,
    'Survived': test_predictions
})
submission.to_csv('submission.csv', index=False)

print("✅ submission.csv created successfully!")
print(f"Prediction distribution:\n{submission['Survived'].value_counts().sort_index()}")
print("Generated files:")
print("   ✅ eda_plots.png")
print("   ✅ model_evaluation.png") 
print("   ✅ submission.csv")
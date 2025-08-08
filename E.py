import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load data
df = pd.read_csv("emails.csv", encoding='latin-1')

# Step 2: Drop non-feature columns
X = df.drop(columns=["Email No.", "Prediction"])
y = df["Prediction"]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Define models
models = {
    "SVM": SVC(kernel='linear'),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Step 5: Train, predict, evaluate
results = {}

for name, model in models.items():
    print(f"\n🔷 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Accuracy for {name}: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    results[name] = {
        "model": model,
        "accuracy": acc,
        "conf_matrix": confusion_matrix(y_test, y_pred)
    }

    # Plot confusion matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(results[name]["conf_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Spam", "Spam"], yticklabels=["Not Spam", "Spam"])
    plt.title(f"Confusion Matrix: {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

# Step 6: Pair Plot for selected features
selected_features = ['the', 'you', 'money', 'free', 'Prediction']
missing = [col for col in selected_features if col not in df.columns]

if missing:
    print(f"\n⚠️ Skipping pair plot. These columns were missing: {missing}")
else:
    print("\n📊 Pair Plot on selected features:")
    sns.pairplot(df[selected_features], hue='Prediction', diag_kind='kde', palette='Set2')
    plt.suptitle("Pair Plot of Selected Words", y=1.02)
    plt.show()

# Step 7: Compare Model Accuracies
print("\n📈 Accuracy Comparison:")
for name, data in results.items():
    print(f"{name:<20} --> Accuracy: {data['accuracy']:.4f}")

# Optional: Plot accuracy bar chart
plt.figure(figsize=(7, 4))
sns.barplot(x=list(results.keys()), y=[data['accuracy'] for data in results.values()])
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

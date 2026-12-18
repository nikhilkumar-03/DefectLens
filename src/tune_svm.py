
import sys
sys.path.append("src")

import joblib

from compare_features import load_features
from feature_extraction import extract_lbp_features

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


if __name__ == "__main__":

    print("Loading training data...")

    X_train, y_train = load_features("train", extract_lbp_features)

    print("Training data:", X_train.shape)

    pipeline = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf")
    )

    param_grid = {
        "svc__C": [1, 10, 50, 100],
        "svc__gamma": ["scale", 0.01, 0.1, 1]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    print("\nStarting hyperparameter tuning...")
    grid_search.fit(X_train, y_train)

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print("\nBest CV Macro F1:")
    print(grid_search.best_score_)

    best_model = grid_search.best_estimator_

    joblib.dump(best_model, "models/best_lbp_svm.pkl")

    print("\nTuned model saved!")

    # Final evaluation on untouched validation data
    print("\nLoading validation data...")

    X_val, y_val = load_features("validation", extract_lbp_features)

    predictions = best_model.predict(X_val)

    print("\n===== FINAL VALIDATION RESULTS =====")
    print("Accuracy:", accuracy_score(y_val, predictions))
    print("Macro F1:", f1_score(y_val, predictions, average="macro"))

    print("\nClassification Report:")
    print(classification_report(y_val, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

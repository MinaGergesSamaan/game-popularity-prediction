import os
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE

# Classification Model imports
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, 
                              ExtraTreesClassifier, AdaBoostClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

warnings.filterwarnings("ignore")

def get_models():
    """
    GUI-Ready: Extracts model definitions so they can be fetched independently 
    by a UI dropdown or checklist without triggering training.
    """
    all_models = {}

    # --- STANDARD MODELS ---
    all_models["Logistic Regression"] = LogisticRegression(max_iter=1000)
    all_models["Random Forest"] = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    all_models["Extra Trees"] = ExtraTreesClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    all_models["Gradient Boosting"] = GradientBoostingClassifier(n_estimators=200, max_depth=5, subsample=0.8, random_state=42)
    all_models["AdaBoost"] = AdaBoostClassifier(n_estimators=200, random_state=42)
    all_models["Naive Bayes"] = GaussianNB()

    if XGBClassifier is not None:
        all_models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=42, n_jobs=-1
        )
    if LGBMClassifier is not None:
        all_models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5,
            random_state=42, n_jobs=-1, verbose=-1
        )

    # --- ONE-VS-REST MODELS (Wrapped Binary) ---
    def make_ovr(estimator):
        return OneVsRestClassifier(estimator, n_jobs=-1)

    all_models["OvR Logistic Regression"] = make_ovr(LogisticRegression(max_iter=1000))
    all_models["OvR Random Forest"] = make_ovr(RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42))
    all_models["OvR Extra Trees"] = make_ovr(ExtraTreesClassifier(n_estimators=300, max_depth=12, random_state=42))
    all_models["OvR Gradient Boosting"] = make_ovr(GradientBoostingClassifier(n_estimators=200, max_depth=5, subsample=0.8, random_state=42))
    all_models["OvR AdaBoost"] = make_ovr(AdaBoostClassifier(n_estimators=200, random_state=42))
    all_models["OvR KNN"] = make_ovr(KNeighborsClassifier(n_neighbors=5, weights='distance'))
    all_models["OvR Neural Network"] = make_ovr(MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42))
    all_models["OvR Naive Bayes"] = make_ovr(GaussianNB())

    if XGBClassifier is not None:
        ovr_xgb_base = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, 
            objective='binary:logistic', random_state=42, n_jobs=-1
        )
        all_models["OvR XGBoost"] = make_ovr(ovr_xgb_base)
        
    if LGBMClassifier is not None:
        ovr_lgbm_base = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5,
            objective='binary', random_state=42, n_jobs=-1, verbose=-1
        )
        all_models["OvR LightGBM"] = make_ovr(ovr_lgbm_base)

    return all_models


def main():
    # ==========================================
    # GUI / CONFIGURATION BLOCK
    # ==========================================
    USE_SMOTE = True          # Toggle between SMOTE (True) or Sample Weights (False)
    SAVE_MODELS = True        # Toggle writing models to disk
    GENERATE_PLOTS = True     # Toggle generating heatmaps
    # ==========================================

    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('error_analysis', exist_ok=True)

    print("Loading preprocessed datasets...")
    X_train = pd.read_csv('X_train_final.csv')
    X_test = pd.read_csv('X_test_final.csv')
    y_train = pd.read_csv('y_train_final.csv').squeeze("columns")
    y_test = pd.read_csv('y_test_final.csv').squeeze("columns")

    leaky_cols = [
        'SteamSpyOwners',
        'SteamSpyOwnersVariance',
        'PriceInitial',
        'ReleaseYear',
        'date_extraction_failure'
    ]
    X_train = X_train.drop(columns=leaky_cols, errors='ignore')
    X_test = X_test.drop(columns=leaky_cols, errors='ignore')

    print(f"Original X train Shape: {X_train.shape}")
    print(f"Original X test Shape:  {X_test.shape}")

    weights = None

    if USE_SMOTE:
        print("\n[CONFIG] Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"New X train Shape: {X_train.shape}")
    else:
        print("\n[CONFIG] Calculating sample weights for class balancing...")
        weights = compute_sample_weight(class_weight='balanced', y=y_train)

    all_models = get_models()
    results = []
    class_names = ['Low', 'Medium', 'High']

    print("\n⚔️ THE SHOWDOWN: Standard vs. OvR ⚔️\n")
    print("-" * 50)

    for name, model in all_models.items():
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        model_path = f'saved_models/{safe_name}.pkl'
        
        # 1. LOAD OR TRAIN
        if os.path.exists(model_path) and SAVE_MODELS:
            print(f"🔄 Loading {name} from disk...")
            model = joblib.load(model_path)
        else:
            print(f"Training {name}...")
            # If we didn't use SMOTE, attempt to pass weights to the model
            if weights is not None:
                try:
                    model.fit(X_train, y_train, sample_weight=weights)
                except (TypeError, ValueError):
                    print(f"   [!] {name} doesn't support sample weights. Training without them.")
                    model.fit(X_train, y_train)
            else:
                model.fit(X_train, y_train)
            
            if SAVE_MODELS:
                joblib.dump(model, model_path)
                print(f"💾 Model saved -> {model_path}")
        
        # 2. PREDICT
        y_pred = model.predict(X_test)
        
        # 3. METRICS & REPORTS
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n✅ {name} complete.")
        print(f"Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))

        # 4. CONFUSION MATRIX PLOTS
        if GENERATE_PLOTS:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
            plt.title(f'{name}\nAccuracy: {acc:.4f} | F1: {f1:.4f}')
            plt.ylabel('Actual Truth')
            plt.xlabel('Model Prediction')
            
            plot_path = f'error_analysis/{safe_name}_CM.png'
            plt.savefig(plot_path, bbox_inches='tight')
            plt.close() 
        
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1 Score (Weighted)": round(f1, 4)
        })
        print("-" * 50)

    # 5. FINAL LEADERBOARD
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="F1 Score (Weighted)", ascending=False)
    
    print("\n" + "="*70)
    print("🏆 FINAL CLASSIFICATION LEADERBOARD 🏆")
    print("="*70)
    print(results_df.to_string(index=False))

    return results_df # Returning this allows a GUI module to receive the final stats

if __name__ == "__main__":
    main()
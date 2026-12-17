# Video game popularity prediction

Machine Learning course team project at Ain Shams University (FCIS) on a dataset of Steam games.

**Stack:** Python, scikit-learn, XGBoost, LightGBM, imbalanced-learn (SMOTE), Sentence-Transformers, PCA.

## Classification (`classification/`)
Predicts popularity as Low, Medium or High.
- `helper.py`: feature engineering, including parsing system requirements and embedding the text columns.
- `prepare.py`: train/test split and preprocessing, fitted on the training split only.
- `main.py`: standard and one-vs-rest models, confusion matrices and a leaderboard.

```bash
pip install -r requirements.txt
cd classification
python prepare.py   # needs train_data.csv (course dataset, not included)
python main.py
```
`helper.py` loads the `all-MiniLM-L6-v2` model from the local cache only, so download it once first.

## Regression (`regression/`)
`main.py` compares Ridge, Lasso, SVR, Random Forest and Gradient Boosting on a log-transformed target. It was retyped from screenshots in my course portfolio. The `analysis.py` module and regression preprocessing it uses are not included, so it does not run on its own.

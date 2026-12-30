# Feature Construction and Feature Splitting on the Titanic Dataset

A hands-on Jupyter notebook that shows how to **create new features from existing columns** (feature construction) and **extract information hidden inside a column** (feature splitting), and tests whether the new features help a Logistic Regression model.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Good features often matter more than the choice of model. This notebook uses two feature engineering techniques:

- **Feature construction:** combine columns into a more useful one. `SibSp` (siblings/spouses) and `Parch` (parents/children) become one `Family_size` and then a simple `Family_type`.
- **Feature splitting:** pull a useful piece out of a text column. A passenger's `Name` (for example `Braund, Mr. Owen Harris`) contains a **title** (`Mr`) that says a lot about age, sex and status.

## Dataset

Titanic `train.csv` from Kaggle. Part 1 uses `Age`, `Pclass`, `SibSp`, `Parch` and `Survived` (714 rows after dropping missing ages). Part 2 uses the `Name` column of all 891 passengers.

## What the Notebook Covers

**Part 1: Feature construction**

1. Baseline: Logistic Regression with 20-fold cross-validation on the original features.
2. `Family_size = SibSp + Parch + 1` (the passenger plus relatives).
3. `Family_type` from a function: `0` = alone, `1` = small family (2 to 4), `2` = large family (5 or more).
4. Drop `SibSp`, `Parch` and `Family_size`, then run the same model again.

**Part 2: Feature splitting**

1. Extract the **title** from `Name` with two `str.split` steps.
2. Check how survival changes with title using `groupby('Title')`.
3. Build an `Is_Married` flag (1 if the title is `Mrs`).

## Results

| Features | Mean CV accuracy (20 folds) |
| -------- | --------------------------- |
| `Age`, `Pclass`, `SibSp`, `Parch` | 0.693 |
| `Age`, `Pclass`, `Family_type` | **0.700** |

**Survival rate by title** (selected):

| Title | Survival rate |
| ----- | ------------- |
| Mrs | 79.2% |
| Miss | 69.8% |
| Master | 57.5% |
| Dr | 42.9% |
| Mr | 15.7% |
| Rev | 0% |

The rare titles (Countess, Lady, Sir, Mlle, Mme, Ms and others) each cover only one or two passengers, so their 100% or 0% survival rates are not reliable.

## Key Takeaways

- Two columns merged into one meaningful feature gave a **small gain** (0.693 to 0.700). The improvement is only about 0.7 percentage points, so it is within normal noise. Treat it as encouraging, not conclusive.
- **Title is a strong signal:** survival ranges from about 16% (`Mr`) to 79% (`Mrs`), which shows how much information a text column can hold.
- Always check small groups before trusting their rates, and consider merging rare titles into an `Other` group.
- New features reduce the number of columns while keeping the useful information.

## Tech Stack

Python, NumPy, Pandas, Seaborn, scikit-learn

## Getting Started

```bash
git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
cd <your-repo-name>
pip install numpy pandas seaborn scikit-learn jupyter
jupyter notebook day45.ipynb
```

Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) and place it next to the notebook.

## Example

```python
# Feature construction
X['Family_size'] = X['SibSp'] + X['Parch'] + 1

# Feature splitting: title from the name
df['Title'] = df['Name'].str.extract(r', (\w+)\.', expand=False)

# Binary flag
df['Is_Married'] = (df['Title'] == 'Mrs').astype(int)
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Add `Title` (grouped into a few categories) to the model and measure the change
- Compare results with more cross-validation repeats, or on the full data with imputed ages
- Try other constructed features, such as `Fare` per person

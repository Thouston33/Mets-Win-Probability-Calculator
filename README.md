[README.md](https://github.com/user-attachments/files/25563208/README.md)
# Mets Win Probability Calculator ⚾

A machine learning model that predicts New York Mets game outcomes using real MLB data pulled from the MLB Stats API. Built with scikit-learn, the model is trained on three seasons of game data (2022–2024) and uses engineered features like rolling wOBA and starting pitcher ERA to estimate win probability.

---

## How It Works

1. **Data Collection** — Pulls game schedules, starting pitcher IDs, and opponent team IDs directly from the MLB Stats API using `statsapi` and `requests`
2. **Feature Engineering** — Computes rolling 5-game weighted On-Base Average (wOBA) for the Mets and each opponent, along with starting pitcher ERA and runs scored per 9 innings
3. **Model Training** — Trains a Random Forest classifier (with a Decision Tree baseline) on an 80/20 train-test split with StandardScaler normalization
4. **Evaluation** — Outputs a confusion matrix and full classification report including precision, recall, and F1 score

---

## Features Used

| Feature | Description |
|---|---|
| `mets_wOBA_5D` | Mets rolling 5-game wOBA |
| `opp_wOBA_5D` | Opponent rolling 5-game wOBA |
| `MetsSP_ERA` | Mets starting pitcher ERA |
| `OppSP_ERA` | Opponent starting pitcher ERA |
| `MetsSP_R9` | Mets SP runs allowed per 9 innings |
| `OppSP_R9` | Opponent SP runs allowed per 9 innings |
| `metsHome` | Whether the Mets are the home team |

---

## Tech Stack

- **Python** — pandas, requests
- **MLB Stats API** — `statsapi` wrapper + direct REST calls
- **scikit-learn** — RandomForestClassifier, DecisionTreeClassifier, StandardScaler
- **matplotlib** — Decision tree visualization

---

## Files

| File | Description |
|---|---|
| `Mets_Win_Calculator.ipynb` | Main notebook — data pipeline, feature engineering, model training |
| `mets_featDF_2022-2024` | Cached feature dataframe for 2022–2024 seasons |
| `mets_2024_winData.csv` | Raw 2024 game outcome data |
| `Iris_decisionTree.ipynb` | Exploratory decision tree notebook on Iris dataset |

---

## Setup

```bash
pip install statsapi pandas scikit-learn matplotlib requests
```

Then run `Mets_Win_Calculator.ipynb` top to bottom. Note that the data collection cells make live API calls to MLB Stats API — cached data files are included to skip this step.

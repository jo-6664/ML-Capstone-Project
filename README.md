# ML Capstone Project: Craigslist Used Cars

Predicting used car prices and price category from the Craigslist Cars & Trucks dataset, plus clustering of car segments.

## Links
- Notebook (open in Colab): https://colab.research.google.com/github/jo-6664/ML-Capstone-Project/blob/main/notebooks/Machine_Learningpro2.ipynb
- Report: project_report.pdf
- Dataset: https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data

## Project structure
- `notebooks/Machine_Learningpro2.ipynb`: full pipeline (loading, cleaning, EDA, modeling, clustering)
- `results/`: saved figures (regression.png, clusters.png)
- `data/`: not committed (vehicles.csv is about 1.1 GB). The notebook downloads it with kagglehub.
- `project_report.pdf`: final report

## How to run
1. Open the notebook in Colab with the link above.
2. Run all cells (Runtime > Run all). The dataset downloads automatically through kagglehub.

## Pipeline
1. Load 14 columns (raw shape 295,451 x 14).
2. Clean: convert price, year, odometer to numeric, drop missing values, keep price 500-100,000, year >= 1990, odometer < 500,000 (266,334 rows left).
3. EDA: distributions, outliers, correlations, price by year and manufacturer.
4. Preprocessing: 60,000-row sample, 80/20 split (48,000 train, 12,000 test), median imputation and scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns (126 features).
5. Models: Linear Regression, Random Forest, Logistic Regression, Random Forest Classifier, K-Means.

## Results
| Task | Model | Result |
|---|---|---|
| Regression | Linear Regression | RMSE 9,366, R2 0.626 |
| Regression | Random Forest | RMSE 6,218, R2 0.835 |
| Classification (price above median) | Logistic Regression | Accuracy 0.864 |
| Classification (price above median) | Random Forest | Accuracy 0.899 |
| Clustering | K-Means (k=3) | Silhouette 0.323 |

Random Forest beats the linear models on both tasks. K-Means found three segments: newer and expensive (about $42k, year 2022), mid-range (about $14.5k, year 2016) and older and cheap (about $8.5k, year 2007).

## Libraries
pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, matplotlib 3.10.0, seaborn 0.13.2

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("c:/Users/uniof/Downloads/loan_data.csv")

#inputs
X = df[['credit_lines_outstanding', 'loan_amt_outstanding', 'total_debt_outstanding', 'income', 'years_employed', 'fico_score']]
#outputs(what we want to predict)
y = df["default"]

# Split features and target into 70% train, 30% test, keeping class ratios the same
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Split loan amounts using the same stratification
loan_train, loan_test = train_test_split(
    df["loan_amt_outstanding"], test_size=0.3, random_state=42, stratify=y
)

# Standardise features (mean 0, sd 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train, transform train
X_test_scaled = scaler.transform(X_test)         # transform test using same scaling

# Train logistic regression model (1000 iterations for convergence)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# Predict probability of default (PD) for the test set
pd_test = model.predict_proba(X_test_scaled)[:, 1]

# Set Loss Given Default (LGD = 90%)
lgd = 0.90

# Calculate Expected Loss = PD × LGD × Exposure
expected_loss = pd_test * lgd * loan_test

# Build results table
results = X_test.copy()
results["PD"] = pd_test
results["Expected_Loss"] = expected_loss

print(results.head())

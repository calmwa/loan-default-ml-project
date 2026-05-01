# smaple code for final project
#vestion1.10:54AM.4/30/26


import pandas as pd

# load dataset
df = pd.read_csv("loan.csv", low_memory=False)

# sample for speed
df = df.sample(n=50000, random_state=42)

# select ONLY useful columns
columns = [
    'loan_amnt',
    'term',
    'int_rate',
    'installment',
    'annual_inc',
    'dti',
    'grade',
    'emp_length',
    'home_ownership',
    'loan_status'
]
df = df[columns]

# filter target
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]

# convert target
df['loan_status'] = df['loan_status'].map({
    'Fully Paid': 0,
    'Charged Off': 1
})

# drop missing
df = df.dropna()

# clean term
df['term'] = df['term'].str.replace(' months', '').astype(int)

# clean emp_length
df['emp_length'] = df['emp_length'].str.replace('< 1 year', '0')
df['emp_length'] = df['emp_length'].str.replace('10+', '10')
df['emp_length'] = df['emp_length'].str.replace(' years', '')
df['emp_length'] = df['emp_length'].str.replace(' year', '')


df['emp_length'] = pd.to_numeric(df['emp_length'], errors='coerce')


df = pd.get_dummies(df, drop_first=True)

#  check
print(df.shape)
print(df.head())
print(df['loan_status'].value_counts())

from sklearn.model_selection import train_test_split
#Train.Test Split
X = df.drop('loan_status', axis=1)
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape, X_test.shape)
#Scale Features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#logregression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
#randomzie
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
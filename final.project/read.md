# Loan Default Prediction using Machine Learning

## Overview
This project applies machine learning techniques to predict whether a loan will default based on financial and demographic data.

## Dataset
The dataset is derived from LendingClub loan data and contains over 2 million records. A subset of 50,000 samples was used for this project to improve computational efficiency.

## Features Used
- Loan Amount
- Term
- Interest Rate
- Installment
- Annual Income
- Debt-to-Income Ratio (DTI)
- Grade
- Employment Length
- Home Ownership

## Models Implemented
- Logistic Regression
- Random Forest

## Results
| Model                | Accuracy |
|---------------------|---------|
| Logistic Regression | ~80.30%  |
| Random Forest       | ~79.0%  |

Random Forest performed better in identifying loan defaults, while Logistic Regression achieved higher overall accuracy.

## How to Run

1. Install dependencies:
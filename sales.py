import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("sales_data2.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

df.dropna(inplace=True)

df.drop_duplicates(inplace=True)

label_encoder = LabelEncoder()

categorical_columns = ['Target_Segment', 'Platform']

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

X = df[['Advertising_Spend', 'Target_Segment', 'Platform']]

y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance")

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.show()

print("\nAdvertising Impact Analysis")

advertising_coefficient = model.coef_[0]

print(f"Advertising Spend Coefficient: {advertising_coefficient}")

if advertising_coefficient > 0:
    print("Increasing advertising spend increases sales.")
else:
    print("Increasing advertising spend decreases sales.")

print("\nFuture Sales Prediction")

future_data = pd.DataFrame({
    'Advertising_Spend': [50000],
    'Target_Segment': [1],
    'Platform': [2]
})

future_sales = model.predict(future_data)

print("Predicted Future Sales:", future_sales[0])

plt.figure(figsize=(8,6))

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()

print("\nBusiness Insights")

print("""
1. Higher advertising spend generally improves sales.
2. Different platforms contribute differently to revenue.
3. Targeted marketing helps increase conversions.
4. The company should invest more in high-performing platforms.
5. Customer segmentation improves marketing efficiency.
""")

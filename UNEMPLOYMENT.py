import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')

file_path = r"C:\Users\vijit\Downloads\Unemployment_Rate.csv"

df = pd.read_csv("Unemployment_Rate.csv")

print(df.head())

print(df.info())

print(df.isnull().sum())

df = df.drop_duplicates()

if 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])

numeric_cols = df.select_dtypes(include=np.number).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

print(df.head())
print(df.describe())
print(df.columns)
plt.figure(figsize=(10,6))
sns.histplot(df['Estimated Unemployment Rate (%)'], bins=20, kde=True)
plt.title('Distribution of Unemployment Rate')
plt.xlabel('Unemployment Rate')
plt.ylabel('Frequency')
plt.show()
plt.figure(figsize=(14,6))

trend = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean()

plt.plot(trend.index, trend.values, marker='o')
plt.title('Average Unemployment Rate Over Time')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.show()

if 'Date' in df.columns:
    df['Year'] = df['Date'].dt.year

pre_covid = df[df['Year'] < 2020]
covid_period = df[df['Year'] >= 2020]

pre_avg = pre_covid['Estimated Unemployment Rate (%)'].mean()
covid_avg = covid_period['Estimated Unemployment Rate (%)'].mean()

print('Average Unemployment Rate Before COVID-19:', round(pre_avg, 2))
print('Average Unemployment Rate During COVID-19:', round(covid_avg, 2))
plt.figure(figsize=(10,6))

sns.boxplot(x='Year', y='Estimated Unemployment Rate', data=df)
plt.title('Year-wise Unemployment Rate Comparison')
plt.xticks(rotation=45)
plt.show()
state_avg = df.groupby('Region')['Estimated Unemployment Rate'].mean().sort_values(ascending=False)

plt.figure(figsize=(12,8))
state_avg.head(10).plot(kind='bar')
plt.title('Top 10 Regions with Highest Unemployment')
plt.xlabel('Region')
plt.ylabel('Average Unemployment Rate')
plt.show()

if 'Date' in df.columns:
    df['Month'] = df['Date'].dt.month

monthly_avg = df.groupby('Month')['Estimated Unemployment Rate'].mean()

plt.figure(figsize=(10,6))
monthly_avg.plot(marker='o')
plt.title('Monthly Average Unemployment Trend')
plt.xlabel('Month')
plt.ylabel('Average Unemployment Rate')
plt.show()
plt.figure(figsize=(8,6))

corr = df.select_dtypes(include=np.number).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()


import pandas as pd

df = pd.read_csv('adult_innovative.csv')

print('DataFrame Head:')
print(df.head())

print('\nDataFrame Info:')
df.info()

print('\nDataFrame Description:')
print(df.describe(include='all'))

print('\nTarget variable distribution (income):')
print(df['income'].value_counts())


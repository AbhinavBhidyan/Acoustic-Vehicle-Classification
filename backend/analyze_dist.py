import pandas as pd
df = pd.read_csv('data/processed/metadata.csv')
print('Class distribution:')
print(df['class'].value_counts())
print('\nTotal samples:', len(df))
print('\nImbalance ratios vs Car:')
counts = df['class'].value_counts()
car_count = counts['car']
for cls, cnt in counts.items():
    print('  {}: {} ({:.1f}% of car)'.format(cls, cnt, cnt/car_count*100))

from src.data import load_raw

train, eval_df, sample = load_raw()
print('OK')
print('train:', train.shape)
print('eval :', eval_df.shape)
print('sample:', sample.shape)
print()
print('Clases:')
print(train['label'].value_counts())

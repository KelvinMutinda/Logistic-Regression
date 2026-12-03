import utils.http_session
import utils.transport
import utils.session
import opendatasets as od
import os
import pandas as pd
import plotly.express as px
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
#%matplotlib inline
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.impute import SimpleImputer



#od.version()
dataset_url='https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package'
od.download(dataset_url)

data_dir='./weather-dataset-rattle-package'
os.listdir(data_dir)

train_csv=data_dir +'/weatherAUS.csv'

raw_df=pd.read_csv(train_csv)
raw_df.dropna(subset=['RainToday','RainTomorrow'],inplace=True)


#Exploratory Data Analysis  and Visualization

sns.set_style('darkgrid')
matplotlib.rcParams['font.size']=14
matplotlib.rcParams['figure.figsize']=(10,6)
matplotlib.rcParams['figure.facecolor']='#00000000'

"""
fig1=px.histogram(raw_df,x='Location',title='Location vs Rainy Days',color='RainToday')
fig1.show()
fig=px.histogram(raw_df,
             x='Temp3pm',
             title='Temperature at 3pm vs Rain Tomorrow',
             color='RainTomorrow')

fig.show()

fig4=px.scatter(raw_df.sample(2000), x='MinTemp',y='MaxTemp',color='RainToday')
fig4.show()
"""

#Creating Training DataFrames 
train_val_df,test_df=train_test_split(raw_df,test_size=0.2,random_state=42)
train_df,val_df=train_test_split(train_val_df,test_size=0.25,random_state=42)

#Validating Date data
year=pd.to_datetime(raw_df.Date).dt.year

train_df=raw_df[year<2015]
val_df=raw_df[year==2015]
test_df=raw_df[year>2015]

"""print('train_df.shape :', train_df.shape)
print('val_df.shape :', val_df.shape)
print('test_df.shape :', test_df.shape)
"""

# 1. Define inputs and target (Remove Target from inputs!)
input_cols = list(train_df.columns)
target_col = 'RainTomorrow'

# Drop the target and the Date column (models don't like raw dates)
input_cols.remove(target_col)
if 'Date' in input_cols:
    input_cols.remove('Date')

train_inputs = train_df[input_cols].copy()
train_target = train_df[target_col].copy()


numeric_cols = train_inputs.select_dtypes(include=np.number).columns.tolist()
categorical_cols = train_inputs.select_dtypes(include='object').columns.tolist()

# 3. Impute NUMERIC data (fill with mean)
num_imputer = SimpleImputer(strategy='mean')
train_inputs[numeric_cols] = num_imputer.fit_transform(train_inputs[numeric_cols])


cat_imputer = SimpleImputer(strategy='most_frequent')
train_inputs[categorical_cols] = cat_imputer.fit_transform(train_inputs[categorical_cols])

# Check if all missing values are gone (Should print 0)
print("Total missing values remaining:", train_inputs.isna().sum().sum())

#OneHotEncoder

from sklearn.preprocessing import OneHotEncoder

# --- 1. PREPARE TRAINING DATA ---
# Fit AND transform ONLY on training data
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_train = encoder.fit_transform(train_inputs[categorical_cols])
encoded_col_names = encoder.get_feature_names_out(categorical_cols)

# Create DataFrame and drop old text columns
train_encoded_df = pd.DataFrame(encoded_train, columns=encoded_col_names, index=train_inputs.index)
train_inputs = pd.concat([train_inputs.drop(columns=categorical_cols), train_encoded_df], axis=1)

# Convert Train Target to 1/0
train_target = (train_target == 'Yes').astype(int)


# --- 2. PREPARE VALIDATION DATA ---
# First, create the val_inputs and val_target
val_inputs = val_df[input_cols].copy()
val_target = val_df[target_col].copy()

# Impute missing values (ONLY TRANSFORM, DO NOT FIT)
val_inputs[numeric_cols] = num_imputer.transform(val_inputs[numeric_cols])
val_inputs[categorical_cols] = cat_imputer.transform(val_inputs[categorical_cols])

# Encode categorical data (ONLY TRANSFORM)
encoded_val = encoder.transform(val_inputs[categorical_cols])
val_encoded_df = pd.DataFrame(encoded_val, columns=encoded_col_names, index=val_inputs.index)
val_inputs = pd.concat([val_inputs.drop(columns=categorical_cols), val_encoded_df], axis=1)

# Convert Val Target to 1/0
val_target = (val_target == 'Yes').astype(int)


# --- 3. PREPARE TEST DATA ---
# First, create the test_inputs and test_target
test_inputs = test_df[input_cols].copy()
test_target = test_df[target_col].copy()

# Impute missing values (ONLY TRANSFORM, DO NOT FIT)
test_inputs[numeric_cols] = num_imputer.transform(test_inputs[numeric_cols])
test_inputs[categorical_cols] = cat_imputer.transform(test_inputs[categorical_cols])

# Encode categorical data (ONLY TRANSFORM)
encoded_test = encoder.transform(test_inputs[categorical_cols])
test_encoded_df = pd.DataFrame(encoded_test, columns=encoded_col_names, index=test_inputs.index)
test_inputs = pd.concat([test_inputs.drop(columns=categorical_cols), test_encoded_df], axis=1)

# Convert Test Target to 1/0
test_target = (test_target == 'Yes').astype(int)

print("All datasets prepared successfully!")
print("Train shape:", train_inputs.shape)
print("Val shape:", val_inputs.shape)
print("Test shape:", test_inputs.shape)

from sklearn.linear_model import LogisticRegression

#Train the model
model=LogisticRegression(solver='liblinear',max_iter=1000)
model.fit(train_inputs,train_target)


from sklearn.metrics import accuracy_score

# Make predictions on the validation data
val_predictions = model.predict(val_inputs)

# Calculate the accuracy
accuracy = accuracy_score(val_target, val_predictions)

print(f"Validation Accuracy: {accuracy * 100:.2f}%")
from sklearn.metrics import classification_report, confusion_matrix

print("\n--- FINAL TEST SET EVALUATION ---")
# 1. Make predictions on the Test data (the ultimate unseen data)
test_predictions = model.predict(test_inputs)

# 2. Calculate Test Accuracy
test_accuracy = accuracy_score(test_target, test_predictions)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 3. Print the Classification Report
print("\nClassification Report:")
print(classification_report(test_target, test_predictions))
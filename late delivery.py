import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
print("libraries importetd successfully")
df=pd.read_csv("DataCoSupplyChainDataset.csv",encoding="latin1")
print("data impotrtd successfully")
print(df.head())
print(df.info())
print(df.describe())
print(df.shape)
print(df['Late_delivery_risk'].value_counts())

# Visualize target distribution

sns.countplot(x='Late_delivery_risk', data=df)

plt.title("Late Delivery Risk Distribution")
plt.xlabel("Late Delivery Risk")
plt.ylabel("Number of Orders")

plt.show()
print("Missing values in each column:")
print(df.isnull().sum())
df = df.drop(columns=['Product Description'])

print("Product Description column removed")
print(df.shape)
print("Duplicate records:")
print(df.duplicated().sum())
print("Data types of columns:")
print(df.dtypes)
df['order date (DateOrders)'] = pd.to_datetime(
    df['order date (DateOrders)']
)

df['shipping date (DateOrders)'] = pd.to_datetime(
    df['shipping date (DateOrders)']
)

print(df[['order date (DateOrders)',
          'shipping date (DateOrders)']].dtypes)
df['Shipping_Duration'] = (
    df['shipping date (DateOrders)'] -
    df['order date (DateOrders)']
).dt.days

print(df['Shipping_Duration'].describe())
sns.histplot(df['Shipping_Duration'], bins=7, kde=True)

plt.title("Distribution of Shipping Duration")
plt.xlabel("Shipping Duration (Days)")
plt.ylabel("Number of Orders")

plt.show()
plt.figure(figsize=(9, 5))

sns.countplot(
    x='Shipping Mode',
    hue='Late_delivery_risk',
    data=df
)

plt.title("Late Delivery Risk by Shipping Mode")
plt.xlabel("Shipping Mode")
plt.ylabel("Number of Records")
plt.xticks(rotation=20)

plt.show()
risk_percentage = pd.crosstab(
    df['Shipping Mode'],
    df['Late_delivery_risk'],
    normalize='index'
) * 100

print(risk_percentage)
sns.boxplot(
    x='Late_delivery_risk',
    y='Days for shipment (scheduled)',
    data=df
)

plt.title("Scheduled Shipping Days vs Late Delivery Risk")
plt.xlabel("Late Delivery Risk")
plt.ylabel("Scheduled Shipping Days")

plt.show()
plt.figure(figsize=(12, 6))

sns.countplot(
    x='Order Region',
    hue='Late_delivery_risk',
    data=df
)

plt.title("Late Delivery Risk by Order Region")
plt.xlabel("Order Region")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)

plt.show()
region_risk = pd.crosstab(
    df['Order Region'],
    df['Late_delivery_risk'],
    normalize='index'
) * 100

print(region_risk.round(2))
numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    cmap='coolwarm',
    annot=False
)

plt.title("Correlation Heatmap")
plt.show()
target_corr = correlation['Late_delivery_risk'].sort_values(
    ascending=False
)

print(target_corr)
leakage_columns = [
    'Days for shipping (real)',
    'Delivery Status',
    'shipping date (DateOrders)',
    'Shipping_Duration',
    'Order Status'
]

print(df[leakage_columns].head())
remove_columns = [
    'Days for shipping (real)',
    'Delivery Status',
    'shipping date (DateOrders)',
    'Shipping_Duration',
    'Order Status'
]

df = df.drop(columns=remove_columns)

print("Leakage columns removed")
print(df.shape)
print("Updated dataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
df = df.drop(columns=['Order Zipcode'])

print("Order Zipcode removed successfully")
print(df.shape)
df['Customer Lname'] = df['Customer Lname'].fillna('Unknown')

print(df['Customer Lname'].isnull().sum())
median_zipcode = df['Customer Zipcode'].median()

df['Customer Zipcode'] = df['Customer Zipcode'].fillna(median_zipcode)

print(df['Customer Zipcode'].isnull().sum())
print("Remaining missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
df['Order_Month'] = df['order date (DateOrders)'].dt.month

df['Order_Day'] = df['order date (DateOrders)'].dt.day

df['Order_Year'] = df['order date (DateOrders)'].dt.year

print(df[['Order_Month', 'Order_Day', 'Order_Year']].head())
df['Order_DayOfWeek'] = df['order date (DateOrders)'].dt.dayofweek

df['Order_Hour'] = df['order date (DateOrders)'].dt.hour

df['Is_Weekend'] = df['Order_DayOfWeek'].apply(
    lambda x: 1 if x >= 5 else 0
)

print(df[['Order_DayOfWeek', 'Order_Hour', 'Is_Weekend']].head())
drop_columns = [
    'Customer Email',
    'Customer Fname',
    'Customer Lname',
    'Customer Password',
    'Customer Street',
    'Customer Id',
    'Order Customer Id',
    'Order Id',
    'Order Item Id',
    'Product Image',
    'order date (DateOrders)',
    'Customer Zipcode'
]

df = df.drop(columns=drop_columns)

print("Unnecessary columns removed")
print(df.shape)
X = df.drop(columns=['Late_delivery_risk'])
y = df['Late_delivery_risk']

print("Input shape:", X.shape)
print("Target shape:", y.shape)
print('order date (DateOrders)' in df.columns)
original_df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")

order_date_for_split = pd.to_datetime(
    original_df['order date (DateOrders)']
)
print(order_date_for_split.head())
print(order_date_for_split.shape)
df = df.sort_values(by='Order_Month').reset_index(drop=True)
df = df.iloc[order_date_for_split.sort_values().index].reset_index(drop=True)
order_date_for_split = order_date_for_split.sort_values().reset_index(drop=True)
X = df.drop(columns=['Late_delivery_risk'])
y = df['Late_delivery_risk']

print("Input shape:", X.shape)
print("Target shape:", y.shape)
total = len(X)

train_end = int(total * 0.70)
val_end = int(total * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
# Identify numerical and categorical columns

numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

print("Numerical columns:", len(numeric_features))
print("Categorical columns:", len(categorical_features))

print("Categorical features:")
print(categorical_features)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', min_frequency=0.01))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created successfully")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Create Logistic Regression model

lr_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))
])

# Train model
lr_model.fit(X_train, y_train)

# Validation prediction
y_pred = lr_model.predict(X_val)

# Evaluate model
print("Logistic Regression Results")
print("Accuracy:", accuracy_score(y_val, y_pred))
print(classification_report(y_val, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))
from sklearn.ensemble import RandomForestClassifier
rf_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_val)

print("Random Forest Results")
print("Accuracy:", accuracy_score(y_val, rf_pred))
print(classification_report(y_val, rf_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_val, rf_pred))
# Get prediction probabilities
rf_prob = rf_model.predict_proba(X_val)[:, 1]

# Change classification threshold
rf_pred_new = (rf_prob >= 0.40).astype(int)

print("Random Forest with 0.40 threshold")
print("Accuracy:", accuracy_score(y_val, rf_pred_new))
print(classification_report(y_val, rf_pred_new))
print(confusion_matrix(y_val, rf_pred_new))
# Final test prediction
y_test_pred = rf_model.predict(X_test)

print("FINAL TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, y_test_pred))
print(classification_report(y_test, y_test_pred))
print(confusion_matrix(y_test, y_test_pred))
# Save trained model
joblib.dump(rf_model, 'late_delivery_model.pkl')

print("Model saved successfully!")
# Get feature importance
rf = rf_model.named_steps['classifier']

feature_names = rf_model.named_steps['preprocessor'].get_feature_names_out()

importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf.feature_importances_
})

importance = importance.sort_values(
    by='Importance', ascending=False
)

print("\nTop 10 Important Features:")
print(importance.head(10))
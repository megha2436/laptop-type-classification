import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
df = pd.read_csv('laptops.csv', encoding='latin-1')
print(df)
df['Ram'] = df['Ram'].str.replace('GB', '').astype(int)
df['Weight'] = df['Weight'].str.replace('kg', '').astype(float)
le_company = LabelEncoder()
df['Company_Encoded'] = le_company.fit_transform(df['Company'])
X = df[['Company_Encoded', 'Inches', 'Ram', 'Weight', 'Price_euros']].values
y = df['TypeName'].values
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred))
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Gaussian NB Accuracy:       ", accuracy_score(y_test, y_pred))
# K-Nearest Neighbors
model = KNeighborsClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("KNN Accuracy:               ", accuracy_score(y_test, y_pred))
model = SVC()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("SVC Accuracy:               ", accuracy_score(y_test, y_pred))
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Decision Tree Accuracy:      ", accuracy_score(y_test, y_pred))

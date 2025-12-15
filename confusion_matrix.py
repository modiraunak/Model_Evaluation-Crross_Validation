from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
#load dataset
data = load_iris()
X = data.data
y = data.target
#load data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#initialize the model
model = LogisticRegression(max_iter=200)
#fit the model
model.fit(X_train, y_train)
#make predictions
y_pred = model.predict(X_test)
#generate confusion matrix
cm = confusion_matrix(y_test, y_pred)
#display confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
disp.plot(cmap='Blues')
plt.show()
#print classification report
print(classification_report(y_test, y_pred, target_names=data.target_names))




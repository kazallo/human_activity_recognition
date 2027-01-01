from sklearn.svm import SVC
from data_preprocessing.svm_preprocessing import prepare_data
from sklearn.metrics import classification_report, confusion_matrix

X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(sensor_type="both")

#svm = SVC(kernel="rbf", class_weight="balanced")
svm = SVC(kernel="rbf")
svm.fit(X_train, y_train)

y_pred = svm.predict(X_val)

print(classification_report(y_val, y_pred))
print(confusion_matrix(y_val, y_pred))

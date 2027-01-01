from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

csv_path = "../data/feature_extraction"
csv_file = "feature_extraction_svm.csv"

svm = SVC(kernel="rbf")

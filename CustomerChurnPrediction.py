import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score,classification_report
from sklearn.metrics import confusion_matrix


#from google.colab import files
#file=files.upload()


data=pd.read_csv('Churn_Modelling.csv')
data=pd.DataFrame(data)
data.head()

data.isnull().sum()
data.info()
data.describe()


data=data.drop(['RowNumber','Surname'],axis=1)
object_features=data.select_dtypes(include=['object']).columns


data=pd.get_dummies(data,columns=object_features)
plt.figure(figsize=(15,12))
sns.heatmap(data=data.corr(), annot=True, cmap='rainbow',fmt='.2f')
plt.show()


model=DecisionTreeClassifier(random_state=42)
x=data.drop('Exited',axis=1)
y=data['Exited']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
print("Accuracy: ",accuracy*100)
#Accuracy:  85.6

report=classification_report(y_test,y_pred)
print("classification report: ",report)

# classification report:                precision    recall  f1-score   support

#            0       1.00      1.00      1.00      2754
#            1       1.00      1.00      1.00       246

#     accuracy                           1.00      3000
#    macro avg       1.00      1.00      1.00      3000
# weighted avg       1.00      1.00      1.00      3000


cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(data=cm,annot=True,cmap='pink',fmt='d',xticklabels=['No churn','churn'],yticklabels=['no churn','churn'])
plt.xlabel('predicted')
plt.ylabel('actual')
plt.title("confusion matrix")
plt.show()
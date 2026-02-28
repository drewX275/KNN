#-------------------------------------------------------------------------
# AUTHOR: Andrew Mazmanian
# FILENAME: knn.py
# SPECIFICATION: Using the KNN algorithm to classify emails into spam and non-spam classes.
# FOR: CS 4210- Assignment #2
# TIME SPENT: 2.5 hours
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

#Reading the data in a csv file using pandas
db = []
df = pd.read_csv('email_classification.csv')
for _, row in df.iterrows():
    db.append(row.tolist())

errorCount = 0

#Loop your data to allow each instance to be your test set
for i in db:

    #Add the training features to the 20D array X removing the instance that will be used for testing in this iteration.
    #For instance, X = [[1, 2, 3, 4, 5, ..., 20]].
    #Convert each feature value to float to avoid warning messages
    X = []
    for j in db:
        if j != i:
            X.append([float(k) for k in j[:-1]])

    #Transform the original training classes to numbers and add them to the vector Y.
    #Do not forget to remove the instance that will be used for testing in this iteration.
    #For instance, Y = [1, 2, ,...].
    #Convert each feature value to float to avoid warning messages
    Y = []
    for j in db:
        if j != i:
            if j[-1] == 'spam':
                Y.append(1.0)
            else:
                Y.append(2.0)    

    #Store the test sample of this iteration in the vector testSample
    testSample = [[float(k) for k in i[:-1]]]

    #Fitting the knn to the data using k = 1 and Euclidean distance (L2 norm)
    clf = KNeighborsClassifier(n_neighbors=1, p=2)
    clf.fit(X, Y)

    #Use your test sample in this iteration to make the class prediction. For instance:
    #class_predicted = clf.predict([[1, 2, 3, 4, 5, ..., 20]])[0]
    classPredicted = clf.predict(testSample)[0]

    #Compare the prediction with the true label of the test instance to start calculating the error rate.
    trueLabel = 1.0 if i[-1] == 'spam' else 2.0
    if classPredicted != trueLabel:
        errorCount += 1

#Print the error rate
errorRate = errorCount / len(db)
print(f"Error rate: {errorRate:.2%}")






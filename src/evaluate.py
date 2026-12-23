from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix


def evaluation(X_test,y_test_enc,model,le):
    

    pred = model.predict(X_test)
    
    print("accuracy", accuracy_score(y_test_enc, pred))
    print("f1 macro:", f1_score(y_test_enc, pred, average="macro"))
    print(classification_report(y_test_enc, pred, target_names=le.classes_))
    print(confusion_matrix(y_test_enc, pred))
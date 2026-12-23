import pandas as pd



def loadDataset():
    #load dataset
    df = pd.read_csv("data/ObesityDataSet.csv")

    df = df.drop_duplicates()
    print(df.head())

    #set x and y
    X = df.drop(["NObeyesdad"], axis=1)
    y = df["NObeyesdad"]

    return df,X,y
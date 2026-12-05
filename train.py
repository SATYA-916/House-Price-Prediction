from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score
import pandas as pd
import joblib
data=fetch_california_housing()
x,y=pd.DataFrame(data.data,columns=data.feature_names),data.target
xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(xtrain,ytrain)
ypred=model.predict(xtest)
mae=mean_absolute_error(ytest,ypred)
r2=r2_score(ytest,ypred)
print("r2:",r2)
print("mae",mae*100000)
print(int(mae*100000))
joblib.dump(model,"house.joblib")
joblib.dump(list(x.columns),"housefeature.joblib")
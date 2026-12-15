import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def main(path):
    root=Path(__file__).parent
    out=root/"models"; out.mkdir(exist_ok=True)
    df=pd.read_excel(path,sheet_name="Data_Entry")
    for c in ["Body_Weight_kg","Heart_Girth_cm","Height_Rump_cm","Height_Withers_cm"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    for c in ["Heart_Girth_cm","Height_Rump_cm","Height_Withers_cm"]:
        df[c+"_model"]=df[c].where(df[c].between(35,150),np.nan)
    config={
      "Goat": [(["Heart_Girth_cm_model"],ExtraTreesRegressor(n_estimators=400,min_samples_leaf=2,random_state=42),"Extra Trees","heart_girth"),
               (["Heart_Girth_cm_model","Height_Rump_cm_model","Height_Withers_cm_model"],GradientBoostingRegressor(n_estimators=150,learning_rate=.04,max_depth=2,loss="huber",random_state=42),"Gradient Boosting","multi_morphometric")],
      "Sheep":[(["Heart_Girth_cm_model"],Ridge(alpha=1.0),"Ridge Regression","heart_girth"),
               (["Heart_Girth_cm_model","Height_Rump_cm_model","Height_Withers_cm_model"],ExtraTreesRegressor(n_estimators=400,min_samples_leaf=2,random_state=42),"Extra Trees","multi_morphometric")]
    }
    metrics=[]
    for species,models in config.items():
        d=df[(df.Species.astype(str).str.strip()==species)&df.Body_Weight_kg.notna()].copy()
        groups=[f"farmer_{int(v)}" if pd.notna(v) else f"missing_{i}" for i,v in zip(d.index,d.Farmer_ID)]
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=groups))
        for features,est,name,variant in models:
            pipe=Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True)),("model",est)])
            pipe.fit(d.iloc[tr][features],d.iloc[tr].Body_Weight_kg)
            pred=pipe.predict(d.iloc[te][features]); y=d.iloc[te].Body_Weight_kg
            metrics.append({"species":species,"variant":variant,"algorithm":name,"n_train":len(tr),"n_test":len(te),
                "r2":r2_score(y,pred),"rmse_kg":mean_squared_error(y,pred)**.5,"mae_kg":mean_absolute_error(y,pred)})
            final=Pipeline([("imputer",SimpleImputer(strategy="median",add_indicator=True)),("model",est)])
            final.fit(d[features],d.Body_Weight_kg)
            joblib.dump({"pipeline":final,"features":features,"species":species,"model_name":name,"version":"1.0.0"},out/f"{species.lower()}_{variant}.joblib")
    (root/"outputs").mkdir(exist_ok=True)
    pd.DataFrame(metrics).to_csv(root/"outputs"/"holdout_metrics.csv",index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True)
    main(parser.parse_args().data)

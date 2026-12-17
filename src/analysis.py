import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from .data import NUTRIENTS

def group_summary(df,col):
    out=df.groupby('nova_group')[col].agg(['count','mean','median','std']).reset_index()
    out.columns=['NOVA group','Count','Mean','Median','Std. dev.']
    out['NOVA group']=out['NOVA group'].map(lambda x:f'NOVA {int(x)}')
    return out.round(3)

def kruskal_tests(df,features=None):
    rows=[]
    for col in (features or NUTRIENTS):
        groups=[g[col].dropna().values for _,g in df.groupby('nova_group')]
        groups=[g for g in groups if len(g)>=2]
        if len(groups)>=2:
            try:
                stat,p=kruskal(*groups); rows.append({'Nutrient':col,'Kruskal statistic':stat,'p-value':p,'Groups tested':len(groups)})
            except ValueError: pass
    return pd.DataFrame(rows).sort_values('p-value').round(6) if rows else pd.DataFrame(columns=['Nutrient','Kruskal statistic','p-value','Groups tested'])

def _matrix(df,features):
    data=df.dropna(subset=['nova_group']).copy()
    features=[c for c in features if c in data and data[c].notna().sum()>=3]
    if len(data)<10 or len(features)<2: return None,None,None,'Need at least 10 products and two nutrient columns with measurements.'
    data=data.dropna(subset=features,how='all')
    X=SimpleImputer(strategy='median').fit_transform(data[features])
    return data,X,features,None

def run_pca(df,features,scaling='StandardScaler',max_points=1500):
    data,X,features,error=_matrix(df,features)
    if error:return error
    if scaling=='StandardScaler': X=StandardScaler().fit_transform(X)
    elif scaling=='MinMaxScaler': X=MinMaxScaler().fit_transform(X)
    X=X[:max_points]; data=data.iloc[:max_points]
    pca=PCA(n_components=2,random_state=42); coords=pca.fit_transform(X)
    return pd.DataFrame({'PC1':coords[:,0],'PC2':coords[:,1],'NOVA group':data.nova_group.map(lambda x:f'NOVA {int(x)}').values,'product':data['product'].astype(str).values})

def run_clustering(df,features,k=4):
    data,X,features,error=_matrix(df,features)
    if error:return error
    if len(data)<k*2:return 'Need at least twice as many records as clusters.'
    X=StandardScaler().fit_transform(X)
    labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(X)
    coords=PCA(n_components=2,random_state=42).fit_transform(X)
    return pd.DataFrame({'PC1':coords[:,0],'PC2':coords[:,1],'Cluster':[f'Cluster {x+1}' for x in labels],'NOVA group':data.nova_group.map(lambda x:f'NOVA {int(x)}').values,'product':data['product'].astype(str).values})

def run_models(df,features,test_size=.25,trees=300):
    data,X,features,error=_matrix(df,features)
    if error:return error
    y=data.nova_group.astype(int).values
    counts=pd.Series(y).value_counts(); keep=counts[counts>=4].index
    mask=np.isin(y,keep); X=X[mask]; y=y[mask]
    if len(np.unique(y))<2:return 'Need at least two NOVA groups with four or more products each.'
    try:Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=y)
    except ValueError:return 'Could not make a stratified train/test split. Upload more records per NOVA group.'
    models={'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced'),'Random Forest':RandomForestClassifier(n_estimators=trees,class_weight='balanced',min_samples_leaf=2,random_state=42,n_jobs=-1),'SVM (RBF)':SVC(class_weight='balanced')}
    metrics=[]; details={}
    labels=sorted(np.unique(y))
    for name,model in models.items():
        pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),model)
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        metrics.append({'Model':name,'Accuracy':accuracy_score(yte,pred),'Macro F1':f1_score(yte,pred,average='macro')})
        detail={'confusion':confusion_matrix(yte,pred,labels=labels),'labels':labels,'report':classification_report(yte,pred,labels=labels,zero_division=0)}
        if name=='Random Forest':
            rf=pipe.named_steps['randomforestclassifier']
            detail['feature_importance']=pd.DataFrame({'Feature':features,'Importance':rf.feature_importances_})
        details[name]=detail
    return {'metrics':pd.DataFrame(metrics).sort_values('Macro F1',ascending=False).round(4),'details':details}

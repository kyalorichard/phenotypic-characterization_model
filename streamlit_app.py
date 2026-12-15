from pathlib import Path
import json, io, zipfile, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib
from body_weight_api_client import predict_via_api, compare_via_api, check_api_health
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, adjusted_rand_score, accuracy_score,
    balanced_accuracy_score, classification_report, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

ROOT=Path(__file__).parent; MODEL_DIR=ROOT/'models'; DATA_PATH=ROOT/'data'/'mali_data.xlsx'; OUT=ROOT/'outputs'
CORE=['Height_Withers_cm','Height_Rump_cm','Heart_Girth_cm','Body_Weight_kg']
QUAL=['Coat_Colour','Coat_Pattern','Body_Skin_Colour','Horns','Horn_Shape','Horn_Orientation','Ear_Orientation','Facial_Profile','Ruff','Goat_Wattles','Goat_Beard','Goat_Fibre_Type','Goat_Hair_Type','Goat_Hair_Length','Sheep_Fibre_Type','Sheep_Tail_Type','Sheep_Tail_Shape','Sheep_Tail_Length']
IDCOLS=['Record_ID','Animal_ID','Sample_Number','Farmer_ID','Tag_Number','Photo_Number']

st.set_page_config(page_title='Mali Small Ruminant Intelligence Platform',page_icon='🐐',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Inter,sans-serif}.stApp{background:#f3f6fa}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#09243e,#102f4e)}
[data-testid="stSidebar"] *{color:#f4f8fc!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:8px 10px;border-radius:8px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#174c69}
.topbar{background:linear-gradient(105deg,#082b4b,#145b76);padding:19px 24px;border-radius:13px;color:white;margin-bottom:18px;box-shadow:0 5px 18px #173b5520}
.topbar h1{font-size:26px;margin:0;color:white;font-weight:800}.topbar p{margin:6px 0 0;color:#d9e9f3;font-size:13px}
.panel{background:white;border:1px solid #dce5ef;border-radius:13px;padding:16px 18px;margin-bottom:12px;box-shadow:0 2px 8px #1d35570a}
.metric-card{background:white;border:1px solid #dce5ef;border-radius:12px;padding:13px 15px;min-height:94px}
.metric-label{font-size:11px;color:#64748b;font-weight:700;letter-spacing:.04em}.metric-value{font-size:25px;color:#102b49;font-weight:800;margin-top:4px}.metric-sub{font-size:11px;color:#64748b}
.result-card{background:linear-gradient(100deg,#dcfce9,#e9fbf0);border:1px solid #b9ebca;border-radius:12px;padding:18px 20px;color:#14532d}
.result-number{font-size:38px;font-weight:850;line-height:1.15;color:#166534}
div[data-testid="stButton"] button[kind="primary"]{background:#0759d7;border-color:#0759d7;font-weight:700}
.block-container{padding-top:1.2rem;padding-bottom:2rem}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_PATH.exists(): return pd.DataFrame()
    d=pd.read_excel(DATA_PATH,sheet_name='Data_Entry'); d.columns=[str(x).strip() for x in d.columns]
    for c in d.select_dtypes(include=['object']).columns: d[c]=d[c].astype('string').str.replace(r'\s+',' ',regex=True).str.strip().replace({'':pd.NA,'nan':pd.NA,'None':pd.NA})
    for c in CORE+['Estimated_Age_Years','GPS_Latitude','GPS_Longitude','Daily_Milk_Yield_litres','Lactation_Length_days','Parity']:
        if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    # Preserve source data; create analysis-only screened copy.
    for c,lo,hi in [('Height_Withers_cm',25,120),('Height_Rump_cm',25,120),('Heart_Girth_cm',25,150),('Body_Weight_kg',5,100)]:
        if c in d: d.loc[~d[c].between(lo,hi),c]=np.nan
    return d
def published(sp,hg): return (1.8881*np.exp(.037002*hg)) if sp=='Goat' else (2.2911*np.exp(.033389*hg))
def card(label,value,sub=''):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>',unsafe_allow_html=True)
def clean_numeric(d,cols):
    cols=[c for c in cols if c in d and pd.api.types.is_numeric_dtype(d[c]) and d[c].notna().sum()>=8 and d[c].nunique(dropna=True)>1]
    return cols
def fdr_table(rows):
    out=pd.DataFrame(rows)
    if not out.empty and 'p_value' in out: out['p_adjusted_FDR']=multipletests(out.p_value.fillna(1),method='fdr_bh')[1]
    return out

df=load_data(); metrics=pd.read_csv(OUT/'holdout_metrics.csv') if (OUT/'holdout_metrics.csv').exists() else pd.DataFrame(); baselines=pd.read_csv(OUT/'published_baseline_metrics.csv') if (OUT/'published_baseline_metrics.csv').exists() else pd.DataFrame(); preds=pd.read_csv(OUT/'holdout_predictions.csv') if (OUT/'holdout_predictions.csv').exists() else pd.DataFrame()
NAV=['Dashboard','Body-Weight Estimation (AI)','Population Characterization','Phenotypic Diversity','Statistical Comparisons','Multivariate Analysis','Machine-Learning Classification','Scientific Reporting']
with st.sidebar:
    st.markdown('## 🇲🇱 Mali Small Ruminant'); st.markdown('### Intelligence Platform'); st.caption('Phenotypic characterization • AI • Population analytics')
    page=st.radio('NAVIGATION',NAV,index=1)
    st.markdown('---')
    if not df.empty:
        st.markdown('**DATASET**'); st.caption(f"Mali small ruminants\n\n{len(df):,} animals\n\n{(df.Species=='Goat').sum()} goats • {(df.Species=='Sheep').sum()} sheep\n\nCleaned characterization workbook")
    st.caption('Research prototype • Streamlit frontend • FastAPI inference service')
st.markdown('<div class="topbar"><h1>🇲🇱 Mali Small Ruminant Intelligence Platform</h1><p>Phenotypic Characterization &nbsp;•&nbsp; Body-Weight AI &nbsp;•&nbsp; Population Analytics</p></div>',unsafe_allow_html=True)
if df.empty:
    st.error('Dataset not found. Put the cleaned workbook at data/mali_data.xlsx.'); st.stop()

if page=='Dashboard':
    st.header('Research Overview')
    a,b,c,d=st.columns(4)
    with a: card('ANIMAL RECORDS',f'{len(df):,}','Cleaned characterization dataset')
    with b: card('GOATS',f"{(df.Species=='Goat').sum():,}",'Recorded animals')
    with c: card('SHEEP',f"{(df.Species=='Sheep').sum():,}",'Recorded animals')
    with d: card('BODY-WEIGHT RECORDS',f"{df.Body_Weight_kg.notna().sum():,}",'Observed labels after screening')
    x,y=st.columns(2)
    with x: st.plotly_chart(px.histogram(df,x='Species',color='Species',title='Records by species'),use_container_width=True)
    with y:
        if 'Breed_Population' in df: st.plotly_chart(px.bar(df.groupby(['Species','Breed_Population'],dropna=False).size().reset_index(name='Animals'),x='Breed_Population',y='Animals',color='Species',barmode='group',title='Reported population representation'),use_container_width=True)
    st.subheader('Data quality snapshot')
    q=pd.DataFrame({'Variable':df.columns,'Missing n':df.isna().sum().values,'Missing %':(100*df.isna().mean()).round(1).values,'Unique n':[df[c].nunique(dropna=True) for c in df]})
    st.dataframe(q,use_container_width=True,hide_index=True)

elif page=='Body-Weight Estimation (AI)':
    st.header('⚖️ Body-Weight Estimation (AI)'); st.caption('Estimate live body weight using published heart-girth equations and species-specific ML pipelines.')
    t1,t2,t3,t4=st.tabs(['🎯 Prediction','📊 Model Performance','📏 How to Measure','ⓘ Model Details'])
    with t1:
        left,right=st.columns([.88,1.65],gap='large')
        with left:
            st.markdown('<div class="panel"><b>🐐 Animal Information</b>',unsafe_allow_html=True)
            sp=st.radio('Species',['Goat','Sheep'],horizontal=True); hg=st.number_input('Heart girth (cm) *',35.,150.,66.,.5); rh=st.number_input('Height at rump (cm)',35.,120.,62.,.5); wh=st.number_input('Height at withers (cm)',35.,120.,60.,.5)
            method=st.selectbox('Prediction configuration',['Published equation','ML — Heart girth only','ML — Multi-morphometric'])
            run=st.button('▶  Estimate Body Weight',type='primary',use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with right:
            if run:
                try:
                    if method=='Published equation': est=published(sp,hg); model_name='Published exponential equation'
                    else:
                        variant='heart_girth' if 'Heart girth' in method else 'multi_morphometric'; result=predict_via_api(sp,variant,hg,rh,wh); est=result['estimated_weight_kg']; model_name=result['model_name']
                    st.session_state['bw_result']={'species':sp,'estimate':est,'model':model_name,'hg':hg,'rh':rh,'wh':wh}
                except Exception as e: st.error(f'Prediction failed: {e}')
            r=st.session_state.get('bw_result')
            if r and r['species']==sp:
                st.markdown(f"<div class='result-card'><b>Estimated Body Weight ({sp})</b><div class='result-number'>{r['estimate']:.2f} kg</div><div>{r['model']}</div><small>Heart girth {r['hg']:.1f} cm • Rump {r['rh']:.1f} cm • Withers {r['wh']:.1f} cm</small></div>",unsafe_allow_html=True)
            else: st.info('Enter measurements and select Estimate Body Weight.')
            try:
                comparison=compare_via_api(sp,hg,rh,wh); pub=float(comparison['published_equation_kg'])
                rows=[{'Estimation method':'Published equation','Estimated weight (kg)':pub}]
                for item in comparison.get('models',[]):
                    if item.get('error'):
                        st.caption(f"API note — {item.get('model_variant')}: {item['error']}")
                        continue
                    label='ML — Heart girth' if item['model_variant']=='heart_girth' else 'ML — Multi-morphometric'
                    rows.append({'Estimation method':f"{label} ({item['model_name']})",'Estimated weight (kg)':float(item['estimated_weight_kg'])})
                comp=pd.DataFrame(rows)
                if len(comp)>1:
                    comp['Difference vs published (kg)']=comp['Estimated weight (kg)']-pub
                    st.subheader('Model Comparison'); st.dataframe(comp.style.format({'Estimated weight (kg)':'{:.2f}','Difference vs published (kg)':'{:+.2f}'}),use_container_width=True,hide_index=True)
                else:
                    st.info('Published equation is available. Configure the FastAPI model service to enable ML comparisons.')
            except Exception as e: st.info(f'ML comparison unavailable: {e}. The published equation remains available.')
        st.caption('Research estimates are not substitutes for calibrated scales. Sheep holdout sample is small; external validation remains necessary.')
    with t2:
        st.subheader('Grouped holdout performance')
        if not metrics.empty:
            st.dataframe(metrics,use_container_width=True,hide_index=True)
            melt=metrics.melt(id_vars=['Species','Model variant'],value_vars=['R2','RMSE_kg','MAE_kg'],var_name='Metric',value_name='Value')
            st.plotly_chart(px.bar(melt,x='Species',y='Value',color='Model variant',barmode='group',facet_col='Metric'),use_container_width=True)
        if not baselines.empty:
            st.subheader('Published equation benchmark'); st.dataframe(baselines,use_container_width=True,hide_index=True)
            st.info('The published equations slightly outperformed ML heart-girth models on the current single grouped holdout.')
    with t3:
        c1,c2,c3=st.columns(3)
        c1.markdown('**Heart girth**'); c1.write('Measure chest circumference immediately behind the forelegs, keeping the tape snug and level.')
        c2.markdown('**Rump height**'); c2.write('Measure vertically from the ground to the highest point of the rump.')
        c3.markdown('**Withers height**'); c3.write('Measure vertically from the ground to the highest point of the withers.')
        st.warning('Use centimetres and repeat measurements where possible.')
    with t4:
        p=MODEL_DIR/'model_metadata.json'
        if p.exists(): st.json(json.loads(p.read_text()))
        st.write('Training data: cleaned Mali dataset. Validation: single farmer-grouped holdout, not external validation.')

elif page=='Population Characterization':
    st.header('Population Characterization'); c1,c2=st.columns(2)
    with c1: st.plotly_chart(px.sunburst(df,path=['Species','Breed_Population'],title='Species and population composition'),use_container_width=True)
    with c2: st.plotly_chart(px.histogram(df,x='District',color='Species',barmode='group',title='Geographic representation'),use_container_width=True)
    tab=df.groupby(['Species','Breed_Population','District'],dropna=False).size().reset_index(name='Records'); st.dataframe(tab,use_container_width=True,hide_index=True)
    if {'GPS_Latitude','GPS_Longitude'}.issubset(df):
        geo=df.dropna(subset=['GPS_Latitude','GPS_Longitude'])
        if not geo.empty: st.subheader('Geographic sampling'); st.map(geo.rename(columns={'GPS_Latitude':'lat','GPS_Longitude':'lon'})[['lat','lon']])
    st.download_button('Download population cross-tabulation',tab.to_csv(index=False),file_name='population_crosstab.csv',mime='text/csv')

elif page=='Phenotypic Diversity':
    st.header('Phenotypic Diversity'); sp=st.selectbox('Species',['All','Goat','Sheep']); dat=df if sp=='All' else df[df.Species==sp]
    traits=clean_numeric(dat,CORE+['Estimated_Age_Years','Daily_Milk_Yield_litres','Lactation_Length_days','Parity'])
    if traits:
        trait=st.selectbox('Quantitative trait',traits); c1,c2=st.columns(2)
        with c1: st.plotly_chart(px.box(dat,x='Breed_Population',y=trait,color='Species',points='outliers',title=f'{trait} by population'),use_container_width=True)
        with c2: st.plotly_chart(px.histogram(dat,x=trait,color='Species',marginal='box',title=f'Distribution of {trait}'),use_container_width=True)
        nboot=st.slider('Bootstrap iterations for 95% CI',200,2000,500,100); rows=[]; rng=np.random.default_rng(42)
        for tr in traits:
            x=dat[tr].dropna().to_numpy()
            if len(x):
                boots=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(nboot)]) if len(x)>1 else np.array([x.mean()])
                rows.append({'Trait':tr,'N':len(x),'Mean':x.mean(),'SD':np.std(x,ddof=1) if len(x)>1 else np.nan,'Median':np.median(x),'Q1':np.quantile(x,.25),'Q3':np.quantile(x,.75),'CV_pct':100*np.std(x,ddof=1)/x.mean() if len(x)>1 and x.mean()!=0 else np.nan,'Mean_CI_Low':np.quantile(boots,.025),'Mean_CI_High':np.quantile(boots,.975)})
        desc=pd.DataFrame(rows); st.subheader('Descriptive statistics and bootstrap intervals'); st.dataframe(desc,use_container_width=True,hide_index=True); st.download_button('Download descriptive statistics',desc.to_csv(index=False),file_name='phenotypic_descriptives.csv')
    st.subheader('Qualitative-trait diversity')
    qrows=[]
    for tr in QUAL:
        if tr not in dat or dat[tr].notna().sum()<5: continue
        for species,g in dat.groupby('Species'):
            counts=g[tr].dropna().value_counts().to_numpy(); p=counts/counts.sum() if len(counts) else []
            sh=float(-(p*np.log(p)).sum()) if len(p) else np.nan; sim=float(1-(p*p).sum()) if len(p) else np.nan; even=sh/np.log(len(p)) if len(p)>1 else np.nan
            qrows.append({'Species':species,'Trait':tr,'Richness':len(counts),'Shannon':sh,'Simpson':sim,'Pielou':even})
    if qrows: st.dataframe(pd.DataFrame(qrows),use_container_width=True,hide_index=True)

elif page=='Statistical Comparisons':
    st.header('Breed Differentiation & Statistical Comparisons'); sp=st.selectbox('Species',['Goat','Sheep']); dat=df[df.Species==sp]
    traits=clean_numeric(dat,CORE+['Estimated_Age_Years','Daily_Milk_Yield_litres','Lactation_Length_days','Parity']); group=st.selectbox('Grouping variable',['Breed_Population','Animal_Sex','District']);
    if traits and group in dat:
        chosen=st.multiselect('Traits to compare',traits,default=traits[:min(4,len(traits))]); rows=[]
        for tr in chosen:
            groups=[g[tr].dropna().to_numpy() for _,g in dat.groupby(group) if g[tr].notna().sum()>=2]
            names=[str(k) for k,g in dat.groupby(group) if g[tr].notna().sum()>=2]
            if len(groups)>=2:
                try:
                    h,p=stats.kruskal(*groups); n=sum(map(len,groups)); eps=max(0,(h-len(groups)+1)/(n-len(groups))) if n>len(groups) else np.nan
                    rows.append({'Trait':tr,'Groups':len(groups),'N':n,'Kruskal_H':h,'p_value':p,'Epsilon_squared':eps})
                except Exception: pass
        res=fdr_table(rows)
        if not res.empty:
            st.dataframe(res,use_container_width=True,hide_index=True); st.plotly_chart(px.bar(res,x='Trait',y='Epsilon_squared',color='p_adjusted_FDR',title='Effect size (epsilon-squared) and FDR-adjusted significance'),use_container_width=True)
            st.download_button('Download statistical results',res.to_csv(index=False),file_name='group_comparisons_fdr.csv')
        st.caption('Kruskal–Wallis tests are omnibus, non-parametric comparisons. Epsilon-squared is an approximate effect-size measure; significant tests need post-hoc pairwise analysis.')

elif page=='Multivariate Analysis':
    st.header('Multivariate Phenotypic Structure'); sp=st.selectbox('Species',['Goat','Sheep','Combined']); dat=df if sp=='Combined' else df[df.Species==sp]
    traits=clean_numeric(dat,CORE)
    if len(traits)>=3:
        selected=st.multiselect('Traits for PCA and clustering',traits,default=traits[:min(4,len(traits))])
        if len(selected)>=3:
            X=dat[selected].replace([np.inf,-np.inf],np.nan); Xi=SimpleImputer(strategy='median').fit_transform(X); Xs=StandardScaler().fit_transform(Xi); pca=PCA().fit(Xs); scores=pca.transform(Xs)
            ev=pd.DataFrame({'Component':[f'PC{i+1}' for i in range(len(selected))],'Variance explained':pca.explained_variance_ratio_,'Cumulative':np.cumsum(pca.explained_variance_ratio_)})
            a,b=st.columns(2)
            with a: st.plotly_chart(px.scatter(x=scores[:,0],y=scores[:,1],color=dat['Breed_Population'].astype(str),labels={'x':f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",'y':f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)"},title=f'{sp}: PCA by reported population'),use_container_width=True)
            with b: st.plotly_chart(px.bar(ev,x='Component',y='Variance explained',title='PCA variance explained'),use_container_width=True)
            st.subheader('PCA loadings'); load=pd.DataFrame(pca.components_.T,index=selected,columns=[f'PC{i+1}' for i in range(len(selected))]); st.dataframe(load,use_container_width=True)
            k=st.slider('K-means clusters',2, min(6,max(2,len(dat)-1)),2); km=KMeans(n_clusters=k,n_init=20,random_state=42); labels=km.fit_predict(Xs)
            sil=silhouette_score(Xs,labels) if len(set(labels))>1 and len(dat)>k else np.nan
            st.metric('Silhouette score',f'{sil:.3f}' if np.isfinite(sil) else 'Not available'); cl=dat[['Species','Breed_Population']].copy(); cl['Phenotypic_cluster']=labels+1
            st.plotly_chart(px.scatter(x=scores[:,0],y=scores[:,1],color=labels.astype(str),labels={'x':'PC1','y':'PC2','color':'Cluster'},title='Phenotypic clusters in PCA space'),use_container_width=True)
            concord=pd.crosstab(cl['Breed_Population'],cl['Phenotypic_cluster']); st.subheader('Population–cluster concordance'); st.dataframe(concord,use_container_width=True)
            st.download_button('Download PCA scores and cluster labels',pd.DataFrame({'PC1':scores[:,0],'PC2':scores[:,1],'Cluster':labels+1,'Population':dat.Breed_Population.astype(str)}).to_csv(index=False),file_name='pca_cluster_scores.csv')
    else: st.warning('At least three usable quantitative traits are required.')

elif page=='Machine-Learning Classification':
    st.header('Machine-Learning Population Classification'); sp=st.selectbox('Species',['Goat','Sheep']); dat=df[df.Species==sp].dropna(subset=['Breed_Population']).copy(); target='Breed_Population'
    traits=[c for c in ['Height_Withers_cm','Height_Rump_cm','Heart_Girth_cm','Body_Weight_kg','Estimated_Age_Years'] if c in dat and dat[c].notna().sum()>=10 and dat[c].nunique()>1]
    min_class=dat[target].value_counts(); keep=min_class[min_class>=5].index; dat=dat[dat[target].isin(keep)]
    st.caption('Classes with fewer than five records are excluded from this exploratory CV run; this is not external validation.')
    feats=st.multiselect('Predictor traits',traits,default=[x for x in traits if x!='Body_Weight_kg'][:3])
    if len(feats)>=1 and dat[target].nunique()>=2:
        X=dat[feats]; y=dat[target].astype(str); n_splits=min(5,int(y.value_counts().min()))
        if n_splits>=2:
            cv=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=42); algos={'Logistic Regression':LogisticRegression(max_iter=2000,class_weight='balanced'),'Random Forest':RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42),'Extra Trees':ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42),'SVM':SVC(class_weight='balanced')}; rows=[]; outputs={}
            for name,clf in algos.items():
                pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clf)
                try:
                    pred=cross_val_predict(pipe,X,y,cv=cv); outputs[name]=pred; rows.append({'Model':name,'Accuracy':accuracy_score(y,pred),'Balanced_accuracy':balanced_accuracy_score(y,pred)})
                except Exception as e: st.warning(f'{name} skipped: {e}')
            if rows:
                result=pd.DataFrame(rows).sort_values('Balanced_accuracy',ascending=False); st.dataframe(result,use_container_width=True,hide_index=True); st.plotly_chart(px.bar(result,x='Model',y=['Accuracy','Balanced_accuracy'],barmode='group',title='Cross-validated classification performance'),use_container_width=True)
                best=result.iloc[0]['Model']; cm=confusion_matrix(y,outputs[best],labels=sorted(y.unique())); st.subheader(f'Confusion matrix — {best}'); st.plotly_chart(px.imshow(cm,x=sorted(y.unique()),y=sorted(y.unique()),text_auto=True,labels={'x':'Predicted','y':'Observed','color':'Count'}),use_container_width=True)
                st.download_button('Download CV metrics',result.to_csv(index=False),file_name='classification_cv_metrics.csv')
        else: st.warning('Insufficient records per class for stratified cross-validation.')
    else: st.info('Select at least one predictor and ensure at least two populations have five or more records.')

elif page=='Scientific Reporting':
    st.header('Scientific Reporting & Reproducibility'); st.write('Export analytical tables and a data-quality manifest. Reports should distinguish exploratory analyses from externally validated results.')
    for name,label in [('holdout_metrics.csv','Body-weight ML holdout metrics'),('published_baseline_metrics.csv','Published equation benchmark'),('holdout_predictions.csv','Body-weight holdout predictions')]:
        p=OUT/name
        if p.exists(): st.download_button(f'Download {label}',p.read_bytes(),file_name=name,mime='text/csv')
    summary={'records':len(df),'variables':len(df.columns),'species_counts':df.Species.value_counts(dropna=False).to_dict(),'missingness_percent':round(float(df.isna().mean().mean()*100),2),'duplicates':int(df.duplicated().sum()),'source_workbook':DATA_PATH.name}
    st.json(summary); st.download_button('Download dataset quality manifest',json.dumps(summary,indent=2,default=str),file_name='data_quality_manifest.json',mime='application/json')
    st.download_button('Download cleaned analysis dataset',df.to_csv(index=False),file_name='mali_analysis_dataset.csv',mime='text/csv')

st.markdown('---'); st.caption('Mali Small Ruminant Intelligence Platform • Research prototype • Model outputs require independent validation before operational use.')

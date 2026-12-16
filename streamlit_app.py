from pathlib import Path
import json, io, zipfile, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib
from body_weight_api_client import predict_via_api, compare_via_api, check_api_health
from dataset_workspace import validate_dataset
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

st.set_page_config(page_title='Small ruminants Phenotypic characterization intelligence platform',page_icon='🐐',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--icarda-forest:#103f35;--icarda-deep:#0b302a;--icarda-green:#176b59;--icarda-teal:#238b75;--icarda-mint:#e8f4ee;--icarda-paper:#f5f7f5;--icarda-ink:#20352f;--icarda-muted:#6b7d76;--icarda-line:#dce6e0}
html,body,[class*="css"]{font-family:Inter,Arial,sans-serif;font-size:13px;color:var(--icarda-ink)}
.stApp{background:var(--icarda-paper)}
.block-container{max-width:1440px;padding-top:1.65rem;padding-bottom:2.4rem}
h1{font-size:1.65rem!important;font-weight:750!important;color:#173d33!important;letter-spacing:-.025em}
h2{font-size:1.32rem!important;font-weight:700!important;color:#20483d!important}
h3{font-size:1.08rem!important;font-weight:700!important;color:#294d42!important}
p,li,label,.stMarkdown{font-size:13px}
small,.stCaption{font-size:11px!important;color:var(--icarda-muted)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d382f 0%,#103f35 58%,#12483b 100%);border-right:1px solid #24584b}
[data-testid="stSidebar"] *{color:#e8f2ed}
[data-testid="stSidebar"] [data-testid="stButton"] button{width:100%;text-align:left;justify-content:flex-start;border:1px solid transparent;border-radius:7px;padding:.48rem .68rem;background:transparent;color:#e0eee7;font-size:12px;font-weight:500;transition:all .15s ease}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover{background:#24594c;border-color:#3c7464;color:#fff}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]{background:linear-gradient(100deg,#238b75,#176b59);border:1px solid #4aa18b;color:#ffffff;box-shadow:0 3px 9px #061e1833;font-weight:700}
.sidebar-brand{padding:13px 12px 15px;border:1px solid #2b6253;border-radius:9px;background:linear-gradient(135deg,#174c40,#10382f);margin:4px 0 16px}
.sidebar-brand .eyebrow{font-size:9px;letter-spacing:.12em;text-transform:uppercase;color:#b5d6c8;font-weight:700}
.sidebar-brand .brand-title{font-size:15px;line-height:1.3;font-weight:800;color:#fff;margin-top:7px}
.sidebar-brand .brand-sub{font-size:10px;color:#c2d9cf;margin-top:6px;line-height:1.5}
.sidebar-section{font-size:9px;letter-spacing:.09em;text-transform:uppercase;color:#b5d1c5;font-weight:700;margin:13px 0 6px;padding:8px 9px;border:1px solid #376b5d;border-radius:7px;background:#17473c}
.sidebar-foot{border-top:1px solid #376456;margin-top:15px;padding:11px 4px 2px;color:#c2d9cf;font-size:10px;line-height:1.6}
.sidebar-stat{background:#194b3f;border:1px solid #376b5d;border-radius:8px;padding:9px 10px;margin-top:8px;color:#e8f2ed;font-size:10px;line-height:1.55}
.sidebar-stat strong{color:#fff;font-size:16px;display:block}
.topbar{background:linear-gradient(108deg,#103f35 0%,#176b59 58%,#238b75 100%);padding:22px 25px;border-radius:12px;color:white;margin-bottom:18px;box-shadow:0 7px 18px #173b5518;position:relative;overflow:hidden}
.topbar:after{content:"";position:absolute;width:180px;height:180px;border:1px solid #ffffff20;border-radius:50%;right:-35px;top:-100px;box-shadow:0 0 0 22px #ffffff08,0 0 0 48px #ffffff06}
.topbar h1{font-size:23px!important;margin:0;color:white!important;font-weight:800!important;letter-spacing:-.02em}
.topbar p{margin:7px 0 0;color:#e0eee8;font-size:12px}
.panel{background:#fff;border:1px solid var(--icarda-line);border-radius:9px;padding:15px 17px;margin-bottom:11px;box-shadow:0 2px 7px #183d2d08}
.metric-card{background:#fff;border:1px solid var(--icarda-line);border-radius:9px;padding:12px 14px;min-height:88px;box-shadow:0 2px 6px #183d2d08}
.metric-label{font-size:10px;color:#687b73;font-weight:700;letter-spacing:.045em}.metric-value{font-size:23px;color:#174b3d;font-weight:800;margin-top:4px}.metric-sub{font-size:10px;color:#74847d}
.result-card{background:linear-gradient(100deg,#e8f4ee,#f3f8f5);border:1px solid #c9dfd3;border-radius:9px;padding:17px 19px;color:#194b3d}
.result-number{font-size:35px;font-weight:800;line-height:1.15;color:#176b59}
div[data-testid="stButton"] button[kind="primary"]{background:#176b59;border-color:#176b59;color:white;font-weight:700}
div[data-testid="stButton"] button[kind="primary"]:hover{background:#105444;border-color:#105444}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--icarda-line);border-radius:8px;overflow:hidden}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--icarda-line);border-radius:8px;padding:10px 12px}
[data-testid="stExpander"]{border:1px solid var(--icarda-line);border-radius:8px;background:#fff}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{border-color:#cbdad2;border-radius:7px}
hr{border-color:#dce6e0}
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

reference_df=load_data(); df=st.session_state.get('active_dataset_df', reference_df); active_dataset_name=st.session_state.get('active_dataset_name','Mali reference dataset'); metrics=pd.read_csv(OUT/'holdout_metrics.csv') if (OUT/'holdout_metrics.csv').exists() else pd.DataFrame(); baselines=pd.read_csv(OUT/'published_baseline_metrics.csv') if (OUT/'published_baseline_metrics.csv').exists() else pd.DataFrame(); preds=pd.read_csv(OUT/'holdout_predictions.csv') if (OUT/'holdout_predictions.csv').exists() else pd.DataFrame()
NAV=['Dashboard','Dataset Upload & Analysis','Body-Weight Estimation (AI)','Population Characterization','Phenotypic Diversity','Statistical Comparisons','Multivariate Analysis','Machine-Learning Classification','Scientific Reporting']
with st.sidebar:
    st.markdown("""<div class="sidebar-brand">
      <div class="eyebrow">Research &amp; analytics suite</div>
      <div class="brand-title">Small Ruminants<br/>Phenotypic Characterization<br/>Intelligence Platform</div>
      <div class="brand-sub">Body-weight estimation • Population analytics</div>
    </div>""",unsafe_allow_html=True)
    nav_groups=[
      ("Workspace", [("Dashboard","▦"),("Dataset Upload & Analysis","⇧")]),
      ("Research analytics", [("Population Characterization","◈"),("Phenotypic Diversity","◇"),("Statistical Comparisons","∑"),("Multivariate Analysis","◎"),("Machine-Learning Classification","⌘")]),
      ("AI & reporting", [("Body-Weight Estimation (AI)","⚖"),("Scientific Reporting","▤")])
    ]
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV:
        st.session_state["active_page"]="Dashboard"
    for group_name, items in nav_groups:
        st.markdown(f'<div class="sidebar-section">{group_name}</div>',unsafe_allow_html=True)
        for label, glyph in items:
            key="nav_"+label.replace(" ","_").replace("&","and").replace("(","").replace(")","")
            if st.button(f"{glyph}   {label}",key=key,use_container_width=True,type="primary" if st.session_state["active_page"]==label else "secondary"):
                st.session_state["active_page"]=label
                st.rerun()
    page=st.session_state["active_page"]
    st.markdown('<div class="sidebar-section">Active dataset</div>',unsafe_allow_html=True)
    st.markdown(f'<div class="sidebar-stat"><strong>{active_dataset_name}</strong>Currently powering dashboard analyses</div>',unsafe_allow_html=True)
    if st.session_state.get('active_dataset_name') and st.button('↩ Restore Mali reference dataset',key='restore_reference_dataset',use_container_width=True):
        st.session_state.pop('active_dataset_df',None); st.session_state.pop('active_dataset_name',None); st.rerun()
    if not df.empty:
        goats=int((df.Species=='Goat').sum()); sheep=int((df.Species=='Sheep').sum())
        st.markdown(f'<div class="sidebar-stat"><strong>{len(df):,}</strong>Reference records<br/>{goats:,} goats &nbsp;•&nbsp; {sheep:,} sheep</div>',unsafe_allow_html=True)
    else:
        st.markdown('<div class="sidebar-stat">No bundled reference dataset detected. Upload a dataset to begin.</div>',unsafe_allow_html=True)
    try:
        api_state=check_api_health()
        api_ok=api_state.get("status")=="ok"
        api_label="Connected" if api_ok else "Check configuration"
        api_color="#75d6a1" if api_ok else "#f5c36a"
    except Exception:
        api_label="Unavailable"; api_color="#f5a3a3"
    st.markdown(f'<div class="sidebar-foot">INFERENCE SERVICE<br/><span style="color:{api_color};font-weight:700">● {api_label}</span><br/>Streamlit workspace • FastAPI • Hugging Face models</div>',unsafe_allow_html=True)
st.markdown('<div class="topbar"><h1>Small ruminants Phenotypic characterization intelligence platform</h1><p>Phenotypic Characterization &nbsp;•&nbsp; Body-Weight Estimation &nbsp;•&nbsp; Population Analytics</p></div>',unsafe_allow_html=True)
if df.empty and page!='Dataset Upload & Analysis':
    st.error('Bundled Mali dataset not found. Use Dataset Upload & Analysis to explore a new dataset.'); st.stop()

if page=='Dataset Upload & Analysis':
    st.header('Dataset Upload & Analysis')
    st.write('Upload a new sheep/goat dataset for quality checks and exploratory analysis. A successfully validated upload becomes the active dataset for the dashboard analytics in this session. The bundled Mali reference dataset is retained and can be restored. Deployed body-weight models are not retrained or replaced.')
    with st.expander('Dataset preparation guidelines', expanded=True):
        st.markdown('''**Supported files:** CSV (`.csv`) or Excel (`.xlsx`). Maximum upload size: 25 MB. For Excel, select the worksheet containing animal-level records.\n\n**Required field**\n- `Species`: use `Goat` or `Sheep` for every record. Case-insensitive values are accepted.\n\n**Recommended fields for body-weight compatibility**\n- `Heart_Girth_cm`: chest circumference immediately behind the forelegs, in centimetres.\n- `Height_Rump_cm`: ground to highest point of rump, in centimetres.\n- `Height_Withers_cm`: ground to highest point of withers, in centimetres.\n- `Body_Weight_kg`: observed live body weight in kilograms (needed for evaluation against observed weights).\n\n**Recommended grouping / traceability fields**\n- `Animal_ID`, `Farmer_ID`, `Record_ID`, `Breed_Population`, `Animal_Sex`, `District`, `Region`, `Estimated_Age_Years`. Keep one row per animal/measurement occasion; use a unique record identifier for repeated measurements.\n\n**Data rules**\n- One header row; one animal record per row; no merged cells, subtotals, or title rows.\n- Store measurements as numeric values, not text with units. Use decimal points and consistent units. Do not mix cm with inches or kg with pounds.\n- Encode missing values as blank cells; do not use zero to mean missing.\n- Use consistent species, sex, breed/population, and location labels. Remove names, phone numbers, and other direct personal identifiers.\n- Keep a copy of the original file. The platform flags implausible values; it does not silently delete them. Review flagged records before scientific interpretation.\n\n**Model applicability:** the deployed ML models were trained on the Mali reference population. Uploading another population enables exploratory analysis, not automatic model retraining or external validation. Do not treat its predictions as validated for a new breed, country, or production system.''')
    # Full schema covers every variable consumed by dashboard analytics.
    template_columns = [
        'Species','Animal_ID','Record_ID','Sample_Number','Farmer_ID','Tag_Number','Photo_Number',
        'Measurement_Date','Country','Region','District','Village','Breed_Population','Breed',
        'Animal_Sex','Estimated_Age_Years','Parity','Production_System','Management_System',
        'Height_Withers_cm','Height_Rump_cm','Heart_Girth_cm','Body_Weight_kg',
        'GPS_Latitude','GPS_Longitude','Daily_Milk_Yield_litres','Lactation_Length_days',
        *QUAL
    ]
    template_columns = list(dict.fromkeys(template_columns))
    template_rows = [
        {'Species':'Goat','Animal_ID':'G001','Record_ID':'R001','Farmer_ID':'F001',
         'Breed_Population':'Population_A','Animal_Sex':'Female','Heart_Girth_cm':66,
         'Height_Rump_cm':62,'Height_Withers_cm':60,'Body_Weight_kg':21.5,
         'Estimated_Age_Years':2,'District':'District_A','Region':'Region_A'},
        {'Species':'Sheep','Animal_ID':'S001','Record_ID':'R002','Farmer_ID':'F002',
         'Breed_Population':'Population_B','Animal_Sex':'Male','Heart_Girth_cm':70,
         'Height_Rump_cm':65,'Height_Withers_cm':63,'Body_Weight_kg':28.0,
         'Estimated_Age_Years':3,'District':'District_B','Region':'Region_B'}
    ]
    template_df = pd.DataFrame(template_rows, columns=template_columns)
    template = template_df.to_csv(index=False, lineterminator='\\n')
    st.download_button('Download complete dashboard CSV template',template,file_name='small_ruminant_complete_dashboard_template.csv',mime='text/csv')
    st.caption(f'Complete schema: {len(template_columns)} columns covering identification, population, morphometrics, production, geography and all configured qualitative phenotypic traits.')
    data_dictionary = pd.DataFrame([
        {'Variable':col,'Dashboard use':'Required' if col=='Species' else ('Quantitative phenotypic analysis' if col in CORE or col in ['Estimated_Age_Years','Parity','Daily_Milk_Yield_litres','Lactation_Length_days'] else ('Qualitative phenotypic diversity' if col in QUAL else 'Identification, grouping, filtering or geographic context')),'Unit / format':('cm' if col.endswith('_cm') else 'kg' if col=='Body_Weight_kg' else 'years' if col=='Estimated_Age_Years' else 'litres/day' if col=='Daily_Milk_Yield_litres' else 'days' if col=='Lactation_Length_days' else 'decimal degrees' if col in ['GPS_Latitude','GPS_Longitude'] else 'category / text; date as YYYY-MM-DD where applicable') }
        for col in template_columns
    ])
    st.download_button('Download CSV data dictionary',data_dictionary.to_csv(index=False).encode('utf-8'),file_name='small_ruminant_dashboard_data_dictionary.csv',mime='text/csv')
    uploaded=st.file_uploader('Upload dataset',type=['csv','xlsx'],help='CSV or XLSX file; maximum 25 MB.')
    if uploaded is not None:
        if uploaded.size > 25*1024*1024:
            st.error('File exceeds the 25 MB upload limit.')
        else:
            try:
                if uploaded.name.lower().endswith('.csv'):
                    raw=pd.read_csv(uploaded)
                else:
                    xls=pd.ExcelFile(uploaded)
                    sheet=st.selectbox('Worksheet',xls.sheet_names)
                    raw=pd.read_excel(xls,sheet_name=sheet)
                clean,errors,warnings_list=validate_dataset(raw)
                st.subheader('Validation report')
                a,b,c=st.columns(3)
                with a: card('ROWS',f'{len(clean):,}','Uploaded records')
                with b: card('COLUMNS',f'{len(clean.columns):,}','Detected variables')
                with c: card('DUPLICATE ROWS',f'{int(clean.duplicated().sum()):,}','Exact duplicates')
                for msg in errors: st.error(msg)
                for msg in warnings_list: st.warning(msg)
                if not errors:
                    st.success('Minimum structure passed. Review warnings and confirm measurement units before analysis.')
                    st.session_state['uploaded_analysis_df']=clean
                    st.session_state['uploaded_analysis_name']=uploaded.name
                    st.session_state['active_dataset_df']=clean
                    st.session_state['active_dataset_name']=uploaded.name
                    df=clean
                    active_dataset_name=uploaded.name
                    st.success('This upload is now the active dataset. Navigate to the other dashboard pages to analyse it.')
                    st.subheader('Dataset preview'); st.dataframe(clean.head(30),use_container_width=True,hide_index=True)
                    quality=pd.DataFrame({'Variable':clean.columns,'Data type':[str(clean[x].dtype) for x in clean.columns],'Missing n':clean.isna().sum().values,'Missing %':(100*clean.isna().mean()).round(1).values,'Unique n':[clean[x].nunique(dropna=True) for x in clean.columns]})
                    st.subheader('Completeness and data types'); st.dataframe(quality,use_container_width=True,hide_index=True)
                    st.subheader('Exploratory analysis')
                    goat_n=int(clean['Species'].eq('Goat').sum()); sheep_n=int(clean['Species'].eq('Sheep').sum())
                    x,y,z=st.columns(3)
                    with x: card('ANIMALS',f'{len(clean):,}','Uploaded rows; verify one row per record')
                    with y: card('GOATS',f'{goat_n:,}','Species records')
                    with z: card('SHEEP',f'{sheep_n:,}','Species records')
                    st.plotly_chart(px.histogram(clean,x='Species',color='Species',title='Records by species'),use_container_width=True)
                    numeric=[col for col in clean.select_dtypes(include=np.number).columns if clean[col].notna().sum()>=2 and clean[col].nunique()>1]
                    if numeric:
                        trait=st.selectbox('Numeric variable to inspect',numeric)
                        st.plotly_chart(px.histogram(clean,x=trait,color='Species' if 'Species' in clean else None,marginal='box',title=f'Distribution of {trait}'),use_container_width=True)
                        st.dataframe(clean.groupby('Species')[trait].agg(['count','mean','std','median','min','max']).reset_index().round(3),use_container_width=True,hide_index=True)
                    group_options=[c for c in ['Breed_Population','Animal_Sex','District','Region'] if c in clean and clean[c].notna().nunique()>1]
                    if group_options:
                        group=st.selectbox('Optional population grouping',group_options)
                        st.dataframe(clean.groupby(['Species',group],dropna=False).size().reset_index(name='Records'),use_container_width=True,hide_index=True)
                    st.download_button('Download normalized dataset',clean.to_csv(index=False).encode('utf-8'),file_name='normalized_'+uploaded.name.rsplit('.',1)[0]+'.csv',mime='text/csv')
                    st.download_button('Download data-quality report',quality.to_csv(index=False).encode('utf-8'),file_name='dataset_quality_report.csv',mime='text/csv')
                else:
                    st.info('Correct the required structural errors and upload the revised file. The current active dataset remains unchanged until a valid upload is accepted.')
            except Exception as exc:
                st.error(f'Could not read this file: {type(exc).__name__}: {exc}. Check the file format and worksheet.')
    else:
        st.info(f'Upload a CSV or Excel file to replace the active dataset. Current active dataset: {active_dataset_name}.')

elif page=='Dashboard':
    st.header('Research Overview')
    a,b,c,d=st.columns(4)
    with a: card('ANIMAL RECORDS',f'{len(df):,}',f'Active dataset: {active_dataset_name}')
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
    summary={'records':len(df),'variables':len(df.columns),'species_counts':df.Species.value_counts(dropna=False).to_dict(),'missingness_percent':round(float(df.isna().mean().mean()*100),2),'duplicates':int(df.duplicated().sum()),'active_dataset':active_dataset_name}
    st.json(summary); st.download_button('Download dataset quality manifest',json.dumps(summary,indent=2,default=str),file_name='data_quality_manifest.json',mime='application/json')
    st.download_button('Download cleaned analysis dataset',df.to_csv(index=False),file_name='active_analysis_dataset.csv',mime='text/csv')

st.markdown('---'); st.caption('Small ruminants Phenotypic characterization intelligence platform • Research prototype • Model outputs require independent validation before operational use.')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.data import load_data, clean_data, NUTRIENTS, normalize_uploaded
from src.analysis import group_summary, kruskal_tests, run_pca, run_models, run_clustering

st.set_page_config(page_title='FoodNOVA Insight | Interactive Lab', page_icon='🥗', layout='wide')
st.markdown('''<style>
.main-header{padding:25px 30px;border-radius:16px;background:linear-gradient(110deg,#123c35,#28765e);color:white;margin-bottom:16px}
.main-header h1{color:white;margin:0}.main-header p{color:#e3f4ec;margin:8px 0 0}
[data-testid="stMetric"]{background:#f4f8f6;padding:12px;border-radius:10px}
</style><div class="main-header"><h1>🥗 FoodNOVA Insight — Interactive Lab</h1><p>Upload a food dataset, design analyses, run experiments and export your results.</p></div>''', unsafe_allow_html=True)
st.caption('NOVA labels are taken from the source dataset. Findings are observational and do not establish causality.')

@st.cache_data(ttl=3600, show_spinner=False)
def get_online_data(pages=5, page_size=100):
    return clean_data(load_data(pages=pages, page_size=page_size))

def read_upload(file):
    if file.name.lower().endswith('.csv'):
        return pd.read_csv(file)
    return pd.read_excel(file)

with st.sidebar:
    st.header('1 · Choose your data')
    source = st.radio('Data source', ['Upload CSV / Excel', 'Open Food Facts API'], index=0)
    uploaded = None
    if source == 'Upload CSV / Excel':
        uploaded = st.file_uploader('Upload your food dataset', type=['csv','xlsx','xls'])
        st.caption('Required: a NOVA group column and at least two numeric nutrient columns. Column names can vary; map them below if needed.')
    else:
        pages = st.slider('API pages', 1, 10, 5, help='Each page requests up to 100 products. API availability is not guaranteed.')
        refresh = st.button('Refresh Open Food Facts data', use_container_width=True)
        if refresh:
            st.cache_data.clear()
            st.rerun()

try:
    if source == 'Upload CSV / Excel':
        if uploaded is None:
            st.info('Upload a CSV or Excel file to start. You can also switch to Open Food Facts in the sidebar.')
            st.markdown('**Expected example columns**')
            st.code('product,nova_group,energy_kcal,proteins_100g,fat_100g,\ncarbohydrates_100g,sugars_100g,sodium_100g')
            st.stop()
        original = read_upload(uploaded)
        df, mapping = normalize_uploaded(original)
        with st.expander('Column mapping used', expanded=False):
            st.json(mapping)
    else:
        with st.spinner('Retrieving records from Open Food Facts...'):
            df = get_online_data(pages=pages)
except Exception as e:
    st.error('Could not load this dataset. Check the file format/columns or the Open Food Facts service.')
    st.exception(e)
    st.stop()

if df.empty:
    st.error('No usable records found. Check that NOVA labels (1–4) and nutrient values are present.')
    st.stop()

numeric_nutrients = [c for c in NUTRIENTS if c in df.columns and pd.to_numeric(df[c], errors='coerce').notna().sum() >= 2]
if len(numeric_nutrients) < 2:
    st.error('At least two numeric nutrient columns with data are required.')
    st.stop()

with st.sidebar:
    st.header('2 · Interactive filters')
    nova_values = sorted(df.nova_group.dropna().astype(int).unique().tolist())
    selected_nova = st.multiselect('NOVA groups', nova_values, default=nova_values, format_func=lambda x: f'NOVA {x}')
    category_values = sorted(df.category.dropna().astype(str).unique().tolist()) if 'category' in df else []
    selected_categories = st.multiselect('Categories (optional)', category_values) if category_values else []
    st.header('3 · Experiment settings')
    chosen_nutrients = st.multiselect('Nutrients to analyse', numeric_nutrients, default=numeric_nutrients[:min(6,len(numeric_nutrients))], format_func=lambda x:x.replace('_',' ').title())

view = df[df.nova_group.isin(selected_nova)].copy()
if selected_categories:
    view = view[view.category.astype(str).isin(selected_categories)]
if view.empty:
    st.warning('No records match these filters. Change the NOVA or category selections.')
    st.stop()
if len(chosen_nutrients) < 2:
    st.warning('Select at least two nutrients for multivariate analysis.')

m1,m2,m3,m4=st.columns(4)
m1.metric('Products in current analysis',f'{len(view):,}')
m2.metric('Categories',str(view.category.nunique()) if 'category' in view else 'Not supplied')
m3.metric('NOVA groups present',f'{view.nova_group.nunique()} / 4')
m4.metric('Selected nutrient features',str(len(chosen_nutrients)))
st.caption(f"Data source: {'Uploaded file: '+uploaded.name if source == 'Upload CSV / Excel' else 'Open Food Facts API'} · All analyses below use the currently filtered records.")

tabs=st.tabs(['Overview','Nutrient explorer','Statistical lab','PCA & clustering','ML experiment','Data & export'])
with tabs[0]:
    st.subheader('Explore the composition of your dataset')
    left,right=st.columns(2)
    with left:
        counts=view.nova_group.value_counts().sort_index().rename_axis('NOVA group').reset_index(name='Products')
        counts['NOVA group']=counts['NOVA group'].map(lambda x:f'NOVA {int(x)}')
        st.plotly_chart(px.bar(counts,x='NOVA group',y='Products',color='NOVA group',title='Product count by NOVA group'),use_container_width=True)
    with right:
        if 'category' in view:
            cc=view.category.value_counts().head(15).sort_values().reset_index(); cc.columns=['Category','Products']
            st.plotly_chart(px.bar(cc,x='Products',y='Category',orientation='h',title='Most represented categories'),use_container_width=True)
        else: st.info('Your dataset does not contain a category column.')
    if chosen_nutrients:
        st.plotly_chart(px.imshow(view[chosen_nutrients].corr(numeric_only=True),text_auto='.2f',aspect='auto',title='Nutrient correlation matrix'),use_container_width=True)
    st.write('**Group summary**')
    if chosen_nutrients:
        n=st.selectbox('Summary nutrient',chosen_nutrients,key='overview_nutrient')
        st.dataframe(group_summary(view,n),use_container_width=True)

with tabs[1]:
    st.subheader('Nutrient explorer')
    if chosen_nutrients:
        nutrient=st.selectbox('Choose a nutrient',chosen_nutrients,key='nutrient_tab')
        plotdf=view.dropna(subset=[nutrient])
        if not plotdf.empty:
            a,b=st.columns(2)
            with a: st.plotly_chart(px.box(plotdf,x='nova_group',y=nutrient,color='nova_group',points='all',title=f'{nutrient} distribution by NOVA group'),use_container_width=True)
            with b: st.plotly_chart(px.violin(plotdf,x='nova_group',y=nutrient,color='nova_group',box=True,points='outliers',title='Distribution shape'),use_container_width=True)
            st.dataframe(group_summary(plotdf,nutrient),use_container_width=True)
            st.metric('Records with this nutrient',len(plotdf))
        else: st.warning('No measurements for this nutrient in the current subset.')
    st.caption('Values are compared as recorded in the uploaded source. Confirm consistent units (typically per 100 g/ml) before interpreting results.')

with tabs[2]:
    st.subheader('Statistical experiment')
    st.write('Choose the nutrient and groups to compare. Kruskal–Wallis tests whether at least one group distribution differs.')
    if chosen_nutrients:
        test_nutrient=st.selectbox('Test nutrient',chosen_nutrients,key='test_nutrient')
        test_groups=st.multiselect('Groups included in test',sorted(view.nova_group.unique()),default=sorted(view.nova_group.unique()),format_func=lambda x:f'NOVA {int(x)}')
        alpha=st.select_slider('Significance threshold (alpha)',options=[0.01,0.05,0.10],value=0.05)
        if st.button('Run statistical test',type='primary',key='run_stats'):
            from scipy.stats import kruskal
            samples=[view.loc[view.nova_group==g,test_nutrient].dropna().values for g in test_groups]
            samples=[x for x in samples if len(x)>=2]
            if len(samples)>=2:
                stat,p=kruskal(*samples)
                x,y,z=st.columns(3); x.metric('Kruskal statistic',f'{stat:.4f}'); y.metric('p-value',f'{p:.6g}'); z.metric('Decision', 'Evidence of difference' if p<alpha else 'Not significant')
                st.write(f'At alpha = {alpha}, '+('the test indicates that at least one group distribution differs.' if p<alpha else 'the test does not provide sufficient evidence of a difference.'))
                st.caption('This omnibus test does not identify which pairs differ. It does not establish causation. Consider multiple-comparison correction if running many tests.')
            else: st.warning('At least two selected groups need two or more non-missing observations each.')
        st.divider()
        st.write('**Screen all selected nutrients**')
        if st.button('Run nutrient-wide Kruskal–Wallis tests',key='all_stats'):
            result=kruskal_tests(view,chosen_nutrients)
            if not result.empty:
                result['Significant at 0.05']=result['p-value']<0.05
                st.dataframe(result,use_container_width=True)
                st.download_button('Download statistical results',result.to_csv(index=False).encode(), 'foodnova_statistical_tests.csv','text/csv')
            else: st.warning('Not enough observations across groups to run tests.')

with tabs[3]:
    st.subheader('Unsupervised pattern discovery')
    if len(chosen_nutrients)>=2:
        pca_features=st.multiselect('PCA features',chosen_nutrients,default=chosen_nutrients,key='pca_features')
        scaling=st.selectbox('Feature scaling',['StandardScaler','MinMaxScaler','No scaling'])
        max_points=st.slider('Maximum points to plot',100,min(3000,max(100,len(view))),min(1500,max(100,len(view))))
        if st.button('Run PCA',type='primary'):
            result=run_pca(view,pca_features,scaling,max_points)
            if isinstance(result,str): st.warning(result)
            else:
                st.plotly_chart(px.scatter(result,x='PC1',y='PC2',color='NOVA group',hover_name='product',title='PCA projection of food nutrient profiles'),use_container_width=True)
                st.metric('Products projected',len(result))
                st.caption('PCA is unsupervised: NOVA labels colour the plot but are not used to calculate the components.')
        st.divider()
        st.write('**K-means clustering**')
        cluster_k=st.slider('Number of clusters (k)',2,8,4)
        if st.button('Run clustering'):
            clustered=run_clustering(view,chosen_nutrients,cluster_k)
            if isinstance(clustered,str): st.warning(clustered)
            else:
                st.plotly_chart(px.scatter(clustered,x='PC1',y='PC2',color='Cluster',hover_name='product',title='K-means clusters projected onto PCA dimensions'),use_container_width=True)
                st.dataframe(pd.crosstab(clustered['Cluster'],clustered['NOVA group']),use_container_width=True)
                st.caption('K-means does not use NOVA labels. The cross-tab compares discovered clusters with the source labels afterward.')
    else: st.info('Select at least two nutrient features in the sidebar.')

with tabs[4]:
    st.subheader('Train and compare machine-learning models')
    st.write('Models predict the supplied NOVA label from selected nutrient measurements. Change the test split and model settings, then run a fresh experiment.')
    model_features=st.multiselect('Model input features',chosen_nutrients,default=chosen_nutrients,key='model_features')
    test_size=st.slider('Test set proportion',0.15,0.40,0.25,0.05)
    trees=st.slider('Random Forest trees',100,600,300,50)
    if st.button('Train and compare models',type='primary'):
        with st.spinner('Training Logistic Regression, Random Forest and SVM...'):
            result=run_models(view,model_features,test_size,trees)
        if isinstance(result,str): st.warning(result)
        else:
            st.dataframe(result['metrics'],use_container_width=True)
            st.plotly_chart(px.bar(result['metrics'],x='Model',y='Macro F1',color='Model',title='Model comparison (macro-F1)'),use_container_width=True)
            choice=st.selectbox('Inspect model confusion matrix',list(result['details'].keys()))
            detail=result['details'][choice]
            st.plotly_chart(px.imshow(detail['confusion'],text_auto=True,aspect='auto',labels={'x':'Predicted NOVA','y':'Actual NOVA','color':'Count'},x=[f'NOVA {x}' for x in detail['labels']],y=[f'NOVA {x}' for x in detail['labels']],title=f'{choice} confusion matrix'),use_container_width=True)
            st.write('**Classification report**'); st.code(detail['report'])
            if 'feature_importance' in detail:
                fi=detail['feature_importance'].sort_values('Importance',ascending=True)
                st.plotly_chart(px.bar(fi,x='Importance',y='Feature',orientation='h',title='Random Forest feature importance'),use_container_width=True)
            st.download_button('Download model comparison',result['metrics'].to_csv(index=False).encode(),'foodnova_model_comparison.csv','text/csv')
    else: st.info('No model is trained until you click the button. Models are evaluated on a held-out stratified test set.')

with tabs[5]:
    st.subheader('Inspect and export the working dataset')
    st.write(f'{len(view):,} rows · {len(view.columns)} columns')
    st.dataframe(view,use_container_width=True,height=400)
    st.download_button('Download filtered data (CSV)',view.to_csv(index=False).encode(),'foodnova_filtered_data.csv','text/csv')
    st.download_button('Download data quality report (CSV)',pd.DataFrame({'Column':view.columns,'Missing values':[int(view[c].isna().sum()) for c in view.columns],'Missing %':[round(view[c].isna().mean()*100,2) for c in view.columns]}).to_csv(index=False).encode(),'foodnova_data_quality.csv','text/csv')

st.divider()
st.caption('FoodNOVA Insight · Interactive research prototype · Check data provenance, sample size, missingness and units before drawing scientific conclusions.')

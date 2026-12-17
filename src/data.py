import requests
import pandas as pd
import numpy as np

API='https://world.openfoodfacts.org/api/v2/search'
NUTRIENTS=['energy_kcal','proteins_100g','fat_100g','carbohydrates_100g','sugars_100g','fiber_100g','sodium_100g','saturated_fat_100g','salt_100g','fruits_vegetables_nuts_estimate_100g']
FIELDS='code,product_name,brands,categories_tags_en,nova_group,nutriments,ingredients_text,additives_n'
ALIASES={
 'product':['product','product_name','food','food_name','name'],
 'brand':['brand','brands'], 'category':['category','categories','food_category'],
 'nova_group':['nova_group','nova','processing_group','processing_class'],
 'energy_kcal':['energy_kcal','energy-kcal_100g','energy_kcal_100g','calories'],
 'proteins_100g':['proteins_100g','protein','protein_g','proteins'],
 'fat_100g':['fat_100g','fat','total_fat_g'],
 'carbohydrates_100g':['carbohydrates_100g','carbohydrates','carbs','carbs_g'],
 'sugars_100g':['sugars_100g','sugars','sugar','sugar_g'],
 'fiber_100g':['fiber_100g','fiber','fibre','fiber_g'],
 'sodium_100g':['sodium_100g','sodium','sodium_mg'],
 'saturated_fat_100g':['saturated_fat_100g','saturated_fat','saturated_fat_g'],
 'salt_100g':['salt_100g','salt'],
 'fruits_vegetables_nuts_estimate_100g':['fruits_vegetables_nuts_estimate_100g','fruit_veg_nuts_percent'],
 'additives_n':['additives_n','additives_count']}

def load_data(pages=5,page_size=100):
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session=requests.Session()
    retry=Retry(total=4,connect=4,read=4,backoff_factor=1.5,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])
    session.mount('https://',HTTPAdapter(max_retries=retry))
    headers={'User-Agent':'FoodNOVAInsight/2.0 (educational research dashboard)'}
    records=[]
    for page in range(1,pages+1):
        params={'page':page,'page_size':page_size,'fields':FIELDS,'json':1,'sort_by':'unique_scans_n'}
        r=session.get(API,params=params,headers=headers,timeout=40); r.raise_for_status()
        products=r.json().get('products',[])
        if not products: break
        records.extend(products)
    if not records: raise RuntimeError('Open Food Facts returned zero products.')
    rows=[]
    for p in records:
        nutr=p.get('nutriments') or {}
        try: nova=int(p.get('nova_group'))
        except (TypeError,ValueError): continue
        if nova not in (1,2,3,4): continue
        cats=p.get('categories_tags_en') or []
        row={'product':p.get('product_name') or 'Unnamed product','brand':p.get('brands') or 'Unknown','category':str(cats[-1]).replace('en:','').replace('-',' ').title() if cats else 'Uncategorized','nova_group':nova,'additives_n':p.get('additives_n')}
        for n in NUTRIENTS:
            key='energy-kcal_100g' if n=='energy_kcal' else n
            row[n]=nutr.get(key)
        rows.append(row)
    if not rows: raise RuntimeError('Products were retrieved, but none had valid NOVA groups.')
    return clean_data(pd.DataFrame(rows))

def normalize_uploaded(frame):
    df=frame.copy(); lower={str(c).strip().lower().replace(' ','_'):c for c in df.columns}; mapping={}
    for target,aliases in ALIASES.items():
        found=next((lower[a] for a in aliases if a in lower),None)
        if found is not None and found != target:
            df[target]=df[found]; mapping[target]=str(found)
        elif found is not None: mapping[target]=str(found)
    if 'nova_group' not in df.columns:
        raise ValueError('Could not identify NOVA column. Include a column named nova_group (values 1–4).')
    if 'product' not in df: df['product']=[f'Product {i+1}' for i in range(len(df))]
    if 'brand' not in df: df['brand']='Unknown'
    if 'category' not in df: df['category']='Uncategorized'
    for c in NUTRIENTS:
        if c not in df: df[c]=np.nan
    if 'additives_n' not in df: df['additives_n']=np.nan
    return clean_data(df),mapping

def clean_data(df):
    df=df.copy()
    for col in NUTRIENTS+['additives_n']:
        if col not in df: df[col]=np.nan
        df[col]=pd.to_numeric(df[col],errors='coerce')
        df.loc[df[col]<0,col]=np.nan
    df['nova_group']=pd.to_numeric(df['nova_group'],errors='coerce')
    df=df[df.nova_group.isin([1,2,3,4])].copy()
    df['nova_group']=df.nova_group.astype(int)
    df=df.drop_duplicates(subset=['product','brand','nova_group'])
    df=df.dropna(subset=NUTRIENTS,how='all')
    return df.reset_index(drop=True)

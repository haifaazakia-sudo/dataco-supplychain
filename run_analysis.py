from pathlib import Path
import zipfile, json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu, kruskal
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, precision_recall_curve)
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
import joblib

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT/'data_raw'/'DataCo_dataset_anonymized.zip'
CLEAN = ROOT/'data_clean'; OUT = ROOT/'analysis'; APP = ROOT/'app'
CLEAN.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True); APP.mkdir(exist_ok=True)
RANDOM_STATE = 42

# Load raw file directly from supplied archive
with zipfile.ZipFile(RAW_ZIP) as z:
    with z.open('DataCoSupplyChainDataset.csv') as f:
        raw = pd.read_csv(f, encoding='latin1')
    with z.open('DescriptionDataCoSupplyChain.csv') as f:
        dictionary_source = pd.read_csv(f, encoding='latin1')

# Parse order timestamp. The source records item lines, not unique orders.
raw['order_dt'] = pd.to_datetime(raw['order date (DateOrders)'], errors='coerce')
raw['shipping_dt'] = pd.to_datetime(raw['shipping date (DateOrders)'], errors='coerce')

# Audit and aggregate to one row per order.
order = raw.groupby('Order Id', as_index=False).agg(
    order_dt=('order_dt','first'), delivery_status=('Delivery Status','first'),
    late_risk_source=('Late_delivery_risk','first'),
    days_scheduled=('Days for shipment (scheduled)','first'),
    days_real=('Days for shipping (real)','first'),
    shipping_mode=('Shipping Mode','first'), market=('Market','first'),
    customer_segment=('Customer Segment','first'),
    sales_total=('Order Item Total','sum'), sales_field_sum=('Sales','sum'),
    order_quantity=('Order Item Quantity','sum'), item_count=('Order Item Id','count'),
    benefit_per_order=('Benefit per order','first'), order_status=('Order Status','first'),
    order_country=('Order Country','first'), order_region=('Order Region','first')
)
order['order_hour'] = order['order_dt'].dt.hour
order['order_weekday'] = order['order_dt'].dt.dayofweek
order['order_month'] = order['order_dt'].dt.month
order['order_year'] = order['order_dt'].dt.year
order['is_late'] = (order['delivery_status'] == 'Late delivery').astype(int)
order['is_cancelled'] = (order['delivery_status'] == 'Shipping canceled').astype(int)

# Source target audit: after removing canceled shipments, the source risk label and delivery status agree.
noncancel = order.loc[order['is_cancelled'].eq(0)].copy()
label_agreement = int((noncancel['late_risk_source'].astype(int) == noncancel['is_late']).sum())
label_n = len(noncancel)
# Actual duration comparison is used only as label validation, never as a predictor.
rule_agreement = int(((noncancel['days_real'] > noncancel['days_scheduled']).astype(int) == noncancel['is_late']).sum())

# Export clean order-level data and retain a clear audit log.
noncancel.to_csv(CLEAN/'dataco_orders_clean.csv', index=False)
order.to_csv(CLEAN/'dataco_orders_all_including_cancelled.csv', index=False)
log = pd.DataFrame([
 ('raw_item_rows',len(raw),'Baris item pada salinan sumber yang dianonimkan untuk distribusi'),
 ('removed_personal_columns',10,'Customer Email/Fname/Lname/Password/Street/Zipcode/City/State serta Latitude/Longitude dihapus dari salinan distribusi'),
 ('unique_orders',order['Order Id'].nunique(),'Agregasi berdasarkan Order Id'),
 ('cancelled_orders',int(order.is_cancelled.sum()),'Dikeluarkan dari target keterlambatan'),
 ('eligible_orders',len(noncancel),'Pesanan dengan status pengiriman yang dapat dinilai'),
 ('missing_order_datetime',int(order.order_dt.isna().sum()),'Tanggal pesanan gagal diparse'),
 ('duplicate_order_id_after_aggregation',int(order['Order Id'].duplicated().sum()),'Harus 0 setelah agregasi'),
 ('source_label_agreement',f'{label_agreement}/{label_n}','Late_delivery_risk vs Delivery Status pada non-cancelled'),
 ('duration_rule_agreement',f'{rule_agreement}/{label_n}','Days real > scheduled vs Delivery Status pada non-cancelled'),
],columns=['audit','value','explanation'])
log.to_csv(OUT/'cleaning_log.csv',index=False)

# Dictionary for variables used by the project
used = [
 ('Order Id','Identifier','ID pesanan; bukan fitur model','Kunci agregasi'),
 ('order_dt','Datetime','Waktu pemesanan','Sumber: order date (DateOrders)'),
 ('shipping_mode','Categorical','Mode pengiriman yang dipilih','Fitur'),
 ('order_hour','Integer (0-23)','Jam pemesanan','Fitur turunan dari order_dt'),
 ('order_weekday','Integer (0-6)','Hari pemesanan; Senin=0','Fitur turunan dari order_dt'),
 ('order_month','Integer (1-12)','Bulan pemesanan','Fitur turunan dari order_dt'),
 ('market','Categorical','Pasar tujuan','Fitur'),
 ('customer_segment','Categorical','Segmen pelanggan','Fitur'),
 ('days_scheduled','Hari','Durasi pengiriman yang dijanjikan','Fitur; diasumsikan tersedia saat konfirmasi'),
 ('sales_total','Mata uang dataset','Total Order Item Total seluruh item pada pesanan','Fitur; proksi nilai pesanan saat konfirmasi'),
 ('order_quantity','Unit','Jumlah kuantitas seluruh item','Fitur'),
 ('item_count','Item','Jumlah baris item pada pesanan','Fitur'),
 ('is_late','Biner','1 jika Delivery Status = Late delivery; 0 selainnya','Target; bukan fitur'),
 ('days_real','Hari','Durasi pengiriman aktual','Hanya audit/validasi label; dilarang sebagai fitur'),
 ('delivery_status','Kategori','Status pengiriman akhir','Hanya label/validasi; dilarang sebagai fitur'),
 ('late_risk_source','Biner','Label keterlambatan dari sumber','Audit label; bukan fitur'),
 ('shipping_dt','Datetime','Waktu pengiriman pada sumber','Informasi pascakonfirmasi; dilarang sebagai fitur'),
]
pd.DataFrame(used,columns=['variable','type','definition','role_and_source']).to_csv(CLEAN/'data_dictionary.csv',index=False)

# Descriptive statistics and confidence interval (Wilson)
n=len(noncancel); k=int(noncancel.is_late.sum()); p=k/n
z=1.959963984540054
den=1+z*z/n
center=(p+z*z/(2*n))/den
half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
ci_low,ci_high=center-half,center+half
summary=pd.DataFrame([
 ('Jumlah pesanan layak dianalisis',n),('Pesanan terlambat',k),('Pesanan tidak terlambat',n-k),
 ('Tingkat keterlambatan (%)',p*100),('CI95 bawah (%)',ci_low*100),('CI95 atas (%)',ci_high*100),
 ('Pesanan dibatalkan',int(order.is_cancelled.sum())),('Jumlah order unik',len(order)),
],columns=['indicator','value'])
summary.to_csv(OUT/'kpi_summary.csv',index=False)

# Statistical tests
stat_rows=[]
for col in ['shipping_mode','market','customer_segment']:
    tab=pd.crosstab(noncancel[col],noncancel.is_late)
    chi2,pv,dof,exp=chi2_contingency(tab)
    # Cramer's V
    v=np.sqrt(chi2/(tab.values.sum()*max(1,min(tab.shape)-1)))
    stat_rows.append((col,'Chi-square',chi2,dof,pv,v,'Cramers V'))
# Hour grouped into four operational periods for interpretable chi-square
noncancel['hour_band']=pd.cut(noncancel.order_hour,[-1,5,11,17,23],labels=['00-05','06-11','12-17','18-23'])
tab=pd.crosstab(noncancel.hour_band,noncancel.is_late)
chi2,pv,dof,exp=chi2_contingency(tab); v=np.sqrt(chi2/(tab.values.sum()*max(1,min(tab.shape)-1)))
stat_rows.append(('hour_band','Chi-square',chi2,dof,pv,v,'Cramers V'))
late_val=noncancel.loc[noncancel.is_late.eq(1),'sales_total']
nonlate_val=noncancel.loc[noncancel.is_late.eq(0),'sales_total']
u,pv=mannwhitneyu(late_val,nonlate_val,alternative='two-sided')
stat_rows.append(('sales_total','Mann-Whitney U',u,np.nan,pv,np.nan,'U statistic'))
stat=pd.DataFrame(stat_rows,columns=['variable','test','statistic','df','p_value','effect_size','effect_measure'])
stat.to_csv(OUT/'statistical_tests.csv',index=False)

# Segment rate tables
for col in ['shipping_mode','market','customer_segment','order_hour','hour_band']:
    grp=noncancel.groupby(col,observed=False).is_late.agg(n='size',late='sum',rate='mean').reset_index()
    grp['rate_pct']=grp.rate*100
    grp.to_csv(OUT/f'rate_by_{col}.csv',index=False)

# EDA charts
plt.rcParams.update({'figure.figsize':(8,4.8),'axes.titlesize':12,'axes.labelsize':10})
def savefig(name):
    plt.tight_layout(); plt.savefig(OUT/name,dpi=160,bbox_inches='tight'); plt.close()

rates=noncancel.groupby('shipping_mode').is_late.mean().sort_values(ascending=False)*100
ax=rates.plot(kind='bar'); ax.set_title('Tingkat keterlambatan menurut mode pengiriman'); ax.set_ylabel('Pesanan terlambat (%)'); ax.set_xlabel('Mode pengiriman'); ax.tick_params(axis='x',rotation=20); savefig('01_late_by_shipping_mode.png')
rates=noncancel.groupby('market').is_late.mean().sort_values(ascending=False)*100
ax=rates.plot(kind='bar'); ax.set_title('Tingkat keterlambatan menurut market'); ax.set_ylabel('Pesanan terlambat (%)'); ax.set_xlabel('Market'); ax.tick_params(axis='x',rotation=20); savefig('02_late_by_market.png')
rates=noncancel.groupby('customer_segment').is_late.mean().sort_values(ascending=False)*100
ax=rates.plot(kind='bar'); ax.set_title('Tingkat keterlambatan menurut segmen pelanggan'); ax.set_ylabel('Pesanan terlambat (%)'); ax.set_xlabel('Segmen pelanggan'); ax.tick_params(axis='x',rotation=15); savefig('03_late_by_segment.png')
rates=noncancel.groupby('order_hour').is_late.mean()*100
ax=rates.plot(kind='line',marker='o'); ax.set_title('Tingkat keterlambatan menurut jam pemesanan'); ax.set_ylabel('Pesanan terlambat (%)'); ax.set_xlabel('Jam pemesanan'); ax.set_xticks(range(0,24,2)); savefig('04_late_by_hour.png')
fig,ax=plt.subplots(); noncancel.boxplot(column='sales_total',by='is_late',ax=ax,showfliers=False); ax.set_title('Distribusi nilai pesanan menurut status keterlambatan'); ax.set_xlabel('Label (0=tidak terlambat, 1=terlambat)'); ax.set_ylabel('Total nilai item per pesanan'); fig.suptitle(''); savefig('05_order_value_boxplot.png')
counts=noncancel.is_late.value_counts().sort_index(); ax=counts.plot(kind='bar'); ax.set_title('Komposisi label keterlambatan'); ax.set_xlabel('Label (0=tidak terlambat, 1=terlambat)'); ax.set_ylabel('Jumlah pesanan'); ax.set_xticklabels(['Tidak terlambat','Terlambat'],rotation=0); savefig('06_target_distribution.png')

# Chronological holdout. All preprocessing is fitted inside pipelines on train only.
noncancel=noncancel.sort_values(['order_dt','Order Id']).reset_index(drop=True)
cut=int(len(noncancel)*0.8)
train=noncancel.iloc[:cut].copy(); test=noncancel.iloc[cut:].copy()
cat=['shipping_mode','market','customer_segment']
num=['order_hour','order_weekday','order_month','days_scheduled','sales_total','order_quantity','item_count']
features=cat+num
X_train,y_train=train[features],train.is_late
X_test,y_test=test[features],test.is_late
pre=ColumnTransformer([
 ('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat),
 ('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)
])
def make_pipe(model): return Pipeline([('prep',pre),('model',model)])
models={
 'Baseline mayoritas':make_pipe(DummyClassifier(strategy='most_frequent')),
 'Regresi Logistik':make_pipe(LogisticRegression(max_iter=1500,class_weight='balanced',random_state=RANDOM_STATE)),
 'Random Forest':make_pipe(RandomForestClassifier(n_estimators=120,min_samples_leaf=8,max_depth=14,class_weight='balanced_subsample',n_jobs=-1,random_state=RANDOM_STATE,max_features='sqrt'))
}
metric_rows=[]; fitted={}
for name,pipe in models.items():
    pipe.fit(X_train,y_train); fitted[name]=pipe
    pred=pipe.predict(X_test)
    if hasattr(pipe,'predict_proba'): score=pipe.predict_proba(X_test)[:,1]
    else: score=pred
    metric_rows.append((name,accuracy_score(y_test,pred),precision_score(y_test,pred,zero_division=0),recall_score(y_test,pred,zero_division=0),f1_score(y_test,pred,zero_division=0),roc_auc_score(y_test,score),average_precision_score(y_test,score)))
metrics=pd.DataFrame(metric_rows,columns=['model','accuracy','precision_late','recall_late','f1_late','roc_auc','average_precision'])
metrics.to_csv(OUT/'model_metrics.csv',index=False)

# Save final RF pipeline and test predictions
rf=fitted['Random Forest']; joblib.dump(rf,APP/'dataco_late_model.joblib')
score=rf.predict_proba(X_test)[:,1]; pred=(score>=0.5).astype(int)
tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
cm=pd.DataFrame([[tn,fp],[fn,tp]],index=['Aktual tidak terlambat','Aktual terlambat'],columns=['Prediksi tidak terlambat','Prediksi terlambat'])
cm.to_csv(OUT/'confusion_matrix_random_forest.csv')
# Prediction output uses order ID for traceability in internal project data; dashboard can filter.
predout=test[['Order Id','order_dt','shipping_mode','market','customer_segment','sales_total','days_scheduled']].copy()
predout['actual_late']=y_test.values; predout['risk_score']=score; predout['predicted_late_05']=pred
predout['priority_rank']=predout.risk_score.rank(method='first',ascending=False).astype(int)
predout.sort_values('risk_score',ascending=False).to_csv(OUT/'holdout_prediction_priority.csv',index=False)

# Permutation importance on test set (evaluation diagnostic, not causal)
perm_idx=X_test.sample(n=min(2500,len(X_test)),random_state=RANDOM_STATE).index
perm=permutation_importance(rf,X_test.loc[perm_idx],y_test.loc[perm_idx],n_repeats=3,random_state=RANDOM_STATE,scoring='average_precision',n_jobs=-1)
imp=pd.DataFrame({'feature':features,'importance_mean':perm.importances_mean,'importance_std':perm.importances_std}).sort_values('importance_mean',ascending=False)
imp.to_csv(OUT/'permutation_importance.csv',index=False)

# KMeans exploratory segmentation using order-time features only; fit scaler and KMeans on eligible orders.
cluster_cols=['days_scheduled','sales_total','order_quantity','item_count','order_hour']
cl=noncancel[cluster_cols].copy()
cl=cl.fillna(cl.median(numeric_only=True))
sc=StandardScaler(); zcl=sc.fit_transform(cl)
km=KMeans(n_clusters=3,random_state=RANDOM_STATE,n_init=10)
noncancel['cluster']=km.fit_predict(zcl)
cluster_profile=noncancel.groupby('cluster').agg(n=('Order Id','size'),late_rate=('is_late','mean'),avg_order_value=('sales_total','mean'),avg_scheduled_days=('days_scheduled','mean'),avg_items=('item_count','mean'),avg_hour=('order_hour','mean')).reset_index()
cluster_profile['late_rate_pct']=cluster_profile.late_rate*100
cluster_profile.to_csv(OUT/'cluster_profiles.csv',index=False)
noncancel[['Order Id','cluster','is_late']].to_csv(CLEAN/'order_cluster_labels.csv',index=False)
ax=cluster_profile.set_index('cluster').late_rate_pct.plot(kind='bar'); ax.set_title('Tingkat keterlambatan per cluster operasional'); ax.set_ylabel('Pesanan terlambat (%)'); ax.set_xlabel('Cluster'); ax.tick_params(axis='x',rotation=0); savefig('07_cluster_late_rate.png')

# Save model metadata and validation dates
meta={
 'random_state':RANDOM_STATE,'unit_of_analysis':'one row per Order Id','target':'is_late = 1 when Delivery Status == Late delivery; canceled orders excluded',
 'feature_columns':features,'forbidden_columns':['days_real','delivery_status','late_risk_source','shipping_dt','Days for shipping (real)','Delivery Status','Late_delivery_risk'],
 'split':'chronological 80% train / 20% test after sorting by order_dt then Order Id',
 'train_start':str(train.order_dt.min()),'train_end':str(train.order_dt.max()),'test_start':str(test.order_dt.min()),'test_end':str(test.order_dt.max()),
 'train_n':len(train),'test_n':len(test),'threshold':0.5,'model':'RandomForestClassifier n_estimators=120 min_samples_leaf=8 max_depth=14 class_weight=balanced_subsample'
}
(APP/'model_metadata.json').write_text(json.dumps(meta,indent=2))
# Store model evaluation summary for dashboard
metrics.to_json(APP/'model_metrics.json',orient='records',indent=2)
print('KPI',summary.to_dict('records'))
print('TEST PERIOD',meta['test_start'],meta['test_end'],'n',len(test))
print(metrics.to_string(index=False))
print('CM',tn,fp,fn,tp)
print('STAT',stat.to_string(index=False))
print('CLUSTERS',cluster_profile.to_string(index=False))
print('FEATURE IMPORTANCE',imp.to_string(index=False))

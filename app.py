from pathlib import Path
import json, joblib, pandas as pd, streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data_clean'/'dataco_orders_clean.csv'
PRED = ROOT/'analysis'/'holdout_prediction_priority.csv'
MODEL = ROOT/'app'/'dataco_late_model.joblib'
META = ROOT/'app'/'model_metadata.json'

st.set_page_config(page_title='DataCo | Risiko Keterlambatan', page_icon='📦', layout='wide')
st.title('Sistem Pendukung Keputusan Risiko Keterlambatan DataCo')
st.caption('Prototipe akademik — skor risiko membantu prioritas pemantauan, bukan kepastian keterlambatan.')

@st.cache_data
def load_data():
    d=pd.read_csv(DATA,parse_dates=['order_dt'])
    return d
@st.cache_resource
def load_model():
    return joblib.load(MODEL)
@st.cache_data
def load_predictions():
    p=pd.read_csv(PRED,parse_dates=['order_dt'])
    return p

try:
    df=load_data(); model=load_model(); meta=json.loads(META.read_text()); predictions=load_predictions()
except Exception as e:
    st.error(f'Data/model tidak dapat dimuat. Periksa struktur folder dan jalankan analysis/run_analysis.py terlebih dahulu. Detail: {e}')
    st.stop()

st.sidebar.header('Filter riwayat')
mode_options=['Semua']+sorted(df.shipping_mode.dropna().unique().tolist())
market_options=['Semua']+sorted(df.market.dropna().unique().tolist())
segment_options=['Semua']+sorted(df.customer_segment.dropna().unique().tolist())
mode=st.sidebar.selectbox('Mode pengiriman',mode_options)
market=st.sidebar.selectbox('Market',market_options)
segment=st.sidebar.selectbox('Segmen pelanggan',segment_options)
view=df.copy()
if mode!='Semua': view=view[view.shipping_mode==mode]
if market!='Semua': view=view[view.market==market]
if segment!='Semua': view=view[view.customer_segment==segment]
pview=predictions.copy()
if mode!='Semua': pview=pview[pview.shipping_mode==mode]
if market!='Semua': pview=pview[pview.market==market]
if segment!='Semua': pview=pview[pview.customer_segment==segment]

c1,c2,c3,c4=st.columns(4)
c1.metric('Pesanan pada filter',f'{len(view):,}')
c2.metric('Tingkat keterlambatan',f'{view.is_late.mean()*100:.2f}%' if len(view) else '—')
c3.metric('Pesanan terlambat',f'{int(view.is_late.sum()):,}')
c4.metric('Rentang data',f'{df.order_dt.min():%d-%m-%Y} – {df.order_dt.max():%d-%m-%Y}')

st.subheader('Pola historis')
col1,col2=st.columns(2)
with col1:
    bymode=view.groupby('shipping_mode').is_late.mean().mul(100).sort_values(ascending=False)
    st.bar_chart(bymode)
with col2:
    byhour=view.groupby('order_hour').is_late.mean().mul(100)
    st.line_chart(byhour)

st.subheader('Daftar prioritas pemantauan — data uji historis')
capacity=st.slider('Kapasitas pemantauan (persentase pesanan pada tampilan)',1,50,10)
# Use only the order-time feature columns listed in model metadata.
feature_cols=meta['feature_columns']
X=view[feature_cols]
ranked=pview[['Order Id','order_dt','shipping_mode','market','customer_segment','sales_total','days_scheduled','risk_score']].copy()
ranked=ranked.sort_values('risk_score',ascending=False)
limit=max(1,int(len(ranked)*capacity/100)) if len(ranked) else 0
ranked=ranked.head(limit)
ranked['prioritas']=ranked.risk_score.apply(lambda x:'Tinggi' if x>=.70 else ('Sedang' if x>=.40 else 'Rendah'))
ranked['order_dt']=ranked.order_dt.dt.strftime('%Y-%m-%d %H:%M')
st.caption(f'Menampilkan {len(ranked):,} pesanan dengan skor tertinggi dari {len(view):,} pesanan pada filter. Kapasitas adalah asumsi pengguna, bukan kapasitas aktual DataCo.')
st.dataframe(ranked, use_container_width=True, hide_index=True)

st.subheader('Simulasi prediksi pesanan baru')
st.write('Masukkan hanya informasi yang diasumsikan sudah tersedia saat pesanan dikonfirmasi. Jangan masukkan tanggal pengiriman aktual atau status akhir.')
with st.form('new_order'):
    a,b,c=st.columns(3)
    ship=a.selectbox('Mode pengiriman',sorted(df.shipping_mode.unique()))
    mkt=b.selectbox('Market',sorted(df.market.unique()))
    seg=c.selectbox('Segmen pelanggan',sorted(df.customer_segment.unique()))
    hour=a.number_input('Jam pemesanan',0,23,12)
    weekday=b.selectbox('Hari pemesanan (0=Senin, 6=Minggu)',list(range(7)),index=2)
    month=c.selectbox('Bulan pemesanan',list(range(1,13)),index=5)
    scheduled=a.number_input('Hari pengiriman yang dijanjikan',0,10,4)
    value=b.number_input('Nilai pesanan (satuan mengikuti dataset)',min_value=0.0,value=250.0,step=10.0)
    qty=c.number_input('Jumlah kuantitas',1,100,1)
    items=a.number_input('Jumlah baris item',1,100,1)
    market_override=st.text_input('Uji validasi market (opsional)',help='Kosongkan untuk menggunakan pilihan market di atas. Isi kategori tidak dikenal untuk melihat pesan validasi.')
    submitted=st.form_submit_button('Hitung skor risiko')
if submitted:
    if market_override.strip() and market_override.strip() not in set(df.market.unique()):
        st.error('Input tidak valid: market tidak ditemukan pada kategori pelatihan. Periksa ejaan atau pilih kategori yang tersedia.')
        st.stop()
    if market_override.strip():
        mkt=market_override.strip()
    row=pd.DataFrame([{'shipping_mode':ship,'market':mkt,'customer_segment':seg,'order_hour':hour,'order_weekday':weekday,'order_month':month,'days_scheduled':scheduled,'sales_total':value,'order_quantity':qty,'item_count':items}])
    score=float(model.predict_proba(row[feature_cols])[:,1][0])
    st.metric('Skor risiko model',f'{score*100:.1f}/100')
    if score>=.70: st.warning('Prioritas tinggi: tinjau kapasitas layanan dan rencana tindak lanjut.')
    elif score>=.40: st.info('Prioritas sedang: pantau sesuai kapasitas dan kondisi operasional.')
    else: st.success('Prioritas relatif rendah berdasarkan model; tetap ikuti SOP pemantauan.')
    st.caption('Skor predict_proba belum dikalibrasi secara khusus. Batas 0,40 dan 0,70 hanya kategori demonstrasi; kalibrasi dan persetujuan pengguna diperlukan sebelum penerapan.')

with st.expander('Catatan model dan validasi'):
    st.json(meta)
    st.write(pd.read_json(ROOT/'app'/'model_metrics.json'))
    st.warning('Data historis berakhir 31 Januari 2018. Performa tidak menjamin hasil pada periode saat ini. Uji pengguna dan validasi operasional belum dilakukan.')

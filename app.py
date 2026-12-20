from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

MODEL_PATH = Path(__file__).parent / "linear_model.pkl" # путь к файлу, где лежит модель

# загружаем и кэшируем модель 1 раз
@st.cache_resource()
def load_model():
    with open(MODEL_PATH, "rb") as f: #rb это читаем в бинарном режиме
     return pickle.load(f)

# выводим ошибку, если файла нет 
if not MODEL_PATH.exists():
    st.error("Нет файла linear_model.pkl. Сначала выполните ноутбук .")
    st.stop()

# загружаем модель и достаем значения 
model = load_model()
ridge = model['best_model']
ohe = model['ohe']
medians = model['medians']

# здесь просто числовые и категорильные списки
# полный список (features) неободим, чтобы при загрузке csv файла попали только те столбцы, на которых обучалась модель
num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
features = num_cols + cat_cols 

def predict_price(df):
   data = df.copy()
   for col in ['mileage', 'engine', 'max_power']:
      # оставляем в строке только число, если были какие-то еще единицы измерения
      if data[col].dtype == object:
         # убираем единицы измерения и to_numeric  переводит во float (ошибки пойдут в nan через coerce)
         data[col] = pd.to_numeric(data[col].astype(str).str.split().str[0], errors='coerce')
      data[num_cols] = data[num_cols].fillna(medians)
      data['seats'] = data['seats'].fillna(5).astype(int) # заполнили самым частым значением
      X = np.hstack((data[num_cols], ohe.transform(data[cat_cols]))) # кодируем катег. столбцы и склеиваем c числ.
      return ridge.predict(X)

st.title("Сколько стоит автомобиль")

# Здесь форма для  ввода всех знечений по всем столбцам, на которых модель обучалась
with st.form('car'):
   left, right = st.columns(2) # делим форму на 2 колонки
   with left:
      year = st.number_input("Год выпуска", 1990, 2025, 2017)
      km_driven = st.number_input("Пробег(км)", 0, 1_000_000, 50000)
      mileage = st.number_input('Расход топлива', 0.0, 50.0, 19.0)
      engine = st.number_input('Объем двигателя (сс)', 500.0, 5000.0, 1200.0)
      max_power = st.number_input('Мощность (bhp)', 20.0, 500.0, 82.0)
   with right:
      fuel = st.selectbox('Топливо', ['Diesel', 'Petrol', 'CNG', 'LPG'])
      seller_type = st.selectbox('Продавец', ['Individual', 'Dealer', 'Trustmark Dealer'])
      transmission = st.selectbox('Коробка передач', ['Manual', "Automatic"])
      owner = st.selectbox('Владелец', ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'])
      seats = st.selectbox('Число мест', [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
   submitted = st.form_submit_button('Предсказать') # кнопка отправки формы

 
if submitted:
    # собираем датафрейм из 1 строки
   car = pd.DataFrame([{                                     
      'year': year, 'km_driven': km_driven, 'mileage': mileage,
      'engine': engine, 'max_power':max_power, 'fuel': fuel,
      'seller_type': seller_type, 'transmission': transmission,
      'owner': owner, 'seats': seats,
   }])
   st.metric('Прогнозируемая цена', f'{predict_price(car)[0]:,.0f}') # достаем число из массива и считаем цену

st.subheader('Прогноз по CSV и графики EDA')
uploaded = st.file_uploader('Загрузите CSV', type='csv')
if uploaded is not None:
   batch = pd.read_csv(uploaded)
   # считаем прозноз по features и добавляем новый столбец
   batch['predicted_price'] = predict_price(batch[features]) 
   st.dataframe(batch.head(20), hide_index=True) # выводим без индексов
   # кнопка скачивания результата в csv, on_click позволяет не перезапускать все с 0
   st.download_button('Скачать прогнозы', batch.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv', on_click='ignore')

# здесь просто строим 2 графика по selling price и сгруппированной transmission
   if 'selling_price' in batch.columns:
      fig, ax = plt.subplots()
      batch['selling_price'].plot(kind='hist', bins=40, title='Распределение цены', ax=ax)
      st.pyplot(fig)

      fig2, ax2 = plt.subplots()
      batch.groupby('transmission')['selling_price'].mean().plot(kind='bar', title='Средняя цена по коробке передач', ax=ax2)
      st.pyplot(fig2)

# здесь строим график весом с названиями признаков
st.subheader('Веса модели')
names = num_cols + list(ohe.get_feature_names_out(cat_cols))
fig_w, ax_w = plt.subplots(figsize=(8,6))
pd.Series(ridge.coef_, index=names).sort_values().plot(kind='barh', ax=ax_w)
st.pyplot(fig_w)

# Код мне помогал писать ии-ассистент, постарался дать везде комментарии по основным моментам

   
   

      
   
   

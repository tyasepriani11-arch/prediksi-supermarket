
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Pengaturan halaman
st.set_page_config(
    page_title="Prediksi Penjualan Supermarket",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Prediksi Penjualan Supermarket")
st.write("Aplikasi Machine Learning menggunakan Random Forest Regression")

# Membaca dataset
@st.cache_data
def load_data():
    return pd.read_csv("Supermarket Sales Cleaned (1).csv")

# Membuat model
@st.cache_resource
def build_model():

    df = load_data()
    df = df.drop_duplicates().dropna()

    fitur = [
        'Branch', 'City', 'Customer type',
        'Gender', 'Product line', 'Unit price',
        'Quantity', 'Payment', 'Day', 'Month', 'Year'
    ]

    X = df[fitur]
    y = df['Total']

    kategori = X.select_dtypes(
        include=['object']
    ).columns.tolist()

    numerik = X.select_dtypes(
        include=['number']
    ).columns.tolist()

    preprocessing = ColumnTransformer([
        ('kategori',
         OneHotEncoder(handle_unknown='ignore'),
         kategori),

        ('numerik', 'passthrough', numerik)
    ])

    model = Pipeline([
        ('preprocessing', preprocessing),
        ('regresi', RandomForestRegressor(
            n_estimators=150,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model.fit(X_train, y_train)

    prediksi = model.predict(X_test)

    mae = mean_absolute_error(y_test, prediksi)
    rmse = np.sqrt(
        mean_squared_error(y_test, prediksi)
    )
    r2 = r2_score(y_test, prediksi)

    return df, model, mae, rmse, r2, fitur


df, model, mae, rmse, r2, fitur = build_model()

# Menu aplikasi
menu = st.sidebar.selectbox(
    "Pilih Menu",
    ["Dashboard", "Prediksi", "Evaluasi Model"]
)

# DASHBOARD
if menu == "Dashboard":

    st.header("Dashboard Penjualan")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Transaksi",
        len(df)
    )

    col2.metric(
        "Rata-rata Penjualan",
        f"{df['Total'].mean():,.2f}"
    )

    col3.metric(
        "Total Penjualan",
        f"{df['Total'].sum():,.2f}"
    )

    st.subheader("Data Penjualan")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Penjualan Berdasarkan Produk")

    grafik = df.groupby(
        'Product line'
    )['Total'].sum()

    st.bar_chart(grafik)


# PREDIKSI
elif menu == "Prediksi":

    st.header("Prediksi Total Penjualan")

    col1, col2 = st.columns(2)

    with col1:

        branch = st.selectbox(
            "Branch",
            sorted(df['Branch'].unique())
        )

        city = st.selectbox(
            "City",
            sorted(df['City'].unique())
        )

        customer = st.selectbox(
            "Customer Type",
            sorted(df['Customer type'].unique())
        )

        gender = st.selectbox(
            "Gender",
            sorted(df['Gender'].unique())
        )

        product = st.selectbox(
            "Product Line",
            sorted(df['Product line'].unique())
        )

        payment = st.selectbox(
            "Payment",
            sorted(df['Payment'].unique())
        )

    with col2:

        price = st.number_input(
            "Harga Satuan",
            min_value=0.01,
            value=float(df['Unit price'].median())
        )

        quantity = st.number_input(
            "Jumlah Barang",
            min_value=1,
            value=2
        )

        day = st.number_input(
            "Tanggal",
            min_value=1,
            max_value=31,
            value=15
        )

        month = st.number_input(
            "Bulan",
            min_value=1,
            max_value=12,
            value=6
        )

        year = st.number_input(
            "Tahun",
            min_value=2000,
            max_value=2100,
            value=int(df['Year'].mode()[0])
        )

    if st.button("Prediksi Sekarang"):

        data_baru = pd.DataFrame([{
            'Branch': branch,
            'City': city,
            'Customer type': customer,
            'Gender': gender,
            'Product line': product,
            'Unit price': price,
            'Quantity': quantity,
            'Payment': payment,
            'Day': day,
            'Month': month,
            'Year': year
        }], columns=fitur)

        hasil = model.predict(data_baru)[0]

        st.success("Prediksi berhasil!")

        st.metric(
            "Hasil Prediksi Total Penjualan",
            f"{hasil:,.2f}"
        )


# EVALUASI MODEL
elif menu == "Evaluasi Model":

    st.header("Evaluasi Model Machine Learning")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:,.3f}")
    col2.metric("RMSE", f"{rmse:,.3f}")
    col3.metric("R2 Score", f"{r2:.4f}")

    st.write("Evaluasi menggunakan 80% data training dan 20% data testing.")

    st.info(
        "MAE dan RMSE semakin kecil umumnya semakin baik. "
        "R2 semakin mendekati 1 umumnya semakin baik."
    )

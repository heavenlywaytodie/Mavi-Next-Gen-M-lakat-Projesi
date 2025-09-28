import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# CSV dosyalarını okuma
try:
    sales_df = pd.read_csv("Mavi Data Analytics Denim Fit Sales Analysis.csv", delimiter=';')
    products_df = pd.read_csv("Mavi Data Analytics Denim Fit Sales Analysis 2.csv", delimiter=';')
    print("Dosyalar başarıyla yüklendi.")
except FileNotFoundError:
    print("HATA: Dosyalardan biri bulunamadı. Lütfen dosya adlarını ve yollarını kontrol edin.")
    exit() # Dosya bulunamazsa programı sonlandır

# 1. Veri Tiplerini Kontrol Etme ve Dönüştürme
# Sales DataFrame
print("\n--- Sales DataFrame Temizliği ---")
print("Başlangıç veri tipleri:")
print(sales_df.info())

# Tarih sütununu datetime formatına dönüştürme
sales_df['Date'] = pd.to_datetime(sales_df['Date'], format='%d.%m.%Y', errors='coerce')

# Sayısal sütunları temizleme ve dönüştürme
# 'Amount', 'DiscountAmount', 'Quantity' sütunlarındaki virgülleri noktaya çevirip float yapma
for col in ['Amount', 'DiscountAmount', 'Quantity']:
    # Virgülü noktaya çevirerek ondalık ayracı sorunu çözme
    sales_df[col] = sales_df[col].astype(str).str.replace(',', '.', regex=True)
    # NaN değerleri 0 ile doldurma (bazı durumlarda boşluklar olabilir)
    sales_df[col] = pd.to_numeric(sales_df[col], errors='coerce').fillna(0)
    # İade işlemleri için 'Quantity' ve 'Amount' değerlerini düzeltme
    # 'ReturnFlag' 1 ise, değerler negatif olmalı.
    sales_df.loc[sales_df['ReturnFlag'] == 1, [col]] = -sales_df.loc[sales_df['ReturnFlag'] == 1, [col]]

# 'DiscountAmount' değerlerinin negatif olmaması gerektiği varsayıldı.
# Eğer indirimler negatifse (ek indirim gibi), bu satır gözden geçirilebilir.
sales_df['DiscountAmount'] = sales_df['DiscountAmount'].abs()

print("\nTemizleme sonrası Sales DataFrame veri tipleri ve ilk 5 satır:")
print(sales_df.info())
print(sales_df.head())

# Products DataFrame
print("\n--- Products DataFrame Temizliği ---")
print("Başlangıç veri tipleri:")
print(products_df.info())

# ProductCode sütunundaki boşlukları temizleme
products_df['ProductCode'] = products_df['ProductCode'].str.strip()

print("\nTemizleme sonrası Products DataFrame veri tipleri ve ilk 5 satır:")
print(products_df.info())
print(products_df.head())

# 2. Veri Kümelerini Birleştirme (Merge)
# Ortak anahtar sütun 'ProductCode' kullanılarak birleştirme
# Soldaki dataframe'de 'Sales' olduğu için 'left' join kullanıyoruz
merged_df = pd.merge(sales_df, products_df, on='ProductCode', how='left')

print("\n--- Birleştirilmiş (Merged) DataFrame ---")
print(merged_df.info())
print(merged_df.head())

# 3. Aykırı Değer ve Eksik Veri Kontrolü
# Eksik değerleri kontrol etme
print("\nBirleştirilmiş DataFrame'deki eksik değerler:")
print(merged_df.isnull().sum())

# 'SubCategoryClass' ve benzeri sütunlarda eksik veriler var.
# Bunları 'Bilinmiyor' veya uygun bir değerle doldurabiliriz.
merged_df[['SubCategoryClass', 'SubCategoryClassEN']] = merged_df[['SubCategoryClass', 'SubCategoryClassEN']].fillna('Bilinmiyor')

print("\nEksik değerler doldurulduktan sonra:")
print(merged_df.isnull().sum())

# 1. Genel Satış Trendleri Analizi
print("\n--- Genel Satış Trendleri Analizi ---")

# Aylık satış trendini hesaplamak için 'Date' sütunundan ay ve yıl türetme
merged_df['YearMonth'] = merged_df['Date'].dt.to_period('M')

# Aylık net satış miktarı ve tutarını hesaplama
monthly_sales = merged_df.groupby('YearMonth').agg(
    TotalQuantity=('Quantity', 'sum'),
    TotalAmount=('Amount', 'sum')
).reset_index()

# YearMonth sütununu çizim için string'e dönüştürme
monthly_sales['YearMonth'] = monthly_sales['YearMonth'].astype(str)

print("\nAylık Satış Trendi:")
print(monthly_sales)

# 2. Kategori Bazlı Analizler
print("\n--- Kategori Bazlı Analizler ---")

# a. En Çok Satan Denim Fit Tipleri (SubCategoryClassEN)
# SubCategoryClassEN'e göre toplam satış miktarını ve tutarını hesaplama
fit_sales = merged_df.groupby('SubCategoryClassEN').agg(
    TotalQuantity=('Quantity', 'sum'),
    TotalAmount=('Amount', 'sum')
).sort_values(by='TotalQuantity', ascending=False).reset_index()

print("\nEn Çok Satan Denim Fit Tipleri:")
print(fit_sales.head(10)) # İlk 10'u gösterelim

# b. İade Oranları
# Her bir 'SubCategoryClassEN' için toplam işlem sayısını ve iade sayısını bulma
return_rates = merged_df.groupby('SubCategoryClassEN').agg(
    TotalTransactions=('DocID', 'count'),
    ReturnedTransactions=('ReturnFlag', lambda x: (x == 1).sum())
).reset_index()

# İade oranını hesaplama
return_rates['ReturnRate'] = (return_rates['ReturnedTransactions'] / return_rates['TotalTransactions']) * 100

# İade oranına göre sıralama (en yüksekten en düşüğe)
return_rates = return_rates.sort_values(by='ReturnRate', ascending=False)

print("\nEn Yüksek İade Oranına Sahip Denim Fit Tipleri:")
print(return_rates.head(10))

# c. En Çok Satış Yapan Mağazalar
print("\n--- Mağaza Bazlı Performans Analizi ---")

# Mağaza koduna göre toplam satış tutarını hesaplama
store_sales = merged_df.groupby('StoreCode').agg(
    TotalAmount=('Amount', 'sum')
).sort_values(by='TotalAmount', ascending=False).reset_index()

print("\nEn Çok Satış Yapan Mağazalar:")
print(store_sales.head(10))

# d. En Çok Satan Ürünler
print("\n--- Ürün Bazlı Performans Analizi ---")

# Ürün koduna göre toplam satış miktarını hesaplama
product_sales = merged_df.groupby('ProductCode').agg(
    TotalQuantity=('Quantity', 'sum'),
    TotalAmount=('Amount', 'sum')
).sort_values(by='TotalQuantity', ascending=False).reset_index()

print("\nEn Çok Satan Ürünler:")
print(product_sales.head(10))

# e. İndirim Etkisini Analiz Etme
# İndirim uygulanan ve uygulanmayan işlemleri ayırma
# İndirim oranını hesaplama: (DiscountAmount / Amount) * 100
merged_df['DiscountRate'] = (merged_df['DiscountAmount'] / merged_df['Amount']) * 100
merged_df['HasDiscount'] = merged_df['DiscountAmount'] > 0

# İndirimli ve indirimsiz işlemlerin ortalama satış miktarını karşılaştırma
discount_effect = merged_df.groupby('HasDiscount').agg(
    AverageQuantity=('Quantity', 'mean'),
    AverageAmount=('Amount', 'mean')
)

print("\nİndirimli ve İndirimsiz İşlemlerin Ortalama Miktarı ve Tutarı:")
print(discount_effect)

# Çıktıları CSV dosyalarına kaydetme
try:
    monthly_sales.to_csv('monthly_sales.csv', index=False, sep=';', decimal=',')
    fit_sales.to_csv('fit_sales.csv', index=False, sep=';', decimal=',')
    return_rates.to_csv('return_rates.csv', index=False, sep=';', decimal=',')
    store_sales.to_csv('store_sales.csv', index=False, sep=';', decimal=',')
    product_sales.to_csv('product_sales.csv', index=False, sep=';', decimal=',')
    print("\nAnaliz çıktıları başarıyla CSV dosyalarına kaydedildi.")
    print("Artık bu dosyaları Power BI'a yükleyebilirsiniz.")
except Exception as e:
    print(f"HATA: Çıktılar CSV dosyasına kaydedilirken bir hata oluştu: {e}")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

df_angajati = pd.read_csv("angajati.csv", index_col=0)
df_comenzi = pd.read_csv("comenzi.csv", index_col=0)
df_produse = pd.read_csv("produse.csv", index_col=0)

df_comenzi['data'] = pd.to_datetime(df_comenzi['data'], dayfirst=True, errors='coerce')


lista_angajati = list()
lista_id = list()
for key, value in df_angajati.iterrows():
    lista_angajati.append(value['nume'])
    lista_id.append(key)
print("Lista angajati:", lista_angajati)

set_1 = set()
set_2 = set()

# Ne asigurăm că există destule elemente în listă pentru a evita IndexError
if len(lista_angajati) >= 5:
    set_1.add(lista_angajati[0])
    set_1.add(lista_angajati[2])
    set_1.add(lista_angajati[4])

    set_2.add(lista_angajati[0])
    set_2.add(lista_angajati[2])
    set_2.add(lista_angajati[3])

print('\nSet 1:', set_1)
print('Set 2:', set_2)
print('Rezultatul diferentei este: ', set_1.difference(set_2))
print('Rezultatul uniunii este: ', set_1.union(set_2))


dictionar_angajati = dict()
for i in range(len(lista_id)):
    id = lista_id[i]
    nume = lista_angajati[i]
    dictionar_angajati[id] = nume
print('\nDictionar angajati:', dictionar_angajati)


if len(dictionar_angajati) == 0:
    print('Nu exista angajati')
else:
    print('Exista angajati')


print('\n--- Afisare cu loc (linii 14-16, coloana pret) ---')
# Folosim .intersection pentru a evita erori în caz că ID-urile 14, 15, 16 nu există în DataFrame
linii_valide = df_comenzi.index.intersection([14, 15, 16])
if not linii_valide.empty:
    print(df_comenzi.loc[linii_valide, ['pret']])
else:
    print("ID-urile 14, 15 sau 16 nu au fost gasite.")

print('\n--- Afisare cu iloc (a 20-a comanda / indexul 20) ---')
if len(df_comenzi) > 20:
    print(df_comenzi.iloc[20])
else:
    print("DataFrame-ul are mai putin de 21 de randuri.")


curs_euro = 0.2
df_comenzi['pret'] = df_comenzi['pret'] * curs_euro
print('\nPreturi convertite in EUR (primele 5):')
print(df_comenzi['pret'].head(5))


print('\nNumar comenzi pe zilele saptamanii:')
week_df = df_comenzi.groupby(df_comenzi['data'].dt.day_name())['data'].count()
print(week_df)

def statistici_descriptive(df):
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    df_numeric = df.select_dtypes(include=numerics)

    assert (isinstance(df_numeric, pd.DataFrame))
    count = df_numeric.count()
    mean = df_numeric.mean()
    std = df_numeric.std()
    min = df_numeric.min()
    max = df_numeric.max()
    return pd.DataFrame(
        {
            'count': count,
            'mean': mean,
            'std': std,
            'min': min,
            'max': max
        }).transpose()

print('\n--- Statistici descriptive comenzi ---')
print(statistici_descriptive(df_comenzi))


print('\n--- Rezultat Right Join (Comenzi + Angajati) ---')
df_joined = df_comenzi.join(df_angajati, on='id_angajat', how='right')
print(df_joined.head(5))


date_grafic = df_comenzi.groupby(df_comenzi['data'].dt.day_name())['pret'].sum()


zile_ordonate = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
date_grafic = date_grafic.reindex(zile_ordonate).dropna()

if not date_grafic.empty:
    date_grafic.plot(kind='bar')
    plt.xticks(rotation=45)
    plt.title('Total tranzactii pe ziua saptamanii')
    plt.tight_layout()  # previne tăierea textului de pe axe
    plt.show()


print('\n--- Stergere randuri si coloane ---')

valori_drop = [18, 28, 35]
valori_valide_drop = [x for x in valori_drop if x in df_produse.index]
df_produse_nou = df_produse.drop(valori_valide_drop)
print(df_produse_nou.head(5))
print('\n')

if 'produs' in df_comenzi.columns:
    df_comenzi_nou = df_comenzi.drop('produs', axis=1)
    print(df_comenzi_nou.head(5))
else:
    print("Coloana 'produs' nu exista in df_comenzi.")


print('\nValori lipsa initiale in df_produse:')
print(df_produse.isna().sum())

df_produse = df_produse.fillna('Produs indisponibil')

print('\nValori lipsa dupa fillna in df_produse:')
print(df_produse.isna().sum())


try:
    df_clienti = pd.read_csv('inaltime.csv')

    reg = LinearRegression()
    x = df_clienti['inaltime'].values.reshape(-1, 1)
    y = df_clienti['greutate'].values
    reg.fit(x, y)

    b = (np.round(reg.intercept_, 2), np.round(reg.coef_[0], 2))
    print(f'\nEcuatia este : y = {b[0]} + {b[1]}*x')
    print(f'Valoarea coeficientului de determinatie este: {np.round(reg.score(x, y), 2)}')


    plt.figure()
    plt.scatter(x, y, color='blue', label='Date reale')
    y_pred = b[0] + b[1] * x
    plt.plot(x, y_pred, color="g", label='Dreapta de regresie')
    plt.xlabel('Inaltime')
    plt.ylabel('Greutate')
    plt.title('Regresie Liniara: Inaltime vs Greutate')
    plt.legend()
    plt.show()

except FileNotFoundError:
    print("\nFisierul 'inaltime.csv' nu a fost gasit. Segmentul de regresie a fost sarit.")

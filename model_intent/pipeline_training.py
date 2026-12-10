from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from feature_extraction import make_features, FEATURE_CONFIGS



# 1. MEMBUAT PIPELINE (Menggabungkan ekstraksi fitur dengan algoritma Logistic Regression.)
def buat_pipeline(kind, keywords=None, C=10, kw_weight=1.0):

    model = Pipeline([
        ('fitur', make_features(kind, keywords, kw_weight)),
        ('classifier', LogisticRegression(
            C=C,
            max_iter=2000
        ))
    ])

    return model



# 2. CROSS VALIDATION (Membagi data training menjadi beberapa fold dengan proporsi kelas yang seimbang.)
def buat_cv(n_splits=5):
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )


# 3. EVALUASI  (Mengukur performa model menggunakan Macro F1 pada CV, TEST, dan TEST_INDEPENDEN.)
def evaluasi(kind, X_train, y_train, X_test, y_test,
             X_independent, y_independent,
             keywords=None, cv=None, C=10, kw_weight=1.0):

    if cv is None:
        cv = buat_cv()

    model = buat_pipeline(kind, keywords, C, kw_weight)

    # Evaluasi Cross Validation pada TRAIN
    pred_cv = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv
    )

    cv_f1 = f1_score(
        y_train,
        pred_cv,
        average='macro'
    )

    # Training menggunakan seluruh data TRAIN
    model.fit(X_train, y_train)

    # Evaluasi pada TEST
    pred_test = model.predict(X_test)

    test_f1 = f1_score(
        y_test,
        pred_test,
        average='macro'
    )

    # Evaluasi pada TEST_INDEPENDEN
    pred_independent = model.predict(X_independent)

    independent_f1 = f1_score(
        y_independent,
        pred_independent,
        average='macro'
    )

    return {
        'model': model,
        'CV_F1': cv_f1,
        'TEST_F1': test_f1,
        'INDEP_F1': independent_f1
    }



# 4. MEMBANDINGKAN KONFIGURASI A-F (Membandingkan konfigurasi fitur A-F untuk mengetahui fitur dengan performa terbaik.)
def bandingkan_model(X_train, y_train, X_test, y_test,
                     X_independent, y_independent,
                     keywords=None, n_splits=5, C=10):

    cv = buat_cv(n_splits)
    hasil = {}

    for fitur in FEATURE_CONFIGS:

        # F membutuhkan daftar keyword
        if fitur == "F_E+keyword" and not keywords:
            print(f"{fitur} dilewati: keywords belum tersedia")
            continue

        hasil[fitur] = evaluasi(
            kind=fitur,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            X_independent=X_independent,
            y_independent=y_independent,
            keywords=keywords,
            cv=cv,
            C=C
        )

        print(f"Selesai mengevaluasi: {fitur}")

    return hasil



# 5. HYPERPARAMETER TUNING (Mencari nilai C terbaik pada Logistic Regression berdasarkan hasil Cross Validation.)
def cari_C(kind, X_train, y_train, X_test, y_test,
           X_independent, y_independent,
           keywords=None, daftar_C=(0.1, 0.3, 1, 3, 10, 30, 100),
           n_splits=5, tol=0.01, kw_weight=1.0):
    """Coba beberapa nilai C pada satu konfigurasi fitur.

    C dipilih dari CV_F1 (di TRAIN): ambil C terkecil yang CV_F1-nya
    masih dalam `tol` dari CV_F1 tertinggi (model paling sederhana yang
    setara). TEST dan INDEP hanya dilaporkan, tidak dipakai memilih.
    """
    import pandas as pd

    cv = buat_cv(n_splits)
    baris = []

    for C in daftar_C:
        hasil = evaluasi(kind, X_train, y_train, X_test, y_test,
                         X_independent, y_independent,
                         keywords=keywords, cv=cv, C=C, kw_weight=kw_weight)
        baris.append({'C': C, 'CV_F1': hasil['CV_F1'],
                      'TEST_F1': hasil['TEST_F1'], 'INDEP_F1': hasil['INDEP_F1']})

    tabel = pd.DataFrame(baris)

    # pilih dari nilai yang belum dibulatkan
    cv_max = tabel['CV_F1'].max()
    c_terbaik = tabel.loc[tabel['CV_F1'] >= cv_max - tol, 'C'].min()

    return tabel.round(3), c_terbaik
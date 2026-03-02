# E-Commerce Klientu Pirkimo Elgsenos Prognoze

Modelis prognozuoja klientu pasitenkinimo lygi (Satisfied/Neutral/Unsatisfied) remiantis pirkimo istorija ir demografiniais duomenimis.

Saltinis: https://www.kaggle.com/datasets/uom190346a/e-commerce-customer-behavior-dataset

Paleidimas: pip install numpy pandas matplotlib seaborn scikit-learn openpyxl joblib, tada cd lab2, python purchase_prediction.py


## 1. Duomenu Paruosimas

NaN ir duplikatu pasalinimas. Customer ID pasalintas. Gender koduotas su LabelEncoder (binary, todel ok). City ir Membership Type koduoti su one-hot encoding (pd.get_dummies) nes tai nominal kintamieji - nera tvarkos tarp ju. Skaitiniai pozymiai normalizuoti su StandardScaler.


## 2. Duomenu Analize

Klases pasiskirsciusios tolygiai: Satisfied (~125), Unsatisfied (~115), Neutral (~107).

Jaunesni klientai (27-31) dazniausiai patenkinti, vyresni (35-43) - nepatenkinti.

Patenkinti klientai isleidzia daugiausiai (~800-1500), nepatenkinti maziausia (~450-730).

Total Spend, Items Purchased ir Average Rating stipriai koreliuoja tarpusavyje (0.92-0.97).

Gold nariai beveik visi patenkinti. Bronze - Neutral arba Unsatisfied.

Lytis neitakoja pasitenkinimo.

Hipotezes: Gold naryte = pasitenkinimas. Jaunesni klientai labiau patenkinti. Didesnis isleidimas = aukstesnis pasitenkinimas. Lytis neturi reiksmes.


## 3. Modeliu Kurimas

Logistine Regresija (C: 0.1, 1.0, 10.0), Atsitiktiniai Miskai (n_estimators: 100/200, max_depth: 10/20/None), MLP Neuroninis Tinklas (hidden_layers: (64,32)/(128,64), alpha: 0.0001/0.001). Visi optimizuoti su GridSearchCV.


## 4. Modeliu Vertinimas

Logistine Regresija - Accuracy: 1.0, Precision: 1.0, Recall: 1.0, F1: 1.0, AUC: 1.0
Atsitiktiniai Miskai - Accuracy: 1.0, Precision: 1.0, Recall: 1.0, F1: 1.0, AUC: 1.0
MLP Neuroninis Tinklas - Accuracy: 0.9714, Precision: 0.9738, Recall: 0.9714, F1: 0.9715, AUC: 1.0

Duomenu rinkinio reiksmes labai aisku atsiskiriamos tarp klasiu, todel LR ir RF pasieke 100% tiksluma. MLP 97% - neuroninis tinklas reikalauja daugiau duomenu.

Svarbiausi pozymiai: Total Spend ir Days Since Last Purchase. Gender neitakoja.

Vizualizacijos issaugotos plots/ aplanke.

Duomenu rinkinys biski per mazas kad atrinkti geriausia modeli nes jie visi 3 labai geri tokiem duomenim, tik MLP nukentejo nes MLP nera skirti maziem duomenim o atrinkti geriausia modeli bei jo hyperparameters optimizuoti neapsimoka siem duomenim.

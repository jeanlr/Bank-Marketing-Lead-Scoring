# %%
## Importando as bibliotecas
import statsmodels.api as sm
import random
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder
import warnings
import sys
sys.path.append(r'/home/jean/projetos/bank-marketing/global/')
from util import *
warnings.filterwarnings("ignore")
random.seed(42)
# %%
## Lendo os dados
df = pd.read_excel('../data/data.xlsx')
df['emp.var.rate'] = df['emp.var.rate'].astype(str)

df.shape

df.head()
# %%
## Verificando os metadados
metadados = generate_metadata(df,
                                              ids=[''],
                                              targets=['y'],
                                              orderby = 'CARDINALIDADE')
metadados
# %%
## Split dos dados


abt = df.drop(columns=['y'])
target = df.y

X_train, X_test, y_train, y_test = train_test_split(abt,target,test_size=0.3,random_state=0)

abt_treino = pd.concat((X_train,y_train),axis=1)
abt_test = pd.concat((X_test,y_test),axis=1)


# %%
## Dataprep e Feature Selection
new_abt_treino, new_abt_teste, prep_objects = dataprep(X_train, X_test, y_train)
rf = RandomForestClassifier(
    random_state=0,
    class_weight='balanced',
    max_depth=3,
    min_samples_split=15,
    n_estimators=50
)

rf.fit(new_abt_treino, y_train)

feat_imp = pd.DataFrame({
    'Feature': new_abt_treino.columns,
    'Importance': rf.feature_importances_
})

features_rl = feat_imp.sort_values(by='Importance', ascending=False).head(20).Feature.tolist()

features_rl = features_rl + ['y']
features_rl
# %%

##Salvar lista em um arquivo .pkl
with open('../artifacts/features_reg_log.pkl', 'wb') as f:pickle.dump(features_rl, f)


# %%
abt_treino_01 = abt_treino[features_rl]
abt_treino_01.tail(20)
# %%

abt_test_01 = abt_test[features_rl]
abt_test_01.head()


# %%
## Impute missing


abt_treino_02, means = fillna_numeric(abt_treino_01)

with open('../artifacts/prd_fillna_reg_log.pkl', 'wb') as f:
  pickle.dump(means, f)


with open('../artifacts/prd_fillna_reg_log.pkl', 'rb') as f:
  loaded_means = pickle.load(f)



abt_test_02 = fillna_num_prod(abt_test_01, loaded_means)
abt_test_02.shape

# %%


abt_treino_03, modes = fillna_categorical(abt_treino_02)

with open('../artifacts/prd_fillna_categorical_rl.pkl', 'wb') as f:
  pickle.dump(modes, f)
  
with open('../artifacts/prd_fillna_categorical_rl.pkl', 'rb') as f:
  loaded_modes = pickle.load(f)
  

abt_test_03 = fillna_catg_prod(abt_test_02, loaded_modes)
abt_test_03.shape



# %%
## Verificando linearidade com a Log Odds


r2_df = calculate_r2_for_logodds_with_grid(
    abt_treino_03,
    list(abt_treino_03.drop(columns='y').columns),
    target='y',
    threshold=1.0,
    ncols=3
)


# %%
r2_df


# %%
##Categorização
##Categorizar as variáveis que estão não apresentaram comportamento linear com a log da odds
variaveis_continuas = r2_df[r2_df['Feat Eng'] == 'Usar como contínua']['Variable'].tolist()
categorize_vars = r2_df[r2_df['Feat Eng'] == 'Categorizar']['Variable'].tolist()

categorize_vars



# %%
# Verificar cardinalidade dessas variáveis
df =  generate_metadata_v2(abt_treino_03[categorize_vars])


# %%


# Analizar essas variáveis (variaveis_categorizar) que contém baixa cardinalidade (menor ou igual a 20) e verificar se há ordenação entre as categorias
ordinais = df[df.cardinalidade <= 20].nome_variavel.to_list()

with open("../artifacts/categorize_ordinais.pkl", "wb") as f:
    pickle.dump(ordinais, f)

for var in ordinais:
    result = analyze_variable(abt_treino_03, var, "y")

# %%
## Apenas variáveis numéricas
categorize_vars_numeric = [
    col for col in categorize_vars
    if (
        col in abt_treino.columns 
        and pd.api.types.is_numeric_dtype(abt_treino[col])
        and col not in ordinais
    )
]
with open('../artifacts/categorize_vars_numeric.pkl', 'wb') as f:
    pickle.dump(categorize_vars_numeric, f)
    
categorize_vars_numeric

# %%
numeric_var = 'duration'
result = categorize_with_decision_tree(abt_treino_03, n_categories=3, target='y', numeric_var=numeric_var)
df1_treino = apply_tree_bins(abt_treino_03, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_duration.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df1_teste = apply_tree_bins(abt_test_03, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result



# %%
numeric_var = 'cons.conf.idx'
result = categorize_with_decision_tree(df1_treino, n_categories=2, target='y', numeric_var=numeric_var)
df2_treino  = apply_tree_bins(df1_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_cons.conf.idx.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df2_teste  = apply_tree_bins(df1_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result


# %%
numeric_var = 'age'
result = categorize_with_decision_tree(df2_treino, n_categories=2, target='y', numeric_var=numeric_var)
df3_treino  = apply_tree_bins(df2_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_age.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df3_teste  = apply_tree_bins(df2_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result


# %%
numeric_var = 'campaign'
result = categorize_with_decision_tree(df3_treino, n_categories=3, target='y', numeric_var=numeric_var)
df4_treino  = apply_tree_bins(df3_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_campaign.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df4_teste  = apply_tree_bins(df3_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result

# %%
numeric_var = 'euribor3m'
result = categorize_with_decision_tree(df4_treino, n_categories=3, target='y', numeric_var=numeric_var)
df5_treino  = apply_tree_bins(df4_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_euribor3m.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df5_teste  = apply_tree_bins(df4_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result

# %%
numeric_var = 'pdays'
result = categorize_with_decision_tree(df5_treino, n_categories=2, target='y', numeric_var=numeric_var)
df6_treino  = apply_tree_bins(df5_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_pdays.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df6_teste  = apply_tree_bins(df5_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result

# %%
numeric_var = 'cons.price.idx'
result = categorize_with_decision_tree(df6_treino, n_categories=2, target='y', numeric_var=numeric_var)
df7_treino  = apply_tree_bins(df6_treino, result, numeric_var=numeric_var)

# Salva result + nome da variável
with open(f'../artifacts/tree_bins_{numeric_var}.pkl', 'wb') as f:
    pickle.dump({'result': result, 'numeric_var': numeric_var}, f)

print(f"✅ Modelo de binning salvo em ../artifacts/tree_bins_{numeric_var}.pkl")

# Carrega o arquivo .pkl
with open('../artifacts/tree_bins_cons.price.idx.pkl', 'rb') as f:
    data = pickle.load(f)

result = data['result']
numeric_var = data['numeric_var']

df7_teste  = apply_tree_bins(df6_teste, result, numeric_var=numeric_var)
print(f"✅ Modelo de binning aplicado no teste tree_bins_{numeric_var}.pkl")

result
# %%
## Ajuste no tipo de variável
lista_onehot = [variavel for variavel in df7_treino.columns if variavel.startswith('TFT_')]
for var in lista_onehot:
  df7_treino[var] = df7_treino[var].astype(float)
  df7_teste[var] = df7_teste[var].astype(float)


# %%
with open("../artifacts/categorize_ordinais.pkl", "rb") as f:
    ordinais = pickle.load(f)
    
lista_onehot = lista_onehot + ordinais



lista_onehot
# %%
df7_treino[lista_onehot]

# %%
## One-Hot Encoding
X = df7_treino.drop(axis=1,columns=['y'])

print('Lista de vars para OneHot Encoding: ',lista_onehot)

# Instanciando o encoder
encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore',dtype=np.int32)
# Aplicando o one-hot encoding
encoded_data = encoder.fit_transform(df7_treino[lista_onehot])
encoded_cols = encoder.get_feature_names_out(lista_onehot)
encoded_df = pd.DataFrame(encoded_data, columns=encoded_cols, index=df7_treino.index)

df_train_03 = pd.concat([df7_treino.drop(lista_onehot, axis=1), encoded_df], axis=1)

# Salva o encoder e a lista de colunas em um arquivo .pkl
data_to_serialize = {
    'encoder': encoder,
    'columns': lista_onehot
}

with open('../artifacts/onehot_encoder.pkl', 'wb') as f:
    pickle.dump(data_to_serialize, f)

print("✅ Encoder salvo em ../artifacts/onehot_encoder.pkl")

# %%
with open('../artifacts/onehot_encoder.pkl', 'rb') as f:
    saved = pickle.load(f)

encoder = saved['encoder']
lista_onehot = saved['columns']


encoded_data_test = encoder.transform(df7_teste[lista_onehot])
encoded_cols_test = encoder.get_feature_names_out(lista_onehot)
encoded_df_test = pd.DataFrame(encoded_data_test, columns=encoded_cols_test, index=df7_teste.index)

df7_teste = pd.concat([df7_teste.drop(lista_onehot, axis=1), encoded_df_test], axis=1)

X = df_train_03.drop(axis=1,columns=['y'])

lista_features_rl = list(X.columns)




# %%
lista_features_rl
# %%
model, scorecard = logistic_regression_with_scorecard(df_train_03, 'y', lista_features_rl)
scorecard
# %%

lista = pd.DataFrame(scorecard[scorecard['P-Value'] <= 0.05].reset_index()).rename(columns={'index':'variable'}).variable.to_list()
try:
    lista.remove('const')
except:
    pass
lista = lista[:18] # 23

with open('../artifacts/lista_scorecard_reg_log.pkl', 'wb') as f:
    pickle.dump(lista, f)

print("✅ lista_scorecard_reg_log.pkl salvo com sucesso!")

with open('../artifacts/lista_scorecard_reg_log.pkl', 'rb') as f:
    lista = pickle.load(f)

abt_new = df_train_03[lista]
abt_new = pd.concat((abt_new,y_train),axis=1)
abt_test_new = df7_teste[lista]
abt_test_new = pd.concat((abt_test_new,y_test),axis=1)

model, scorecard = logistic_regression_with_scorecard(abt_new, 'y', abt_new.drop(columns='y').columns.to_list())
scorecard

# %%
abt_train_t01 = abt_new.drop(columns='y').copy()
abt_teste_t01 = abt_test_new.drop(columns='y').copy()

abt_train_t01['const'] = 1.0
abt_teste_t01['const'] = 1.0

abt_train_t01['Score_1'] = model.predict(abt_train_t01).round(4)
abt_teste_t01['Score_1'] = model.predict(abt_teste_t01).round(4)

abt_train_t01['Score_0'] = 1 - abt_train_t01['Score_1']
abt_teste_t01['Score_0'] = 1 - abt_teste_t01['Score_1']

abt_train_t01 = pd.concat((abt_train_t01,y_train),axis=1)
abt_teste_t01 = pd.concat((abt_teste_t01,y_test),axis=1)
# %%


metrics, ord_score_train, ord_score_test = calculate_metrics_rl(abt_train_t01, abt_teste_t01, 'Score_1', 'Score_0', 'y', bins=8)
metrics


# %%
ord_score_train

#%%
ord_score_test
# %%

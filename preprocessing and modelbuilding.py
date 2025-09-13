# Import necessary libraries
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support



# %%



# Load the dataset
a1 = pd.read_excel("case_study1.xlsx")
a2 = pd.read_excel("case_study2.xlsx")




df1 = a1.copy()
df2 = a2.copy()
# %%


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)  # Optional: prevents line wrapping

null_perc = df1.eq(-99999).mean() * 100
print(null_perc)

null_perc = df2.eq(-99999).mean() * 100
print(null_perc)

# %%


# Remove nulls
df1 = df1.loc[df1['Age_Oldest_TL'] != -99999]




columns_to_be_removed = []

for i in df2.columns:
    if df2.loc[df2[i] == -99999].shape[0] > 10000:
        columns_to_be_removed .append(i)



df2 = df2.drop(columns_to_be_removed, axis =1)


df2 = df2.loc[~(df2 == -99999).any(axis=1)]



# Checking common column names
common_cols = df1.columns.intersection(df2.columns)
print(common_cols)




# Merge the two dataframes, inner join so that no nulls are present
df = pd.merge ( df1, df2, how ='inner',on = ['PROSPECTID'] )

# %%


# check how many columns are categorical
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
categorical_cols = list(categorical_cols)
categorical_cols.pop(-1)
print(categorical_cols)

# Chi-square test
for i in ['MARITALSTATUS', 'EDUCATION', 'GENDER', 'last_prod_enq2', 'first_prod_enq2']:
    chi2, pval, _, _ = chi2_contingency(pd.crosstab(df[i], df['Approved_Flag']))
    print(i, '---', pval)


# Since all the categorical features have pval <=0.05, we will accept all
print(df.dtypes)

# VIF for numerical columns
#it will select columns with types like int64, float64, int32, float32, etc.—all numeric.
exclude = ['PROSPECTID', 'Approved_Flag']
numeric_columns = [col for col in df.select_dtypes(include='number').columns if col not in exclude]
print(numeric_columns)

      

# VIF sequentially check
# vif_data = df[numeric_columns]
# total_columns = vif_data.shape[1]
# columns_to_be_kept = []
# column_index = 0

# for i in range (0,total_columns):
    
#     vif_value = variance_inflation_factor(vif_data, column_index)
#     print (column_index,'---',vif_value)
    
#     if vif_value <= 6:
#         columns_to_be_kept.append(numeric_columns[i])
#         column_index = column_index+1
#     else:
#         vif_data = vif_data.drop([numeric_columns[i]], axis=1)
        
        

vif_data = df[numeric_columns]


def sequential_vif_selection(df, numeric_columns, threshold=6):
    vif_data = df[numeric_columns].copy()
    columns_to_be_kept = []
    i = 0
    # Note: we must update column count after each drop
    while i < vif_data.shape[1]:
        vif_value = variance_inflation_factor(vif_data.values, i)
        print(vif_data.columns[i], '--', vif_value)
        if vif_value <= threshold:
            columns_to_be_kept.append(vif_data.columns[i])
            i += 1
        else:
            print(f"Dropping column {vif_data.columns[i]} with VIF {vif_value:.2f}")
            vif_data = vif_data.drop(vif_data.columns[i], axis=1)
            # Don't increment i, since next column shifts up
    print("Columns kept (sequential):", columns_to_be_kept)
    return columns_to_be_kept

columns_to_be_kept = sequential_vif_selection(vif_data,numeric_columns ,6)





# check Anova for columns_to_be_kept 
from scipy.stats import f_oneway

columns_to_be_kept_numerical = []

grouped = df.groupby('Approved_Flag')
for col in columns_to_be_kept:
    groups = grouped[col].apply(list)
    #print(groups)
    
    # groups is now a Series with each group as a list of values for that column
    f_statistic, p_value = f_oneway(*groups)
    if p_value <= 0.05:
        columns_to_be_kept_numerical.append(col)




# for i in columns_to_be_kept:
#     a = list(df[i])  
#     b = list(df['Approved_Flag'])  
    
#     group_P1 = [value for value, group in zip(a, b) if group == 'P1']
#     group_P2 = [value for value, group in zip(a, b) if group == 'P2']
#     group_P3 = [value for value, group in zip(a, b) if group == 'P3']
#     group_P4 = [value for value, group in zip(a, b) if group == 'P4']

#     print(group_P1[:5],group_P2[:5],group_P3[:5],group_P4[:5],sep='\n')
#     break
#     f_statistic, p_value = f_oneway(group_P1, group_P2, group_P3, group_P4)

#     if p_value <= 0.05:
#         columns_to_be_kept_numerical.append(i)




# feature selection is done for cat and num features

# %%




# listing all the final features
features = columns_to_be_kept_numerical + categorical_cols
df = df[features + ['Approved_Flag']]






# Label encoding for the categorical features
['MARITALSTATUS', 'EDUCATION', 'GENDER' , 'last_prod_enq2' ,'first_prod_enq2']



df['MARITALSTATUS'].unique()    
df['EDUCATION'].unique()
df['GENDER'].unique()
df['last_prod_enq2'].unique()
df['first_prod_enq2'].unique()



# Ordinal feature -- EDUCATION
# SSC            : 1
# 12TH           : 2
# GRADUATE       : 3
# UNDER GRADUATE : 3
# POST-GRADUATE  : 4
# OTHERS         : 1
# PROFESSIONAL   : 3


# Others has to be verified by the business end user 
education_map = {
    'SSC': 1,
    '12TH': 2,
    'GRADUATE': 3,
    'UNDER GRADUATE': 3,
    'POST-GRADUATE': 4,
    'OTHERS': 1,
    'PROFESSIONAL': 3
}

df['EDUCATION'] = df['EDUCATION'].map(education_map)

# df.loc[df['EDUCATION'] == 'SSC',['EDUCATION']]              = 1
# df.loc[df['EDUCATION'] == '12TH',['EDUCATION']]             = 2
# df.loc[df['EDUCATION'] == 'GRADUATE',['EDUCATION']]         = 3
# df.loc[df['EDUCATION'] == 'UNDER GRADUATE',['EDUCATION']]   = 3
# df.loc[df['EDUCATION'] == 'POST-GRADUATE',['EDUCATION']]    = 4
# df.loc[df['EDUCATION'] == 'OTHERS',['EDUCATION']]           = 1
# df.loc[df['EDUCATION'] == 'PROFESSIONAL',['EDUCATION']]     = 3




df['EDUCATION'].value_counts()
df['EDUCATION'] = df['EDUCATION'].astype(int)
df.info()



df_encoded = pd.get_dummies(df, columns=['MARITALSTATUS','GENDER', 'last_prod_enq2' ,'first_prod_enq2'], dtype=int,drop_first=True)


df_encoded.info()
k = df_encoded.describe()


# %%
# Machine Learing model fitting

# Data processing

# 1. Random Forest

y = df_encoded['Approved_Flag']
x = df_encoded. drop ( ['Approved_Flag'], axis = 1 )




x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)





rf_classifier = RandomForestClassifier(n_estimators = 200, random_state=42)





rf_classifier.fit(x_train, y_train)



y_pred = rf_classifier.predict(x_test)

    

from sklearn.metrics import classification_report

rf_report = classification_report(y_test, y_pred, target_names=['p1', 'p2', 'p3', 'p4'])
print(rf_report)
# %%




# 2. xgboost

import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

xgb_classifier = xgb.XGBClassifier(objective='multi:softmax',  num_class=4)



y = df_encoded['Approved_Flag']
x = df_encoded. drop ( ['Approved_Flag'], axis = 1 )


label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=0.2, random_state=42)




xgb_classifier.fit(x_train, y_train)
y_pred = xgb_classifier.predict(x_test)

xg_report = classification_report(y_test, y_pred, target_names=['p1', 'p2', 'p3', 'p4'])
print(xg_report)



# %%



# 3. Decision Tree
from sklearn.tree import DecisionTreeClassifier


y = df_encoded['Approved_Flag']
x = df_encoded. drop ( ['Approved_Flag'], axis = 1 )

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


dt_model = DecisionTreeClassifier(max_depth=20, min_samples_split=10)
dt_model.fit(x_train, y_train)
y_pred = dt_model.predict(x_test)

dt_report = classification_report(y_test, y_pred, target_names=['p1', 'p2', 'p3', 'p4'])
print(dt_report)

# %%


#hyperparamtere tuning

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV



param_grid = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.05, 0.1, 0.2,0.4],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'gamma': [0, 0.1, 0.5, 1.0],
    'reg_alpha': [0, 0.01, 0.1, 1]
}

def xgb_hyperparameter_tuning_with_report(X, y, param_grid,cv=3):


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    num_class = len(set(y))
    xgb_model = xgb.XGBClassifier(objective='multi:softmax', num_class=num_class)

    random_search = RandomizedSearchCV(
     estimator=xgb_model,
     param_distributions=param_grid,
     n_iter=100,  # Try 50 random combinations
     cv=3,
     n_jobs=-1,
     return_train_score=True ,
     verbose=2
     )
    random_search.fit(X_train, y_train)

    best_model = random_search.best_estimator_
    best_params = random_search.best_params_
    test_accuracy = best_model.score(X_test, y_test)

    # Build DataFrame from cv_results_
    results_df = pd.DataFrame(random_search.cv_results_)
    # Keep only relevant columns for the report
    # cols_to_keep = [col for col in results_df.columns if 'param_' in col or 'mean_test_score' in col or 'mean_train_score' in col]
    # results_df = results_df[cols_to_keep]
    # results_df.rename(columns={'mean_test_score': 'CV_Mean_Test_Accuracy', 'mean_train_score': 'CV_Mean_Train_Accuracy'}, inplace=True)

    # Save to Excel 
    excel_filename='randomcv_results.xlsx'
    results_df.to_excel(excel_filename, index=False)

    return best_model, best_params, test_accuracy, results_df

best_model, best_params, test_acc, results_df = xgb_hyperparameter_tuning_with_report(x, y_encoded,param_grid)
print("Best Hyperparameters:", best_params)
print("Test Accuracy:", test_acc)
# The Excel file 'xgb_grid_report.xlsx' will be saved in your working directory.
result_series = results_df[['mean_train_score', 'mean_test_score']]

# %%

import pickle

# Save the best model to a file
with open('best_xgb_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# To load the model later:
# with open('best_xgb_model.pkl', 'rb') as f:
#     loaded_model = pickle.load(f)
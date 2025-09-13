
import streamlit as st
import pickle
import numpy as np
import pandas as pd

# --- Load model ---
with open("best_xgb_model.pkl", "rb") as f:
    model = pickle.load(f)

priority_desc = {
    'p1': 'Priority 1: Highest priority customers for loan approval.',
    'p2': 'Priority 2: High priority customers, good candidates for loans.',
    'p3': 'Priority 3: Medium priority customers, may require additional checks.',
    'p4': 'Priority 4: Low priority customers, proceed with caution.'
}

numeric_cols = {
    'pct_tl_open_L6M': "Percentage of accounts opened in last 6 months",
    'pct_tl_closed_L6M': "Percentage of accounts closed in last 6 months",
    'Tot_TL_closed_L12M': "Total tradelines closed in last 12 months",
    'pct_tl_closed_L12M': "Percentage of accounts closed in last 12 months",
    'Tot_Missed_Pmnt': "Total number of missed payments",
    'CC_TL': "Number of Credit Card tradelines",
    'Home_TL': "Number of Home Loan tradelines",
    'PL_TL': "Number of Personal Loan tradelines",
    'Secured_TL': "Number of Secured Loan tradelines",
    'Unsecured_TL': "Number of Unsecured Loan tradelines",
    'Other_TL': "Number of Other tradelines",
    'Age_Oldest_TL': "Age of the oldest tradeline (months)",
    'Age_Newest_TL': "Age of the newest tradeline (months)",
    'time_since_recent_payment': "Months since recent payment",
    'max_recent_level_of_deliq': "Max recent delinquency level",
    'num_deliq_6_12mts': "No. of delinquencies in last 6-12 months",
    'num_times_60p_dpd': "No. of times 60+ days past due",
    'num_std_12mts': "No. of standard accounts in last 12 months",
    'num_sub': "No. of subprime accounts",
    'num_sub_6mts': "No. of subprime accounts in last 6 months",
    'num_sub_12mts': "No. of subprime accounts in last 12 months",
    'num_dbt': "No. of doubtful accounts",
    'num_dbt_12mts': "No. of doubtful accounts in last 12 months",
    'num_lss': "No. of loss accounts",
    'recent_level_of_deliq': "Recent delinquency level",
    'CC_enq_L12m': "Credit Card inquiries in last 12 months",
    'PL_enq_L12m': "Personal Loan inquiries in last 12 months",
    'time_since_recent_enq': "Months since recent inquiry",
    'enq_L3m': "No. of inquiries in last 3 months",
    'NETMONTHLYINCOME': "Net monthly income (INR)",
    'Time_With_Curr_Empr': "Time with current employer (months)",
}

def prettify(col):
    return col.replace('_', ' ').title()

def user_input_features():
    input_dict = {}
    keys = list(numeric_cols.keys())
    num_inputs = len(keys)
    num_cols = 3
    for i in range(0, num_inputs, num_cols):
        cols = st.columns(num_cols)
        for j in range(num_cols):
            if i + j < num_inputs:
                key = keys[i + j]
                label = prettify(key)
                input_dict[key] = cols[j].number_input(f"{label}", help=numeric_cols[key], value=0.0)

    # Flag columns as Yes/No
    flag_map = {'Yes': 1, 'No': 0}
    cat_cols = st.columns([2, 2, 2])
    input_dict['CC_Flag'] = flag_map[cat_cols[0].selectbox('Credit Card Flag', ['Yes', 'No'], help="Presence of Credit Card tradeline")]
    input_dict['PL_Flag'] = flag_map[cat_cols[1].selectbox('Personal Loan Flag', ['Yes', 'No'], help="Presence of Personal Loan tradeline")]
    input_dict['pct_PL_enq_L6m_of_ever'] = cat_cols[2].number_input('PL Enquiries (6m/Ever)', help="Percentage of PL enquiries in last 6 months to lifetime", value=0.0)

    cat_cols2 = st.columns([2, 2, 2])
    input_dict['pct_CC_enq_L6m_of_ever'] = cat_cols2[0].number_input('CC Enquiries (6m/Ever)', help="Percentage of CC enquiries in last 6 months to lifetime", value=0.0)
    input_dict['HL_Flag'] = flag_map[cat_cols2[1].selectbox('Home Loan Flag', ['Yes', 'No'], help="Presence of Home Loan tradeline")]
    input_dict['GL_Flag'] = flag_map[cat_cols2[2].selectbox('Gold Loan Flag', ['Yes', 'No'], help="Presence of Gold Loan tradeline")]

    cat_cols3 = st.columns([2, 2, 2])
    input_dict['MARITALSTATUS'] = cat_cols3[0].selectbox('Marital Status', ['Single', 'Married', 'Divorced', 'Widowed', 'Other'], help="Your marital status")
    input_dict['EDUCATION'] = cat_cols3[1].selectbox('Education', ['SSC', '12TH', 'GRADUATE', 'UNDER GRADUATE', 'POST-GRADUATE', 'OTHERS', 'PROFESSIONAL'], help="Your highest education level")
    input_dict['GENDER'] = cat_cols3[2].selectbox('Gender', ['Male', 'Female', 'Other'], help="Your gender")

    cat_cols4 = st.columns([2, 2])
    input_dict['last_prod_enq2'] = cat_cols4[0].selectbox('Last Product Inquired', ['CC', 'PL', 'HL', 'GL', 'Other'], help="Type of last product inquired")
    input_dict['first_prod_enq2'] = cat_cols4[1].selectbox('First Product Inquired', ['CC', 'PL', 'HL', 'GL', 'Other'], help="Type of first product inquired")
    return input_dict

label_map = {0: 'p1', 1: 'p2', 2: 'p3', 3: 'p4'}
education_map = {
    'SSC': 1,
    '12TH': 2,
    'GRADUATE': 3,
    'UNDER GRADUATE': 3,
    'POST-GRADUATE': 4,
    'OTHERS': 1,
    'PROFESSIONAL': 3
}

st.title("Credit Risk Modeling")
st.write("Get Priorities for Loan Approval (p1, p2, p3, p4)")

user_input = user_input_features()

if st.button("Predict"):
    user_input['EDUCATION'] = education_map[user_input['EDUCATION']]
    input_df = pd.DataFrame([user_input])
    cat_features = ['MARITALSTATUS', 'GENDER', 'last_prod_enq2', 'first_prod_enq2']
    input_df = pd.get_dummies(input_df, columns=cat_features, dtype=int, drop_first=True)
    model_features = model.get_booster().feature_names
    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model_features]
    pred = model.predict(input_df)[0]
    pred_label = label_map.get(pred, "Unknown")
    st.success(f"Prediction: {pred_label}")
    st.info(priority_desc.get(pred_label, "No description available for this priority."))

st.markdown('contact - sagarsharma23112@gmail.com')

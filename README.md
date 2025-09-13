# Credit Risk Modeling

This project performs credit risk modeling using machine learning techniques on two datasets. The workflow includes data preprocessing, feature selection, model training, and hyperparameter tuning.

## Files
- `preprocessing and modelbuilding.py`: Main script for data preprocessing, feature engineering, model training, and evaluation.
- `case_study1.xlsx`, `case_study2.xlsx`: Input datasets.
- `randomcv_results.xlsx`: Results from hyperparameter tuning.
- `best_xgb_model.pkl`: Saved best XGBoost model.
- `Unseen_Dataset.xlsx`, `Unseen_Dataset_with_Predictions.xlsx`: For prediction on new/unseen data.
- `requirements.txt`: List of required Python packages.

## Workflow
1. **Data Loading**: Reads Excel files and merges them on `PROSPECTID`.
2. **Missing Value Handling**: Removes rows/columns with excessive missing values.
3. **Feature Selection**:
   - Categorical features: Chi-square test.
   - Numerical features: VIF and ANOVA.
4. **Encoding**:
   - Ordinal encoding for `EDUCATION`.
   - One-hot encoding for other categorical features.
5. **Model Training**:
   - Random Forest
   - XGBoost
   - Decision Tree
6. **Hyperparameter Tuning**:
   - RandomizedSearchCV for XGBoost
   - Results saved to Excel
7. **Model Saving**:
   - Best XGBoost model saved as a pickle file.

## Requirements
See `requirements.txt` for all required packages. Install with:
```powershell
pip install -r requirements.txt
```

## Usage
Run the main script:
```powershell
python "preprocessing and modelbuilding.py"
```

## Output
- Model performance reports printed to console.
- Best model and hyperparameter results saved to disk.

## Notes
- The script expects the Excel files to be present in the working directory.
- Modify feature selection or encoding logic as needed for your data.

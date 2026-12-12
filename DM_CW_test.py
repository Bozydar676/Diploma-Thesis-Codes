import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

def dm_test(y, pred_baseline, pred_extended):

    e1 = y - pred_baseline
    e2 = y - pred_extended
    d = e1**2 - e2**2                      
    T = len(d)
    dm_stat = d.mean() / np.sqrt(d.var(ddof=1) / T)
    p_value = 1 - stats.norm.cdf(dm_stat)  
    return dm_stat, p_value


def clark_west(y, y_extended, y_baseline):
    
    f = (y - y_baseline) ** 2 - ((y - y_extended) ** 2 - (y_baseline - y_extended) ** 2)
    n = len(f)
    cw_stat = f.mean() / np.sqrt(f.var(ddof=1) / n)
    p_value = 1 - stats.norm.cdf(cw_stat)

    return cw_stat, p_value

def load_pred(path, name):
    df = pd.read_csv(path)                      
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    return df.set_index("Date")["pred"].rename(name)

actual = pd.read_csv("C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\LinearRegression_results_onlyCompanyData_ForY\\actual.csv")
actual["Date"] = pd.to_datetime(actual["Date"], format="%Y-%m-%d")
actual = actual.set_index("Date")["test"].rename("real_return")

#zamienic csv jesli potrzeba 
models = {
    "1st":  ("C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\LinearRegression_results_onlyCompanyData_ForY\\preds_linear_regression_OnlyCompanyData_ridge_ForY.csv",  
            "C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\LinearRegression_results_onlyCompanyData_X_Y\\preds_linear_regression_OnlyCompanyData_X_Y_ridge.csv"),
    "2nd":  ("C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\random_forest_results_OnlyCompanyData_ForY\\preds_random_forest_OnlyCompanyData_ForY.csv",  
            "C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\random_forest_results_OnlyCompanyData_X_Y\\preds_random_forest_OnlyCompanyData_X_Y.csv"),
    "3rd": ("C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\xgboost_results_OnlyCompanyData_ForY\\preds_XGBoost_OnlyCompanyData_ForY.csv", 
            "C:\\Users\\user\\Desktop\\Diploma thesis\\Final versions\\Kod do maksa\\xgboost_results_OnlyCompanyData_X_Y\\preds_XGBoost_OnlyCompanyData_X_Y.csv")
}

for name, (baseline, extended) in models.items():
    df = pd.concat([actual, load_pred(baseline, "baseline"), load_pred(extended, "extended")],
                   axis=1, join="inner").dropna()
    y, pred_baseline, pred_extended = df["real_return"].values, df["baseline"].values, df["extended"].values

    rmse_baseline = np.sqrt(np.mean((y - pred_baseline)**2))
    rmse_extended = np.sqrt(np.mean((y - pred_extended)**2))
    print(f"{name}: n={len(df)}, RMSE base={rmse_baseline}, ext={rmse_extended}")

    dm, p_dm = dm_test(y, pred_baseline, pred_extended)
    cw, p_cw = clark_west(y, pred_extended, pred_baseline)
    print(f"dm={dm} p={p_dm}")
    print(f"cw={cw} p={p_cw}")




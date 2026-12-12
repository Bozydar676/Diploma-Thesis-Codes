import os
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from xgboost import XGBRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

company_X = 'MSFT'
company_Y = 'ORCL'


#Functions
def load_daily_stock_data(ticker):
    
    df = yf.download(
        ticker,
        start='2010-01-01',
        end='2021-01-01',
        auto_adjust=False,
        group_by='column',
        multi_level_index=True,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    return df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()



def clark_west(y_true, y_pred, y_train_mean):
    
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_mean = np.broadcast_to(np.asarray(y_train_mean, dtype=float), y_true.shape)

    f = (y_true - y_mean) ** 2 - ((y_true - y_pred) ** 2 - (y_mean - y_pred) ** 2)
    n = len(f)
    cw_stat = f.mean() / np.sqrt(f.var(ddof=1) / n)
    p_value = 1 - stats.norm.cdf(cw_stat)

    return cw_stat, p_value


def make_xgb(**kwargs):
  return XGBRegressor(
      objective='reg:squarederror',
      tree_method='hist',
      random_state=42,
      n_jobs=1,
      **kwargs,
  )

#Prepare data
data_X = load_daily_stock_data(company_X)
data_Y = load_daily_stock_data(company_Y)

data_X.columns = ['Open_X', 'High_X', 'Low_X', 'Close_X', 'Volume_X']
data_Y.columns = ['Open_Y', 'High_Y', 'Low_Y', 'Close_Y', 'Volume_Y']

data = data_X.join(data_Y, how='inner')


#Feature Engineering
window = 20
trading_periods = 252

data['Return_X'] = np.log(data['Close_X'] / data['Close_X'].shift(1))
data['Return_X_lag1'] = data['Return_X'].shift(1)

data['Return_Y'] = np.log(data['Close_Y'] / data['Close_Y'].shift(1))
data['Return_Y_lag1'] = data['Return_Y'].shift(1)

data['VolumeLog_X'] = np.log(data['Volume_X'] / data['Volume_X'].shift(1))
data['VolumeLog_X_lag1'] = data['VolumeLog_X'].shift(1)

data['VolumeLog_Y'] = np.log(data['Volume_Y'] / data['Volume_Y'].shift(1))
data['VolumeLog_Y_lag1'] = data['VolumeLog_Y'].shift(1)

data['Interaction_X'] = data['Return_X_lag1'] * data['VolumeLog_X_lag1']

data['Interaction_Y'] = data['Return_Y_lag1'] * data['VolumeLog_Y_lag1']

data['Volatility_X'] = np.log(data['High_X'] / data['Low_X'])

data['Volatility_Y'] = np.log(data['High_Y'] / data['Low_Y'])

vol_X = data['Volume_X']
data['Vol_MA20_X'] = vol_X.rolling(window=window).mean()
data['Abnormal_Vol_X'] = np.log(vol_X / data['Vol_MA20_X'])
data['Abnormal_Vol_X_lag1'] = data['Abnormal_Vol_X'].shift(1)


vol_Y = data['Volume_Y']
data['Vol_MA20_Y'] = vol_Y.rolling(window=window).mean()
data['Abnormal_Vol_Y'] = np.log(vol_Y / data['Vol_MA20_Y'])
data['Abnormal_Vol_Y_lag1'] = data['Abnormal_Vol_Y'].shift(1)


#Elements for Spread and ZScore
log_X = np.log(data['Close_X'])

log_Y = np.log(data['Close_Y'])

rolling_cov = log_Y.rolling(window=window).cov(log_X)

rolling_var_X = log_X.rolling(window=window).var()

beta = rolling_cov / rolling_var_X

alpha = (log_Y.rolling(window=window).mean() - beta * log_X.rolling(window=window).mean())

data['Spread_Residual'] = log_Y - (alpha + beta * log_X)
spread_mean = data['Spread_Residual'].rolling(window=window).mean()
spread_std = data['Spread_Residual'].rolling(window=window).std()

data['Spread_ZScore'] = (data['Spread_Residual'] - spread_mean) / spread_std
data['Spread_ZScore_lag1'] = data['Spread_ZScore'].shift(1)

data['ZScore_Change'] = data['Spread_ZScore'] - data['Spread_ZScore'].shift(1)
data['ZScore_Change_lag1'] = data['ZScore_Change'].shift(1)





#Yang-Zhang Volatility 

# close to open variance
log_open_to_close_shift = np.log(data['Open_X'] / data['Close_X'].shift(1))
open_to_close_shift_var = log_open_to_close_shift.rolling(window=window).var()

# open to close variance
log_close_to_open = np.log(data['Close_X'] / data['Open_X'])
close_to_open_var = log_close_to_open.rolling(window=window).var()

# Rogers Stachell component
log_high_to_open = np.log(data['High_X'] / data['Open_X'])
log_low_to_open = np.log(data['Low_X'] / data['Open_X'])

sub_first_parenthesis = log_high_to_open - log_close_to_open
sub_second_parenthesis = log_low_to_open - log_close_to_open

RS_component_cal = (log_high_to_open * sub_first_parenthesis) + (log_low_to_open * sub_second_parenthesis)
RS_component = RS_component_cal.rolling(window=window).mean()

# weight factor
k_weight = 0.34 / (1.34 + (window + 1) / (window - 1))

# variance
yz_var_X = open_to_close_shift_var + k_weight * close_to_open_var + (1 - k_weight) * RS_component

data['Vol_YZ_X'] = np.sqrt(yz_var_X * trading_periods) * 100
data['Vol_YZ_X_lag1'] = data['Vol_YZ_X'].shift(1)


# same but for company Y
log_open_to_close_shift_Y = np.log(data['Open_Y'] / data['Close_Y'].shift(1))
open_to_close_shift_var_Y = log_open_to_close_shift_Y.rolling(window=window).var()

# open to close variance
log_close_to_open_Y = np.log(data['Close_Y'] / data['Open_Y'])
close_to_open_var_Y = log_close_to_open_Y.rolling(window=window).var()


# Rogers Stachell component
log_high_to_open_Y = np.log(data['High_Y'] / data['Open_Y'])
log_low_to_open_Y = np.log(data['Low_Y'] / data['Open_Y'])


sub_first_parenthesis_Y = log_high_to_open_Y - log_close_to_open_Y
sub_second_parenthesis_Y = log_low_to_open_Y - log_close_to_open_Y

RS_component_cal_Y = (log_high_to_open_Y * sub_first_parenthesis_Y) + (log_low_to_open_Y * sub_second_parenthesis_Y)
RS_component_Y = RS_component_cal_Y.rolling(window=window).mean()


yz_var_Y = open_to_close_shift_var_Y + k_weight * close_to_open_var_Y + (1 - k_weight) * RS_component_Y

data['Vol_YZ_Y'] = np.sqrt(yz_var_Y * trading_periods) * 100
data['Vol_YZ_Y_lag1'] = data['Vol_YZ_Y'].shift(1)





# RSI (14-period)
delta = data['Close_X'].diff()

gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()

loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()

rs = gain / loss

data['RSI_X'] = 100 - (100 / (1 + rs))

data['RSI_X_lag1'] = data['RSI_X'].shift(1)


delta_Y = data['Close_Y'].diff()
gain_Y = (delta_Y.where(delta_Y > 0, 0)).rolling(window=14).mean()
loss_Y = (-delta_Y.where(delta_Y < 0, 0)).rolling(window=14).mean()
rs_Y = gain_Y / loss_Y

data['RSI_Y'] = 100 - (100 / (1 + rs_Y))
data['RSI_Y_lag1'] = data['RSI_Y'].shift(1)


# MACD
exp12 = data['Close_X'].ewm(span=12, adjust=False).mean()
exp26 = data['Close_X'].ewm(span=26, adjust=False).mean()

data['MACD_X'] = exp12 - exp26

data['MACD_Signal_X'] = data['MACD_X'].ewm(span=9, adjust=False).mean()

data['MACD_Hist_X'] = data['MACD_X'] - data['MACD_Signal_X']

data['MACD_Hist_X_lag1'] = data['MACD_Hist_X'].shift(1)


exp12_Y = data['Close_Y'].ewm(span=12, adjust=False).mean()
exp26_Y = data['Close_Y'].ewm(span=26, adjust=False).mean()

data['MACD_Y'] = exp12_Y - exp26_Y  
data['MACD_Signal_Y'] = data['MACD_Y'].ewm(span=9, adjust=False).mean()
data['MACD_Hist_Y'] = data['MACD_Y'] - data['MACD_Signal_Y']
data['MACD_Hist_Y_lag1'] = data['MACD_Hist_Y'].shift(1)



#Cumulative features
for k in (5, 20, 60):
    data[f'Cum{k}_X'] = data['Return_X'].rolling(k).sum()
    data[f'Cum{k}_X_lag1'] = data[f'Cum{k}_X'].shift(1) 
    data[f'Cum{k}_Y'] = data['Return_Y'].rolling(k).sum()
    data[f'Cum{k}_Y_lag1'] = data[f'Cum{k}_Y'].shift(1)   


std5_X = data['Return_X'].rolling(5).std()
std20_X = data['Return_X'].rolling(20).std()
std60_X = data['Return_X'].rolling(60).std()

std5_Y = data['Return_Y'].rolling(5).std()
std20_Y = data['Return_Y'].rolling(20).std()   
std60_Y = data['Return_Y'].rolling(60).std()


data['VolRatio_X_5_20'] = np.log(std5_X / std20_X)
data['VolRatio_X_5_20_lag1'] = data['VolRatio_X_5_20'].shift(1)

data['VolRatio_X_20_60'] = np.log(std20_X / std60_X)
data['VolRatio_X_20_60_lag1'] = data['VolRatio_X_20_60'].shift(1)


data['VolRatio_Y_5_20'] = np.log(std5_Y / std20_Y)
data['VolRatio_Y_5_20_lag1'] = data['VolRatio_Y_5_20'].shift(1)

data['VolRatio_Y_20_60'] = np.log(std20_Y / std60_Y)
data['VolRatio_Y_20_60_lag1'] = data['VolRatio_Y_20_60'].shift(1)


data = data.replace([np.inf, -np.inf], np.nan).dropna()

X = data[[
    'Return_X_lag1',
    'Return_Y_lag1',
    'VolumeLog_X_lag1',
    'VolumeLog_Y_lag1',
    'Interaction_X', 
    'Interaction_Y',
    'Vol_YZ_X_lag1',
    'Vol_YZ_Y_lag1',
    'Abnormal_Vol_X_lag1',
    'Abnormal_Vol_Y_lag1',
    'Spread_ZScore_lag1',
    'ZScore_Change_lag1',
    'RSI_X_lag1',
    'MACD_Hist_X_lag1',
    'Cum5_X_lag1', 
    'Cum20_X_lag1', 
    'Cum60_X_lag1',
    'Cum5_Y_lag1',
    'Cum20_Y_lag1', 
    'Cum60_Y_lag1',
    'VolRatio_X_5_20_lag1', 
    'VolRatio_X_20_60_lag1',
    'VolRatio_Y_5_20_lag1',
    'VolRatio_Y_20_60_lag1',
    'RSI_Y_lag1',
    'MACD_Hist_Y_lag1'
]]
y = data['Return_Y']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


pipeline = Pipeline([
    ('feature_selector', SelectFromModel(make_xgb(n_estimators=200, max_depth=3, learning_rate=0.005), threshold='mean')),
    ('regressor', make_xgb()),
])



param_grid = {
    'regressor__n_estimators': [100, 200, 300, 400],
    'regressor__max_depth': [2, 3, 4, 5],
    'regressor__learning_rate': [0.005, 0.0075, 0.01, 0.02, 0.05, 0.1],
    'regressor__subsample': [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'regressor__colsample_bytree': [0.5, 0.7, 0.8, 0.9, 1.0]
}

tscv = TimeSeriesSplit(n_splits=5)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=200,
    cv=tscv,
    scoring='neg_mean_squared_error',
    random_state=42,
    n_jobs=-1,
)

random_search.fit(X_train, y_train)
best_pipeline = random_search.best_estimator_


print(f'Train: {X_train.index[0].date()} to {X_train.index[-1].date()} ({len(X_train)} days)')
print(f'Test:  {X_test.index[0].date()} to {X_test.index[-1].date()} ({len(X_test)} days)')

#Hypertuning results
print('\nRandomized Search Tuning Results')
print(f'Best Parameters: {random_search.best_params_}')
print(f'Best CV Mean Neg MSE: {random_search.best_score_}')





# CV stability across folds
fold_scores = cross_val_score(best_pipeline, X_train, y_train, cv=tscv, scoring='neg_mean_squared_error')

print('\nCV Stability Across Individual Folds')

for i, score_val in enumerate(fold_scores):
    print(f'Fold {i + 1} Neg MSE: {score_val}')
print(f'Std across folds: {fold_scores.std()}')




#Kept freatures
selected_mask = best_pipeline.named_steps['feature_selector'].get_support()
selected_features = X.columns[selected_mask]

print('Selected Features')
print(list(selected_features))





#test set results
y_pred = best_pipeline.predict(X_test)

y_bench_mean = np.full(len(y_test), y_train.mean())

r2_os = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_bench_mean) ** 2)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

rmse_mean = np.sqrt(mean_squared_error(y_test, y_bench_mean))
mae_mean = mean_absolute_error(y_test, y_bench_mean)

print('\n XGBoost Performance')
print(f'OOS R^2 Score: {r2_os}')
print(f'RMSE: {rmse}')
print(f'RMSE Training mean benchmark: {rmse_mean}')
print(f'MAE: {mae}')
print(f'MAE Training mean benchmark: {mae_mean}')




#Clark-west test 
cw_stat, cw_p = clark_west(y_test.values, y_pred, y_bench_mean)

print('\nClark-West Test vs. Train-Mean Benchmark')
print(f'CW statistic: {cw_stat}')
print(f'One-sided p-value: {cw_p}')




#MDI
final_regressor = best_pipeline.named_steps['regressor']
xgb_importance_df = pd.DataFrame({
    'Feature': selected_features,
    'MDI_Importance': final_regressor.feature_importances_,
}).sort_values(by='MDI_Importance', ascending=False)

print('\nXGBoost Feature Importances (Training Set)')
print(xgb_importance_df.to_string(index=False))




#MDA
perm_result = permutation_importance(
    best_pipeline,
    X_test,
    y_test,
    n_repeats=30,
    random_state=42,
    scoring='neg_mean_squared_error',
)

perm_df = pd.DataFrame({
    'Feature': X_test.columns,
    'Perm_Importance_Mean': perm_result.importances_mean,
    'Perm_Importance_Std': perm_result.importances_std,
}).sort_values(by='Perm_Importance_Mean', ascending=False)

print('\nPermutation Importance')
print(perm_df.to_string(index=False))







#Plot and save the results
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:  
    base_dir = os.getcwd()
out_dir = os.path.join(base_dir, 'xgboost_results_OnlyCompanyData_X_Y')
os.makedirs(out_dir, exist_ok=True)


plt.figure(figsize=(12, 5))
plt.plot(
    y_test.index,
    y_test.values,
    label='Actual Returns',
    color='blue',
    alpha=0.5,
)


plt.plot(
    y_test.index,
    y_pred,
    label='XGBoost',
    color='green',
    alpha=0.8,
)
plt.title('Actual vs. XGBoost Log Returns')
plt.xlabel('Date')
plt.ylabel('Daily Log Return')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()

plt.savefig(
    os.path.join(out_dir, 'actual_vs_predicted_OnlyCompanyData_X_Y.png'),
    dpi=300,
    bbox_inches='tight',
)

plt.close()  


summary = {
    'Train period': f'{X_train.index[0].date()} to {X_train.index[-1].date()}',
    'Test period': f'{X_test.index[0].date()} to {X_test.index[-1].date()}',
    'Train days': len(X_train),
    'Test days': len(X_test),
    'Best parameters': str(random_search.best_params_),
    'Best CV mean neg MSE': random_search.best_score_,
    'Std across folds' : fold_scores.std(),
    'Selected features': ', '.join(selected_features),
    'OOS R2': r2_os,  
    'RMSE': rmse,
    'RMSE training mean benchmark': rmse_mean,
    'MAE': mae,
    'MAE training mean benchmark': mae_mean,
    'CW statistic': cw_stat,
    'CW p-value': cw_p,
}


pd.Series(y_pred, index=y_test.index, name='pred').to_csv(os.path.join(out_dir, 'preds_XGBoost_OnlyCompanyData_X_Y.csv'))

report_path = os.path.join(out_dir, 'model_summary_report_OnlyCompanyData_X_Y.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('XGBoost Model Summary\n')
   
    for key, value in summary.items():
        f.write(f'{key:<30}: {value}\n' + '\n\n')
    
    f.write(xgb_importance_df.to_string(index=False) + '\n\n')
    
    f.write(perm_df.to_string(index=False) + '\n')


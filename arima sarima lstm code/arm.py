import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Step 1: Load the dataset
df = pd.read_csv("C:\\Users\\gsaia\\OneDrive\\Desktop\\IBM_daily_data Zidio group.csv")

# Step 2: Convert 'Date' to datetime and set as index
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Step 3: Use 'Close' price column
ts = df['Close']

# Step 4: Check stationarity using ADF test
adf_result = adfuller(ts)
print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])

# Step 5: Make the series stationary if necessary
if adf_result[1] > 0.05:
    ts_diff = ts.diff().dropna()
    order = (5, 1, 0)
else:
    ts_diff = ts
    order = (5, 0, 0)

# Step 6: Fit ARIMA model
model = ARIMA(ts, order=order)
model_fit = model.fit()

# Step 7: Forecast the next 30 business days
forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

# Step 8: Plot the results
plt.figure(figsize=(12, 6))
plt.plot(ts[-100:], label='Actual (Last 100 Days)', linewidth=2)
plt.plot(pd.date_range(ts.index[-1], periods=forecast_steps + 1, freq='B')[1:], forecast, label='Forecast (Next 30 Days)', color='red')
plt.title("ARIMA Forecast of IBM Stock Closing Prices", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# for predicting accuracy
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Split the data into train and test (e.g., last 30 days as test)
train = ts[:-30]
test = ts[-30:]

# Fit ARIMA on training data
model = ARIMA(train, order=order)
model_fit = model.fit()

# Forecast the same number of steps as test set
predicted = model_fit.forecast(steps=len(test))

# Evaluation metrics
mae = mean_absolute_error(test, predicted)
mse = mean_squared_error(test, predicted)
rmse = np.sqrt(mse)

print("\nModel Evaluation on Test Data:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

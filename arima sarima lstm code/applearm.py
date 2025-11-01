import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Load the dataset
df = pd.read_csv("F:\\Datasets\\apple stocks.csv")

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# Convert 'date' column to datetime (day comes first)
df['date'] = pd.to_datetime(df['date'], dayfirst=True)

# Set 'date' as index
df.set_index('date', inplace=True)

# Use the 'close' column for time series
ts = df['close']

# Check stationarity
adf_result = adfuller(ts)
print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])

# Determine ARIMA order based on stationarity
if adf_result[1] > 0.05:
    ts_diff = ts.diff().dropna()
    order = (5, 1, 0)
else:
    ts_diff = ts
    order = (5, 0, 0)

# Fit ARIMA model
model = ARIMA(ts, order=order)
model_fit = model.fit()

# Forecast next 30 business days
forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

# Plot actual vs forecast
plt.figure(figsize=(12, 6))
plt.plot(ts[-100:], label='Actual (Last 100 Days)', linewidth=2)
forecast_index = pd.date_range(start=ts.index[-1], periods=forecast_steps + 1, freq='B')[1:]
plt.plot(forecast_index, forecast, label='Forecast (Next 30 Days)', color='red')
plt.title("ARIMA Forecast of Apple Stock Closing Prices")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Accuracy evaluation
train = ts[:-30]
test = ts[-30:]

model = ARIMA(train, order=order)
model_fit = model.fit()
predicted = model_fit.forecast(steps=len(test))

mae = mean_absolute_error(test, predicted)
mse = mean_squared_error(test, predicted)
rmse = np.sqrt(mse)

print("\n✅ Model Evaluation on Test Data:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

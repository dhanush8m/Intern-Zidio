import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Step 1: Load the dataset
df = pd.read_csv(r"F:\\Datasets\\IBM_daily_data.csv")  # ✅ Update path if needed

# Step 2: Convert 'Date' to datetime and set as index
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Step 3: Use 'Close' price column
ts = df['Close']

# Step 4: Split into training and testing sets (last 30 days as test)
train = ts[:-30]
test = ts[-30:]

# Step 5: Define SARIMA order (seasonality = 5 trading days/week)
order = (1, 1, 1)
seasonal_order = (1, 1, 1, 5)

# Step 6: Fit the SARIMA model
model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
model_fit = model.fit()

# Step 7: Forecast the next 30 business days
forecast = model_fit.forecast(steps=30)

# Step 8: Evaluate accuracy
mae = mean_absolute_error(test, forecast)
mse = mean_squared_error(test, forecast)
rmse = np.sqrt(mse)

print("\n Model Accuracy on Test Data:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# Step 9: Plot actual vs forecast
plt.figure(figsize=(12, 6))
plt.plot(ts[-100:], label='Actual (Last 100 Days)', linewidth=2)
plt.plot(test.index, forecast, label='SARIMA Forecast (Next 30 Days)', color='red')
plt.title("SARIMA Forecast of IBM Stock Closing Prices", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

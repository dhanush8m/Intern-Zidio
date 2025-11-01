import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Step 1: Load the dataset
df = pd.read_csv(r"F:\Datasets\\apple stocks.csv")

# Step 2: Convert all column names to lowercase
df.columns = [col.lower() for col in df.columns]

# Step 3: Drop rows where 'date' or 'close' is missing
df.dropna(subset=['date', 'close'], inplace=True)

# Step 4: Convert 'date' to datetime and set as index
df['date'] = pd.to_datetime(df['date'], errors='coerce')  # Handle invalid date formats gracefully
df.dropna(subset=['date'], inplace=True)  # Drop rows with unconvertible dates
df.set_index('date', inplace=True)

# Step 5: Use 'close' column
ts = df['close']

# Step 6: Split into training and testing sets (last 30 days as test)
train = ts[:-30]
test = ts[-30:]

# Step 7: Define SARIMA order (you can tune this)
order = (1, 1, 1)
seasonal_order = (1, 1, 1, 5)  # 5 = approx. trading week

# Step 8: Fit the SARIMA model
model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
model_fit = model.fit()

# Step 9: Forecast the next 30 days
forecast = model_fit.forecast(steps=30)

# Step 10: Evaluate accuracy
mae = mean_absolute_error(test, forecast)
mse = mean_squared_error(test, forecast)
rmse = np.sqrt(mse)

# Step 11: Print evaluation metrics (no special Unicode to avoid encoding issues)
print("\nModel Evaluation on Test Data:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# Step 12: Plot actual vs forecast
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

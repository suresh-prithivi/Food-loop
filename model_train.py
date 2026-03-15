import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# Mock Data: Day(1-7), Event(0=No, 1=Yes), Actual_Students
data = {
    'day': [1,2,3,4,5,6,7, 1,2,3,4,5,6,7],
    'event': [0,0,1,0,0,0,0, 0,1,1,0,0,0,0],
    'students': [800, 820, 950, 780, 810, 400, 350, 810, 960, 980, 790, 805, 410, 360]
}

df = pd.DataFrame(data)
X = df[['day', 'event']]
y = df['students']

model = RandomForestRegressor()
model.fit(X, y)

# Save the brain
joblib.dump(model, 'food_model.pkl')
print("Model trained and saved as food_model.pkl")
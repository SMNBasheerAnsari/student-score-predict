# import the requirments 
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Data 
X = np.array([1.5, 2, 3.5, 5, 6, 7.5, 9.5]).reshape(-1,1)  # input - Hours studied
y = np.array([30, 40, 60, 75, 80, 95, 99])                 # output - Scores got in % 

#Model 
model = LinearRegression()
model.fit(X,y)                                             # fit - model fitting - tainning the model with input, output data 

# Predict
def predicted_score(hours=4.5):
    predicted_score= model.predict([[hours]])
    if predicted_score > 100:
        print(f"Predicted score for studying {hours} hours: 99%")
    else :
        print(f"Predicted score for studying {hours} hours: {predicted_score[0]:.2f}%")

predicted_score(4)
predicted_score(10)
predicted_score(9.5)

# Visualization
plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel('Hours Studied')
plt.ylabel('Score (%)')
plt.title('Simple Linear Regression')
plt.show()
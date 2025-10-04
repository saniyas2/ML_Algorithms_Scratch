import numpy as np
import matplotlib.pyplot as plt

x =  np.array([0,2,5,1,8,3,9,4,6,7]) ## defining independent variables
y = np.array([1,3,5,2,7,4,8,5,6,7])  ## defining dependent variables

mean_x = np.mean(x) ## finding mean of independent variables
mean_y = np.mean(y) ## finding mean of dependent variables

m = np.sum((x - mean_x) * (y - mean_y)) / np.sum((x - mean_x)**2) ## slope of line
c = mean_y - m * mean_x ## y - intercept of line

print("Equation of simple linear regression: ")
print(f"y = {np.round(m,2)} * x + {np.round(c,2)}")

## Visualizing the simple linear regression line with points

plt.scatter(x,y, color = 'red', marker = 'o', s = 30)
y_pred = c + m * x
plt.plot(x,y_pred, color = 'blue')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Simple Linear Regression')
plt.show()
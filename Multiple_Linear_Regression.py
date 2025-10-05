import numpy as np

## defining independent features
X = np.array([[73, 67, 43],
              [91, 88, 64],
              [87, 134, 58],
              [102, 43, 37],
              [69, 96, 70]],
             dtype = 'float32')

## defining depedent variable values

y = np.array([56, 81, 119, 22, 103], dtype = 'float32')

## adding the intercept(bias) as a column of ones

ones = np.ones(shape=(len(X),1))
X = np.append(X,ones, axis=1)

## Calculating coefficients beta

beta = np.linalg.inv(X.T @ X) @ X.T @ y


## Model performance evaluation

predictions = X.dot(beta)
sse = np.sum(np.square(y - predictions))
sst = np.sum(np.square(y - np.mean(y)))
r2_score = 1 - (sse/sst)

print("R2_score:", r2_score)




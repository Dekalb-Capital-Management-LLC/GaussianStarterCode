import numpy as np
import matplotlib.pyplot as plt

# 1. Generate Synthetic Data
# (We created a simple function y = x * sin(x) with some noise)
def f(x):
    return x * np.sin(x)

# Training data (sparse points)
X_train = np.atleast_2d([1., 3., 5., 6., 7., 8.]).T
y_train = f(X_train).ravel()
dy = 0.5 + 1.0 * np.random.random(y_train.shape)
noise = np.random.normal(0, dy)
y_train += noise

# Test data (dense grid to visualize the curve)
X_test = np.linspace(0, 10, 100)[:, None]

# ---------------------------------------------------------
# TODO: IMPLEMENT GAUSSIAN PROCESS HERE
# Instructions:
# 1. Import modules as needed
# 3. Fit the model to X_train, y_train
# 4. Predict on X_test. MUST return mean and standard deviation 
# ---------------------------------------------------------



# # Assign your results to these variables so the plot works:
y_pred = None # The mean prediction
sigma = None  # The standard deviation

# ---------------------------------------------------------

# Visualization (Boilerplate provided for you)
plt.figure()
plt.errorbar(X_train.ravel(), y_train, dy, fmt='r.', markersize=10, label='Observations')

if y_pred is not None and sigma is not None:
    plt.plot(X_test, y_pred, 'b-', label='Prediction')
    plt.fill_between(
        X_test.ravel(),
        y_pred - 1.96 * sigma,
        y_pred + 1.96 * sigma,
        alpha=0.5,
        fc='b',
        ec='None',
        label='95% confidence interval'
    )

plt.xlabel('$x$')
plt.ylabel('$f(x)$')
plt.legend(loc='upper left')
plt.show()
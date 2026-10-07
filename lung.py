import pandas as pd
import numpy as np
from cvxopt import matrix, solvers
import matplotlib.pyplot as plt
# 1. Load the dataset
def load_data():
    d = pd.read_csv("lung_cancer(in).csv")
    return d
# 2. Prepare input and output
def prepare_data(d):
    X = d[['Age','Smoking','Cough','Breathlessness','Chest_Pain','Fatigue','Weight_Loss']].values
    y = d['LUNG_CANCER'].values
    # Convert 0,1 to -1,+1
    y = np.where(y == 0, -1, 1)
    return X, y
# 3. Create RBF Kernel
def rbf_kernel(X, gamma):
    n = len(X)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            difference = X[i] - X[j]
            K[i][j] = np.exp(-gamma * np.dot(difference, difference))
    return K
# 4. Solve SVM using CVXOPT
def solve_svm(K, y, C):
    n = len(y)
    q = matrix(np.outer(y, y) * K)
    p = matrix(-np.ones(n))
    G = matrix(np.vstack((-np.eye(n), np.eye(n))))
    h = matrix(np.hstack((np.zeros(n), C * np.ones(n))))
    A = matrix(y.astype(float),(1, n))
    b = matrix(0.0)
    solution = solvers.qp(q, p, G, h, A, b)
    alpha = np.array(solution["x"]).flatten()
    return alpha
# 5. Find Support Vectors
def find_support_vectors(alpha):
    support = np.where(alpha > 1e-7)[0]
    return support
# 6. Calculate Bias
def calculate_bias(alpha, X, y, K, support):
    if len(support) == 0:
        return 0.0
    bias_values = []
    for i in support:
        prediction = 0
        for j in range(len(X)):
            prediction += alpha[j] * y[j] * K[j][i]
        bias_values.append(y[i] - prediction)
    return np.mean(bias_values)
# 7. Calculate decision function
def decision_function(X_train,y_train,alpha,bias,x_new,gamma):
    prediction = 0
    for i in range(len(X_train)):
        difference = X_train[i] - x_new
        kernel_value = np.exp(-gamma* np.dot(difference, difference))
        prediction += (alpha[i]* y_train[i]* kernel_value)
    prediction = prediction + bias
    return prediction
# 8. Predict new input
def predict(X_train,y_train,alpha,bias,x_new,gamma):
    prediction = decision_function(X_train,y_train,alpha,bias,x_new,gamma)
    if prediction >= 0:
        return 1
    else:
        return -1
# 9. Plot Non-Linear Decision Boundary
def plot_classification(X, y, alpha, bias, support, gamma):
    # Smoking and Cough for visualization
    smoking_min = X[:, 1].min() - 0.5
    smoking_max = X[:, 1].max() + 0.5
    cough_min = X[:, 2].min() - 0.5
    cough_max = X[:, 2].max() + 0.5
    # Create grid
    xx, yy = np.meshgrid(np.linspace(smoking_min, smoking_max, 200),np.linspace(cough_min, cough_max, 200))
    # Mean values of remaining features
    mean_age = X[:, 0].mean()
    mean_breathlessness = X[:, 3].mean()
    mean_chest_pain = X[:, 4].mean()
    mean_fatigue = X[:, 5].mean()
    mean_weight_loss = X[:, 6].mean()
    Z = np.zeros(xx.shape)
    # Calculate decision value for every grid point
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            new_point = np.array([mean_age,xx[i, j],yy[i, j],mean_breathlessness,mean_chest_pain,mean_fatigue,mean_weight_loss])
            Z[i, j] = decision_function(X, y, alpha, bias, new_point, gamma)
    # Create graph
    plt.figure(figsize=(10, 7))
    # Light decision regions
    plt.contourf(xx,yy,Z,levels=30,alpha=0.20)
    # RBF decision boundary
    plt.contour(xx,yy,Z,levels=[0],linewidths=3)
    # No Lung Cancer
    plt.scatter(X[y == -1, 1],X[y == -1, 2],marker="o",s=70,label="No Lung Cancer")
    # Lung Cancer
    plt.scatter(X[y == 1, 1],X[y == 1, 2],marker="^",s=80,label="Lung Cancer")
    # Labels
    plt.xlabel("Smoking", fontsize=12)
    plt.ylabel("Cough", fontsize=12)
    plt.title("Non-Linear SVM Decision Boundary (RBF Kernel)",fontsize=15,fontweight="bold")
    plt.legend(loc="upper right",fontsize=10)
    plt.grid(True,linestyle="--",alpha=0.25)
    plt.tight_layout()
    plt.show()
# =========================
# MAIN PROGRAM
# =========================
# Load dataset
d = load_data()
# Prepare data
X, y = prepare_data(d)
# SVM parameters
gamma = 0.1
C = 1
# Create RBF kernel matrix
K = rbf_kernel(X,gamma)
# Solve SVM
alpha = solve_svm(K,y,C)
# Find support vectors
support = find_support_vectors(alpha)
# Calculate bias
bias = calculate_bias(alpha,X,y,K,support)
print("Bias:", bias)
# =========================
# NEW PATIENT
# =========================
new_patient = np.array([45,1,1,2,1,1,1])
# Predict
result = predict(X,y,alpha,bias,new_patient,gamma)
# Plot graph
plot_classification(X,y,alpha,bias,support,gamma)
# Final prediction
if result == 1:
    print("Lung Cancer: YES")
else:
    print("Lung Cancer: NO")
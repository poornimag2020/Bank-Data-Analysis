# 🏦 Bank Customer Churn Prediction Using KNN Algorithm

## 📌 Project Overview

The **Bank Customer Churn Prediction** project is a Machine Learning classification application developed using the **K-Nearest Neighbors (KNN) algorithm**.

The main objective of this project is to predict whether a bank customer will leave the bank or continue using its services based on customer-related information such as credit score, country, tenure, account balance, number of products, credit card ownership, active membership, and estimated salary.

The project uses a supervised Machine Learning approach to analyze customer data and classify customers into two categories: **Churn (1)** and **Not Churn (0)**.

The KNN algorithm identifies the nearest data points based on distance and predicts the class of a new customer using the majority class among its nearest neighbors.

The model achieved an accuracy of **81.20%** on the test dataset.

## 🎯 Project Objectives

- To analyze bank customer information.
- To understand customer churn patterns.
- To perform data preprocessing and cleaning.
- To convert categorical data into numerical values.
- To apply feature scaling using StandardScaler.
- To split the dataset into training and testing sets.
- To implement the K-Nearest Neighbors classification algorithm.
- To predict whether a customer will leave the bank.
- To evaluate model performance using classification metrics.

## 🛠️ Technologies and Libraries Used

- **Programming Language:** Python
- **Platform:** Jupyter Notebook
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Data Preprocessing:** LabelEncoder, StandardScaler
- **Machine Learning Algorithm:** K-Nearest Neighbors (KNN)
- **Model Evaluation:** Scikit-learn

## 📂 Dataset Information

The project uses a bank customer dataset containing 10,000 records and 12 columns.

### Dataset Columns

| Column Name | Description |
|---|---|
| customer_id | Unique identification number of the customer |
| credit_score | Credit score of the customer |
| country | Customer's country |
| gender | Gender of the customer |
| age | Age of the customer |
| tenure | Number of years the customer has been with the bank |
| balance | Customer's bank account balance |
| products_number | Number of bank products used by the customer |
| credit_card | Indicates whether the customer owns a credit card |
| active_member | Indicates whether the customer is an active bank member |
| estimated_salary | Estimated annual salary of the customer |
| churn | Target variable indicating whether the customer left the bank |

### Target Column

**Churn**

- `0` – Customer did not leave the bank.
- `1` – Customer left the bank.

## 📊 Dataset Information

- **Total Records:** 10,000
- **Total Original Columns:** 12
- **Training Records:** 7,000
- **Testing Records:** 3,000
- **Input Features After Preprocessing:** 8
- **Target Variable:** Churn

## ⚙️ Project Workflow

1. Import the required Python libraries.
2. Load the bank customer dataset.
3. Explore the dataset using head(), tail(), shape, columns, and dtypes.
4. Check missing values.
5. Convert categorical columns into appropriate data types.
6. Remove unnecessary columns.
7. Perform exploratory data analysis.
8. Visualize country-wise customer distribution.
9. Visualize customer churn distribution.
10. Apply Label Encoding to the country column.
11. Separate independent and dependent variables.
12. Split the dataset into training and testing sets.
13. Apply feature scaling using StandardScaler.
14. Build the KNN classification model.
15. Train the model using training data.
16. Predict customer churn using testing data.
17. Evaluate model performance using accuracy score.
18. Generate the confusion matrix.
19. Generate the classification report.
20. Visualize the confusion matrix.

# 💻 Implementation – Step-by-Step Code Explanation

## Step 1: Import Required Libraries

Import the necessary libraries for data analysis, visualization, preprocessing, model building, and evaluation.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

**Explanation:**

- NumPy: Performs numerical operations.
- Pandas: Loads and analyzes the dataset.
- Matplotlib: Creates graphical visualizations.

## Step 2: Load the Dataset

```python
df = pd.read_csv("bank.csv")
df
```

**Explanation:**

The `read_csv()` function loads the bank customer dataset into a Pandas DataFrame.

## Step 3: Understand the Dataset

### Check Dataset Shape

```python
df.shape
```

**Output:**

```text
(10000, 12)
```

The dataset contains 10,000 rows and 12 columns.

### Check Column Names

```python
df.columns
```

### Check Data Types

```python
df.dtypes
```

### Display First Five Records

```python
df.head()
```

### Display Last Five Records

```python
df.tail()
```

**Explanation:**

These functions help understand the dataset structure, column names, data types, and sample records.

## Step 4: Convert Categorical Columns

```python
df["country"] = df["country"].astype("object")

df["gender"] = df["gender"].astype("object")

df.dtypes
```

**Explanation:**

The `astype("object")` method converts the country and gender columns into object data types.

## Step 5: Check Missing Values

```python
df.isnull().sum()
```

**Output:**

The notebook shows zero missing values in all 12 columns.

**Explanation:**

The `isnull().sum()` function identifies the number of missing values in each column.

## Step 6: Remove Unnecessary Columns

```python
df.drop(
    ["customer_id", "gender", "age"],
    axis=1,
    inplace=True
)

df.columns
```

**Explanation:**

The following columns are removed:

- customer_id
- gender
- age

The remaining columns are used for further analysis and model development.

## Step 7: Analyze Customer Distribution by Country

```python
df1 = df["country"].value_counts()

df1
```

**Output:**

```text
France     5014
Germany    2509
Spain      2477
```

### Visualize Country Distribution

```python
plt.bar(df1.index, df1.values, color="blue")

plt.xlabel("Country")
plt.ylabel("Count")
plt.title("Country Count")

plt.show()
```

**Explanation:**

The bar chart displays the distribution of customers across different countries.

## Step 8: Analyze Customer Churn Distribution

```python
df2 = df["churn"].value_counts()

df2
```

**Output:**

```text
0    7963
1    2037
```

### Visualize Churn Distribution

```python
plt.bar(df2.index, df2.values, color="purple")

plt.xlabel("Churn")
plt.ylabel("Count")
plt.title("Customer Churn Distribution")

plt.show()
```

**Explanation:**

The visualization shows the number of customers who stayed with the bank and the number of customers who left.

- 0 represents customers who stayed.
- 1 represents customers who left.

## Step 9: Apply Label Encoding

```python
from sklearn.preprocessing import LabelEncoder

lab = LabelEncoder()

df["country"] = lab.fit_transform(df["country"])
```

**Explanation:**

Label Encoding converts categorical country names into numerical values.

This makes the categorical country column suitable for the numerical Machine Learning workflow used in this notebook.

## Step 10: Check Updated Data Types

```python
df.dtypes
```

**Explanation:**

After Label Encoding, all remaining columns are numerical.

## Step 11: Separate Independent Variables (X)

```python
x = df.iloc[:, :-1].values

x
```

**Explanation:**

The independent variables contain all input features except the last column.

The model uses these features to predict customer churn.

### Check Dimensions

```python
print(x.ndim)
```

**Output:**

```text
2
```

The independent variable is a two-dimensional array.

## Step 12: Separate Dependent Variable (Y)

```python
y = df.iloc[:, -1].values

y
```

**Explanation:**

The dependent variable contains the target column `churn`.

It represents the actual customer churn status.

### Check Dimensions

```python
print(y.ndim)
```

**Output:**

```text
1
```

The dependent variable is a one-dimensional array.

## Step 13: Split the Dataset

```python
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=42
)
```

**Explanation:**

The dataset is divided into two parts:

- Training Data: 70% (7,000 records)
- Testing Data: 30% (3,000 records)

`random_state=42` ensures reproducibility of the split.

## Step 14: Feature Scaling Using StandardScaler

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaler.fit(x_train)

x_train = scaler.transform(x_train)

x_test = scaler.transform(x_test)
```

**Explanation:**

StandardScaler standardizes the numerical features so that they have comparable scales.

Feature scaling is important for KNN because it uses distance calculations to identify neighboring data points.

The scaler is fitted only on the training data and then applied to both training and testing data.

## Step 15: Build the KNN Classification Model

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=7)

knn.fit(x_train, y_train)

y_pred = knn.predict(x_test)

y_pred
```

**Explanation:**

- KNeighborsClassifier creates the KNN classification model.
- `n_neighbors=7` selects the seven nearest neighbors.
- `fit()` trains the model.
- `predict()` predicts customer churn for the testing data.

The model classifies customers based on the majority class among their seven nearest neighbors.

## Step 16: Predict New Customer Churn

```python
new_customer = [[501, 34, 4, 115046.74, 4, 1, 74940.5, 0]]

new_customer_scaled = scaler.transform(new_customer)

prediction = knn.predict(new_customer_scaled)

print(prediction)
```

**Sample Output:**

```text
[1]
```

**Explanation:**

The output `1` indicates that the model predicts the customer will leave the bank.

**Note:** The example preserves the notebook's input values. For a valid new prediction, the country value must use the encoding learned from the training data (0, 1, or 2), and the input feature order must match the training columns.

## Step 17: Confusion Matrix

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

cm
```

**Output:**

```text
[[2253  163]
 [ 401  183]]
```

**Explanation:**

A confusion matrix evaluates the classification model by comparing actual values with predicted values.

| Metric | Value |
|---|---:|
| True Negative (TN) | 2253 |
| False Positive (FP) | 163 |
| False Negative (FN) | 401 |
| True Positive (TP) | 183 |

## Step 18: Calculate Accuracy Score

```python
from sklearn.metrics import accuracy_score

score = accuracy_score(y_test, y_pred)

print(score)
```

**Output:**

```text
0.812
```

**Accuracy: 81.20%**

**Explanation:**

Accuracy measures the proportion of correctly predicted observations out of all testing observations.

Formula:

`Accuracy = (Correct Predictions / Total Predictions) × 100`

The model achieved an accuracy of 81.20%.

## Step 19: Classification Report

```python
from sklearn.metrics import classification_report

report = classification_report(y_test, y_pred)

print(report)
```

**Output:**

```text
              precision    recall  f1-score   support

           0       0.85      0.93      0.89      2416
           1       0.53      0.31      0.39       584

    accuracy                           0.81      3000
   macro avg       0.69      0.62      0.64      3000
weighted avg       0.79      0.81      0.79      3000
```

**Explanation:**

- Precision: Measures how many predicted positive observations are actually positive.
- Recall: Measures how many actual positive observations are correctly identified.
- F1-Score: Represents the balance between precision and recall.
- Support: Indicates the number of actual observations in each class.

## Step 20: Visualize the Confusion Matrix

```python
from sklearn.metrics import ConfusionMatrixDisplay

lab = [0, 1]

cmd = ConfusionMatrixDisplay(
    cm,
    display_labels=lab
)

cmd.plot()

plt.show()
```

**Explanation:**

The confusion matrix visualization provides a graphical representation of the model's correct and incorrect predictions.

# 📊 Final Model Results

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| Algorithm | KNN |
| Number of Neighbors (K) | 7 |
| Training Data | 70% |
| Testing Data | 30% |
| Total Testing Records | 3000 |
| Correct Predictions | 2436 |
| Incorrect Predictions | 564 |
| Accuracy | **81.20%** |

## 📌 Output Columns and Their Importance

| Column Name | Role | Description |
|---|---|---|
| credit_score | Input | Customer credit score |
| country | Input | Encoded customer country |
| tenure | Input | Customer relationship duration |
| balance | Input | Bank account balance |
| products_number | Input | Number of bank products |
| credit_card | Input | Credit card ownership status |
| active_member | Input | Active membership status |
| estimated_salary | Input | Customer estimated salary |
| churn | Output | Customer churn prediction (0 or 1) |

**Output Column: churn**

- `0` – Customer is predicted to stay with the bank.
- `1` – Customer is predicted to leave the bank.

## 📈 Key Findings

- The dataset contains 10,000 customer records.
- France has the highest number of customers in the dataset.
- A total of 2,037 customers belong to the churn class.
- The KNN model uses seven nearest neighbors.
- The model achieved 81.20% test accuracy.
- The recall for the churn class is 0.31, indicating that the model misses some customers who actually leave.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/poornimag2020/REPOSITORY-NAME.git
```

### Step 2: Install Required Libraries

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Step 3: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 4: Load the Dataset

Keep `bank.csv` in the appropriate working directory alongside the notebook.

### Step 5: Run the Notebook

Open `knn.ipynb` and execute the cells sequentially.

### Step 6: View the Results

Check the predicted churn values, accuracy score, classification report, and confusion matrix.

## 🔮 Future Enhancements

- Improve churn prediction using hyperparameter tuning.
- Compare KNN with Random Forest, Decision Tree, and Logistic Regression.
- Apply more advanced encoding techniques for categorical variables.
- Improve recall for customers belonging to the churn class.
- Develop an interactive Streamlit application.
- Create a customer churn dashboard.
- Deploy the trained model as a web application.

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Data loading and exploration using Pandas.
- Data preprocessing and categorical encoding.
- Exploratory Data Analysis using Matplotlib.
- Independent and dependent variable separation.
- Training and testing data splitting.
- Feature scaling using StandardScaler.
- KNN classification using Scikit-learn.
- Model prediction and evaluation.
- Confusion matrix and classification report interpretation.

This project helped me understand how Machine Learning classification algorithms can be applied to real-world banking problems.

## 👩‍💻 Author

**Poornima G**

Aspiring Data Scientist | Python | Machine Learning | Deep Learning

- **GitHub:** [github.com/poornimag2020](https://github.com/poornimag2020)
- **LinkedIn:** [linkedin.com/in/poornima-g](https://www.linkedin.com/in/poornima-g-/)

## 🔖 Hashtags

#MachineLearning #KNN #KNNAlgorithm #BankCustomerChurn #ChurnPrediction #Python #ScikitLearn #DataScience #MachineLearningProject #Classification #DataAnalysis #Matplotlib #StandardScaler #JupyterNotebook #PredictiveAnalytics

---

⭐ If you find this project useful, feel free to star the repository!

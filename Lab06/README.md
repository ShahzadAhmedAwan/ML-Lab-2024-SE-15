<div align="center">

# Lab 06 · Multiple Linear Regression

### CS-3105 · Machine Learning Lab

*Implementation documentation: approach, function signatures and observations for every task.*

<br>

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Normal%20Equation-013243?style=flat-square&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-One--Hot%20Encoding-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LinearRegression-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![CLO](https://img.shields.io/badge/CLO-7-0F766E?style=flat-square)
![Level](https://img.shields.io/badge/Bloom-C--3%20Apply-334155?style=flat-square)
![Seed](https://img.shields.io/badge/random__state-42-DC2626?style=flat-square)

<br>

| 8 | 19 | 1 | 2 | 30+ |
|:---:|:---:|:---:|:---:|:---:|
| **Tasks** | **Parts** | **Dataset** | **Subsets** | **Functions documented** |

</div>

<br>

## 👤 Submission details

| Field | Detail |
|:--|:--|
| **Student** | [Shahzad Ahmed Awan](https://github.com/ShahzadAhmedAwan) |
| **Roll No** | 2024-SE-15 |
| **Instructor** | Engr. Muhammad Awais |
| **Course** | CS-3105 Machine Learning Lab, Lab 06 |
| **Outcome** | CLO 7 · Cognitive C-3 (Apply) · PLO 4 Investigation |
| **Environment** | Python 3.9+ in Jupyter or Google Colab |
| **Libraries** | `numpy`, `pandas`, `matplotlib`, `scikit-learn` |
| **Deadline** | As announced in class, 11:59 PM PKT |

---

## 📑 Contents

| # | Section | # | Section |
|:-:|:--|:-:|:--|
| 1 | [Overview and workflow](#-overview-and-workflow) | 9 | [Task 6 · Simple vs multiple](#-task-6--simple-vs-multiple-compared-fairly) |
| 2 | [Dataset](#-dataset) | 10 | [Task 7 · Residuals and predictions](#-task-7--residuals-and-predictions) |
| 3 | [Lab at a glance](#-lab-at-a-glance) | 11 | [Task 8 · Reflection](#-task-8--reflection) |
| 4 | [Task 1 · Corolla GLI, two features](#-task-1--corolla-gli-with-two-features) | 12 | [Function reference](#-function-reference) |
| 5 | [Task 2 · Normal equation](#-task-2--least-squares-with-two-features-the-normal-equation) | 13 | [Formula cheat sheet](#-formula-cheat-sheet) |
| 6 | [Task 3 · One feature or two](#-task-3--one-feature-or-two) | 14 | [Key learnings](#-key-learnings) |
| 7 | [Task 4 · Six popular cars](#-task-4--six-popular-cars) | 15 | [Pitfalls](#-common-pitfalls) |
| 8 | [Task 5 · One-hot and the split](#-task-5--one-hot-encoding-and-the-split) | 16 | [Running the notebook](#-running-the-notebook) |

---

## 🔄 Overview and workflow

Lab 05 predicted a Corolla GLI price from **one** input (age). Lab 06 keeps the same method, least squares, and adds more inputs: first two numeric features solved with the normal equation by hand, then a text feature (the car model) turned into numbers with one-hot encoding.

```mermaid
flowchart LR
    A["Corolla GLI, two features<br/><sub>Task 1</sub>"] --> B["Normal equation<br/><sub>Task 2</sub>"]
    B --> C["One feature or two<br/><sub>Task 3</sub>"]
    C --> D["Six cars, one-hot<br/><sub>Tasks 4 to 5</sub>"]
    D --> E["Simple vs multiple<br/><sub>Task 6</sub>"]
    E --> F["Residuals, predict, reflect<br/><sub>Tasks 7 to 8</sub>"]
```

| Phase | Tasks | Parts | Focus |
|:--|:-:|:-:|:--|
| Explore two features | 1 | 3 | Filter Corolla GLI, `KM_k`, correlation table, two scatter plots |
| Normal equation | 2 | 4 | Column of 1s, XᵀX, Xᵀy, inverse, match with `LinearRegression` |
| One feature or two | 3 | 1 | Age only, km only, Age + km: coefficients, test MAE, test R² |
| Six cars | 4 to 5 | 6 | Filter six models, `CNG` flag, `get_dummies(drop_first=True)`, one split |
| Compare | 6 | 2 | Full model coefficients, Age only vs all features on one test set |
| Check and use | 7 to 8 | 3 | Residual plot, five worst errors, three new predictions, reflection |

**Working rules followed throughout**

| Rule | How it is applied |
|:--|:--|
| Labelled output | Every print starts with its task ID, for example `T6b:` |
| Fixed seed | `train_test_split(..., test_size=0.2, random_state=42)` for every split |
| Train on train only | Normal equation and every `fit` use the training rows only |
| Judge on test | Every reported MAE, RMSE and R² comes from the unseen test ads |
| One split for the six-car models | `Xc_train`, `Xc_test` are created once in Task 5 and reused in Tasks 6 and 7 |
| Drop one dummy | `drop_first=True` avoids the dummy variable trap |
| Same columns for new rows | New cars are reindexed to `X.columns` before `predict` |
| Words in Markdown | Written answers sit in Markdown cells, not inside code cells |
| Run top to bottom | Saved after Restart and Run All |

---

## 📊 Dataset

| Dataset | Variables | Shape | Content | Source |
|:--|:--|:-:|:--|:--|
| 🚗 Clean car ads | `Brand`, `Condition`, `Fuel`, `KMs Driven`, `Model`, `Price`, `Registered City`, `Transaction Type`, `Year`, `Price_lakh`, `Age` | (20,484, 11) | Cleaned OLX Pakistan used-car ads, the same file as Lab 05 | OLX Pakistan, Open Data Pakistan 2021 |
| 🎯 `gli` subset | Same 11 columns + `KM_k` | (719, 12) | Corolla GLI, Cash, `Year` 2005 to 2018, `Price_lakh` 5 to 40, `KMs Driven` 1,000 to 300,000 | Derived in Task 1a |
| 🚙 `cars` subset | Same 11 columns + `KM_k`, `CNG` | (3,828, 13) | Six popular models, Cash, Petrol or CNG, 2005 to 2018 | Derived in Task 4a |

**Filter used to build `gli` (Task 1a)**

| Condition | Code | Why |
|:--|:--|:--|
| Model is Corolla GLI | `df["Model"] == "Corolla GLI"` | One car model keeps the comparison fair |
| Cash ads only | `df["Transaction Type"] == "Cash"` | Installment prices are not full prices |
| Model years 2005 to 2018 | `df["Year"].between(2005, 2018)` | Same range as Lab 05 |
| Price 5 to 40 lakh | `df["Price_lakh"].between(5, 40)` | Removes fake and extreme prices |
| Mileage 1,000 to 300,000 km | `df["KMs Driven"].between(1000, 300000)` | New in Lab 06: removes missing, placeholder and impossible readings |

**Filter used to build `cars` (Task 4a)**

| Condition | Code | Why |
|:--|:--|:--|
| Six models | `df["Model"].isin(six)` | Mehran VXR, Alto, Cultus VXR, City IVTEC, Civic VTi Oriel Prosmatec, Corolla GLI |
| Cash, 2005 to 2018 | `Transaction Type`, `Year.between(2005, 2018)` | Same rules as `gli` |
| Petrol or CNG | `df["Fuel"].isin(["Petrol", "CNG"])` | Keeps the fuel feature a simple yes/no |
| Price 1 to 40 lakh | `df["Price_lakh"].between(1, 40)` | Wider floor because Mehran and Alto are cheap cars |
| Mileage 1,000 to 300,000 km | `df["KMs Driven"].between(1000, 300000)` | Same as `gli` |
| Rename Civic | `replace({"Civic VTi Oriel Prosmatec": "Civic"})` | Short readable column names after one-hot |

**Variables used by the models**

| Role | Column | Type | Meaning |
|:--|:--|:-:|:--|
| Feature | `Age` | int64 | `2020 - Year`, in years |
| Feature | `KM_k` | float64 | Kilometres driven, in **thousands** |
| Feature | `CNG` | int64 | 1 = CNG, 0 = petrol |
| Feature | `Model_...` | int64 | One yes/no column per model, Alto is the baseline |
| Target | `Price_lakh` | float64 | Asking price in lakh PKR (1 lakh = 100,000 rupees) |

---

## 🧭 Lab at a glance

| Task | Topic | Core technique | Main signature | Headline result |
|:-:|:--|:--|:--|:--|
| 1 | Explore | Filter, `corr`, scatter plots | `df[["Age","KM_k","Price_lakh"]].corr()` | 719 ads, r(Age, KM_k) = 0.695 |
| 2 | Normal equation | XᵀX, Xᵀy, inverse | `np.linalg.inv(XtX) @ Xty` | b = [23.6805, -0.9899, -0.0115] |
| 3 | One or two features | Compare three models | `LinearRegression().fit(X[feats], y)` | km adds almost nothing: MAE 1.054 to 1.033 |
| 4 | Six cars | Filter, `KM_k`, `CNG` | `Series.isin(values)` | 3,828 ads |
| 5 | One-hot | Dummy columns, one split | `pd.get_dummies(..., drop_first=True, dtype=int)` | 3,062 train, 766 test, baseline Alto |
| 6 | Simple vs multiple | Same test set, three metrics | `r2_score(y_true, y_pred)` | MAE 3.081 to 1.243, R² 0.539 to 0.897 |
| 7 | Residuals, predictions | Residual plot, worst five, reindex | `new_X.reindex(columns=X.columns, fill_value=0)` | 2016 Civic 20.01 lakh |
| 8 | Reflection | Written summary | n/a | Buyer gets MAE, teacher gets R² |

**Self-checks from the lab sheet**

| Check | Expected | Notebook |
|:--|:-:|:-:|
| Corolla GLI ads | 719 | 719 ✅ |
| r(Age, KM_k) | 0.69 | 0.695 ✅ |
| `XᵀX[0,0]` (training rows) | 575 | 575 ✅ |
| Coefficients b | 23.68, -0.990, -0.0115 | 23.6805, -0.9899, -0.0115 ✅ |
| Six-car ads | 3,828 | 3,828 ✅ |
| Split | 3,062 / 766 | 3,062 / 766 ✅ |
| Age only, test | MAE 3.08, R² 0.54 | 3.081, 0.539 ✅ |
| All features, test | MAE 1.24, R² 0.90 | 1.243, 0.897 ✅ |
| `Model_Civic` | about 8.93 | 8.9331 ✅ |
| 2016 Civic | about 20.0 lakh | 20.01 ✅ |

---

## ✅ Task 1 · Corolla GLI with two features

| Input | Technique | Output |
|:--|:--|:--|
| `pakistan_used_cars_clean.csv` | Masks, `KM_k`, correlation, side-by-side scatter plots | `gli` (719 × 12), correlation table, one figure with two plots |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Filter and add `KM_k` | Five masks joined with `&`, `.copy()`, then km divided by 1,000 | `Series.between(left, right)` | (719, 12) |
| b | Correlation table | Pearson correlation of three columns | `df.corr()` | See table below |
| c | Two scatter plots | `plt.subplots(1, 2)`, title, labels | `ax.scatter(x, y, alpha=0.5)` | Tight band for age, wide cloud for km |

**1b · Correlation table**

| | Age | KM_k | Price_lakh |
|:--|--:|--:|--:|
| **Age** | 1.000 | 0.695 | **-0.900** |
| **KM_k** | 0.695 | 1.000 | **-0.691** |
| **Price_lakh** | -0.900 | -0.691 | 1.000 |

**Observations**

| Point | Finding |
|:--|:--|
| Stronger feature | **Age** (r = -0.900) is more strongly related to price than `KM_k` (r = -0.691) |
| Shape | The age scatter is a tight downward band, the km scatter is much more spread out |
| Features related? | **Yes**, r(Age, KM_k) = 0.695: older cars have been driven more |
| What it means | The two features partly carry the same information, so they share the credit and a coefficient must be read *holding the other fixed* |

---

## ✅ Task 2 · Least squares with two features: the normal equation

| Input | Technique | Output |
|:--|:--|:--|
| `gli[["Age", "KM_k"]]`, `gli["Price_lakh"]` | Split, then the normal equation in NumPy, then a check with scikit-learn | `b` (3 numbers), `np.allclose` result |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Split 80 / 20 | Fixed seed | `train_test_split(X, y, test_size=0.2, random_state=42)` | 575 train, 144 test |
| b | XᵀX and Xᵀy | Column of 1s first, then `@` on the training rows | `np.c_[np.ones(n), X_train]` · `Xb.T @ Xb` | 3 × 3 matrix and 3-vector |
| c | Solve for b | Invert XᵀX and multiply | `np.linalg.inv(XtX) @ Xty` | b₀ = 23.6805, b_Age = -0.9899, b_KM_k = -0.0115 |
| d | Compare with scikit-learn | `np.allclose` on the three numbers | `np.allclose(a, b)` | **True** |

**Shapes after the split**

| Array | Shape |
|:--|:-:|
| `X_train` | (575, 2) |
| `X_test` | (144, 2) |
| `y_train` | (575,) |
| `y_test` | (144,) |

**2b · Matrices on the training data**

```text
X'X = [[    575.      3837.     40182.36]
       [   3837.     30667.    322111.43]
       [  40182.36  322111.43 3970422.83]]

X'y = [  9355.28  56795.21 586957.41]
```

**The four steps (same as the lecture)**

```text
1  write     Xb  = np.c_[np.ones(len(X_train)), X_train]
2  multiply  XtX = Xb.T @ Xb          Xty = Xb.T @ y_train
3  invert    np.linalg.inv(XtX)
4  multiply  b   = inv @ Xty
```

**2 · What the numbers mean for a Corolla GLI**

| Parameter | Value | Meaning |
|:--|:--|:--|
| b₀ | **23.68 lakh** | Predicted price at Age = 0 and KM_k = 0. The starting point of the plane, not a real car |
| b_Age | **-0.990 lakh per year** | *Holding `KM_k` fixed*, each extra year lowers the predicted price by about 0.99 lakh |
| b_KM_k | **-0.0115 lakh per 1,000 km** | *Holding `Age` fixed*, each extra 1,000 km lowers the predicted price by about 0.0115 lakh, so about 1.15 lakh per 100,000 km |
| Check | `np.allclose` is True | scikit-learn solves the same least squares problem internally |

---

## ✅ Task 3 · One feature or two?

| Input | Technique | Output |
|:--|:--|:--|
| `X_train`, `X_test` from Task 2 | Three models on the same split, test metrics | One table: features, coefficients, test MAE, test R² |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Compare three feature sets | Loop over `["Age"]`, `["KM_k"]`, `["Age","KM_k"]` | `mean_absolute_error(y_test, pred)` · `r2_score(y_test, pred)` | See table below |

**3a · Test set results (144 ads)**

| Features | Coefficients | Test MAE (lakh) | Test R² |
|:--|:--|--:|--:|
| Age | -1.1127 | 1.054 | 0.873 |
| KM_k | -0.0575 | 2.100 | 0.440 |
| Age + KM_k | -0.9899, -0.0115 | **1.033** | **0.876** |

**Observations**

| Point | Finding |
|:--|:--|
| Why km shrinks | Alone, `KM_k` = -0.0575 per 1,000 km. With `Age` in the model it falls to -0.0115, about five times smaller, because high-km cars are also old cars (r = 0.695) |
| Did km help? | **Barely.** MAE improved from 1.054 to 1.033 lakh (about Rs 2,000) and R² from 0.873 to 0.876 |
| Why so little | Age alone already explains most of the price (R² 0.873), while km alone is much weaker (R² 0.440, MAE 2.10 lakh), and most of what km says is already said by age |

---

## ✅ Task 4 · Six popular cars

| Input | Technique | Output |
|:--|:--|:--|
| `df` | Filter six models, rename Civic, add `KM_k` and `CNG`, count, median | `cars` (3,828 × 13) |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Filter, rename, new columns | `isin` for models and fuel, `replace` for Civic, comparison for `CNG` | `Series.isin(values)` · `Series.replace(mapping)` | (3,828, 13) |
| b | Ads per model | Count each model | `Series.value_counts()` | See table below |
| c | Median price per model | Group, median, sort ascending | `df.groupby("Model")["Price_lakh"].median()` | See table below |

**4b and 4c · Ads and median price per model**

| Model | Ads | Median price (lakh) |
|:--|--:|--:|
| Mehran VXR | 422 | 4.500 |
| Alto | 971 | 5.400 |
| Cultus VXR | 1,107 | 6.600 |
| City IVTEC | 286 | 13.925 |
| Civic | 318 | 14.500 |
| Corolla GLI | 724 | 16.000 |

The median price differs strongly by model (4.5 to 16 lakh), which is why age alone cannot price all six cars.

---

## ✅ Task 5 · One-hot encoding and the split

| Input | Technique | Output |
|:--|:--|:--|
| `cars` | `pd.get_dummies` with `drop_first=True`, one 80 / 20 split | `X` (8 columns), `Xc_train`, `Xc_test`, `yc_train`, `yc_test` |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | One-hot encode `Model` | Replace the text column by 0/1 columns, drop the first | `pd.get_dummies(df, columns=["Model"], drop_first=True, dtype=int)` | 8 columns |
| b | First row and its model | `iloc[0]` and a label lookup with `loc` | `X.iloc[0]` · `cars.loc[X.index[0], "Model"]` | Age 10, KM_k 94, CNG 0, all `Model_` = 0, an **Alto** |
| c | One split for every model | Fixed seed, reused in Tasks 6 and 7 | `train_test_split(X, y, test_size=0.2, random_state=42)` | 3,062 train, 766 test |

**5a · Columns of `X`**

```text
['Age', 'KM_k', 'CNG', 'Model_City IVTEC', 'Model_Civic',
 'Model_Corolla GLI', 'Model_Cultus VXR', 'Model_Mehran VXR']
```

**Observations**

| Point | Finding |
|:--|:--|
| Model with no column | **Alto.** `get_dummies` sorts the models alphabetically and `drop_first=True` removes the first one. Alto is the **baseline** |
| All-zero `Model_` row | The car is an Alto. Every other `Model_` coefficient reads "this many lakh more or less than an Alto of the same age, km and fuel" |
| Why drop one column | The six model columns always add up to 1, which copies the column of 1s that carries the intercept. Then XᵀX cannot be inverted (the *dummy variable trap*) |
| Why not number the models | Codes such as Alto = 1, Mehran = 2, Civic = 3 would tell the model that a Civic is "3 Altos" and that price changes in equal steps |

---

## ✅ Task 6 · Simple vs multiple, compared fairly

| Input | Technique | Output |
|:--|:--|:--|
| `Xc_train`, `Xc_test`, `yc_train`, `yc_test` | `LinearRegression` on all columns, then Age only, same test set | Named coefficients and one comparison table |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Full model | Fit on all 8 columns, print intercept and named coefficients | `pd.Series(model.coef_, index=X.columns)` | See table below |
| b | Age only vs all features | One helper `evaluate(name, cols)` used for both models on the same test ads | `mean_squared_error` · `np.sqrt` | See table below |

**6a · Full model (intercept 14.4986 lakh)**

| Feature | Coefficient | Reading (each one holding all the others fixed) |
|:--|--:|:--|
| `Age` | -0.6786 | Each extra year lowers the price by about 0.68 lakh |
| `KM_k` | -0.0118 | Each extra 1,000 km lowers the price by about 0.012 lakh, 100,000 km cost about 1.2 lakh |
| `CNG` | -0.1022 | A CNG car is about 0.10 lakh cheaper than a petrol car of the same model, age and km |
| `Model_City IVTEC` | +5.2120 | About 5.2 lakh dearer than an Alto |
| `Model_Civic` | **+8.9331** | About 8.9 lakh dearer than an Alto |
| `Model_Corolla GLI` | +6.8303 | About 6.8 lakh dearer than an Alto |
| `Model_Cultus VXR` | +0.2580 | About 0.3 lakh dearer than an Alto |
| `Model_Mehran VXR` | -2.9758 | About 3.0 lakh cheaper than an Alto |

**6b · Same 766 test ads**

| Model | Features | Test MAE (lakh) | Test RMSE | Test R² |
|:--|:-:|--:|--:|--:|
| Age only | 1 | 3.081 | 3.878 | 0.539 |
| **All features** | 8 | **1.243** | **1.831** | **0.897** |

**Observations**

| Point | Finding |
|:--|:--|
| MAE | Fell from 3.08 to 1.24 lakh: the typical miss is now about 1.2 lakh instead of 3.1 |
| R² | Rose from 0.54 to 0.90. Guessing the average price leaves 100 % of the error, the age-only line removed 54 % of it and the full model removes 90 % |
| Biggest gain | The model columns. With age alone, a 5-year-old Mehran and a 5-year-old Civic get the same price |
| Units warning | `KM_k` = -0.0118 looks tiny only because it is per 1,000 km. About 1.7 years of age (at 0.68 lakh per year) cost the same as 100,000 km |
| R² is not accuracy | 0.90 does not mean 90 % of the prices are right. It means 90 % of the guessing error is removed |

---

## ✅ Task 7 · Residuals and predictions

| Input | Technique | Output |
|:--|:--|:--|
| Full model, `Xc_test` | Residual plot, ranking by absolute error, prediction on new rows | One figure, a five-row table, three prices |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Residual plot | Residual against predicted price, dashed zero line, title and labels | `plt.scatter(pred, resid)` · `plt.axhline(0, linestyle="--")` | U-shaped curve, one negative prediction |
| b | Five largest errors | Absolute error, sort, take five | `df.sort_values("|Error|", ascending=False).head(5)` | See table below |
| c | Three new cars | `Age = 2020 - Year`, `get_dummies`, reindex to training columns | `new_X.reindex(columns=X.columns, fill_value=0)` | 20.01, 4.93, 12.37 lakh |

**7b · Five largest test errors (prices in lakh)**

| Model | Year | KMs Driven | Fuel | Actual | Predicted | Abs error | Verdict |
|:--|:-:|--:|:--|--:|--:|--:|:--|
| Civic | 2015 | 75,000 | Petrol | 2.00 | 19.16 | 17.16 | Data mistake (a 2015 Civic never costs 2 lakh) |
| Civic | 2018 | 1,000 | Petrol | 30.72 | 22.06 | 8.66 | Model limit (flat age slope, km on the filter floor) |
| Civic | 2017 | 32,000 | Petrol | 28.65 | 21.02 | 7.63 | Model limit |
| Civic | 2017 | 20,000 | Petrol | 28.75 | 21.16 | 7.59 | Model limit |
| Alto | 2018 | 1,234 | CNG | 5.50 | 13.02 | 7.52 | Model limit, possibly a data issue |

**7c · Predictions for new cars (Age = 2020 - Year)**

| Car | Year | Km | Fuel | Predicted price (lakh) |
|:--|:-:|--:|:--|--:|
| Civic | 2016 | 60,000 | Petrol | **20.01** |
| Mehran VXR | 2012 | 90,000 | CNG | **4.93** |
| Cultus VXR | 2017 | 30,000 | Petrol | **12.37** |

Each price is only reliable to about ±1.2 lakh (the test MAE) and only for 2005 to 2018 and these six models.

**Observations**

| Point | Finding |
|:--|:--|
| Model or data? | **Both.** The largest error is a data mistake, the next four are limits of the model |
| Residual plot | Not a flat band: it curves upward at both ends and one test ad gets a negative predicted price (about -1.95 lakh), so one straight-line slope cannot fit every model |
| Hidden assumption | **One shared age slope (-0.68 lakh per year) and one km slope for all six models.** A Civic loses far more lakh per year than an Alto. The model columns only move the line up or down, never tilt it |
| Other assumptions | Prices fall in a straight line, and CNG has the same effect on every model |

---

## ✅ Task 8 · Reflection

| Question | Answer |
|:--|:--|
| Lab 05 vs Lab 06 | Lab 05 fitted a line with two numbers from age. Lab 06 puts many features in one equation, so every feature gets its own coefficient and the model tells a Civic from an Alto. Test MAE fell from 3.08 to 1.24 lakh |
| "Holding other features fixed" | A coefficient is the price change when only that feature goes up by one unit and everything else stays the same, for example -0.68 lakh per year for cars with the same km, fuel and model |
| Why drop one dummy | The six model columns add up to the column of 1s that carries the intercept, so XᵀX cannot be inverted. The dropped model (Alto) becomes the baseline |
| Number for a car buyer | **MAE** (about ±1.2 lakh), because it is in lakh and says directly how far off an estimate is likely to be |
| Number for the teacher | **R²** (0.90), because it has no units and shows how much better the model is than guessing the average price |

---

## 📚 Function reference

**Loading and preparing**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `pd.read_csv` | `pd.read_csv(filepath_or_buffer)` | DataFrame | Load the clean car ads | Setup |
| `Series.between` | `Series.between(left, right, inclusive="both")` | Boolean mask | Year, price and km ranges | 1, 4 |
| `Series.isin` | `Series.isin(values)` | Boolean mask | Six models, Petrol or CNG | 4 |
| `df[mask]` | `df[boolean_series]` | Rows where True | Build `gli` and `cars` | 1, 4 |
| `df.copy` | `df.copy()` | Independent copy | Safe subsets that can get new columns | 1, 4 |
| `Series.replace` | `Series.replace(mapping)` | Series | Rename the long Civic name | 4 |
| `Series.astype` | `Series.astype(dtype)` | Series | `CNG` as 0 / 1 | 4 |
| `df.corr` | `df.corr()` | Correlation table | Age, `KM_k`, price | 1 |
| `Series.value_counts` | `Series.value_counts()` | Counts per value | Ads per model | 4 |
| `df.groupby` | `df.groupby(by)[col].median()` | Median per group | Median price per model | 4 |
| `pd.get_dummies` | `pd.get_dummies(data, columns, drop_first=False, dtype=bool)` | DataFrame with 0/1 columns | One-hot encode `Model` | 5, 7 |
| `df.reindex` | `df.reindex(columns, fill_value=0)` | DataFrame in the given column order | New rows match training columns | 7 |
| `pd.DataFrame` | `pd.DataFrame(dict)` | DataFrame | New cars, result tables | 3, 6, 7 |
| `df.iloc` · `df.loc` | `df.iloc[0]` · `df.loc[labels, cols]` | Row or selection | First row, details of test ads | 5, 7 |
| `df.sort_values` | `df.sort_values(by, ascending=True)` | Sorted table | Median prices, largest errors | 4, 7 |
| `df.to_string` | `df.to_string(index=False)` | Plain text table | Clean printed tables | 3, 6, 7 |

**Splitting and training**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `train_test_split` | `train_test_split(*arrays, test_size=0.25, random_state=None)` | Train and test parts | 80 / 20 splits | 2, 5 |
| `LinearRegression` | `LinearRegression(fit_intercept=True)` | Model object | Simple and multiple regression | 2, 3, 6 |
| `model.fit` | `model.fit(X, y)` | The fitted model | Learn coefficients from training data | 2, 3, 6 |
| `model.predict` | `model.predict(X)` | Array of predictions | Test and new-car prices | 3, 6, 7 |
| `model.coef_` · `intercept_` | attributes | Array, number | Read the coefficients | 2, 3, 6 |

**NumPy**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `np.c_` | `np.c_[a, b]` | Joined columns | Column of 1s next to X | 2 |
| `np.ones` | `np.ones(n)` | Array of 1s | Intercept column | 2 |
| `np.linalg.inv` | `np.linalg.inv(a)` | Inverse matrix | (XᵀX)⁻¹ | 2 |
| `@` | `a @ b` | Matrix product | XᵀX, Xᵀy, b | 2 |
| `np.allclose` | `np.allclose(a, b)` | Boolean | Normal equation vs scikit-learn | 2 |
| `np.r_` | `np.r_[a, b]` | Joined 1-D arrays | Intercept and coefficients in one vector | 2 |
| `np.sqrt` | `np.sqrt(a)` | Square root | RMSE | 6 |
| `np.round` | `np.round(a, decimals)` | Rounded array | Tidy printed matrices | 2, 3 |

**Metrics**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `mean_absolute_error` | `mean_absolute_error(y_true, y_pred)` | MAE | Typical miss, in lakh | 3, 6 |
| `mean_squared_error` | `mean_squared_error(y_true, y_pred)` | MSE | RMSE | 6 |
| `r2_score` | `r2_score(y_true, y_pred)` | R² | Share of error removed vs guessing the mean | 3, 6 |

**Plotting**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `plt.subplots` | `plt.subplots(nrows, ncols, figsize)` | Figure and axes | Two plots side by side | 1 |
| `ax.scatter` · `plt.scatter` | `scatter(x, y, alpha=1, color=None)` | Point plot | Price vs age, price vs km, residuals | 1, 7 |
| `plt.axhline` | `plt.axhline(y=0, color=None, linestyle="-")` | Horizontal line | Zero line on the residual plot | 7 |
| `set_title` · `set_xlabel` · `set_ylabel` | `ax.set_title(text)` | Labels | Title and axis labels on every plot | 1, 7 |

---

## 🧩 Formula cheat sheet

| Quantity | Formula | Meaning |
|:--|:--|:--|
| Many inputs | `y_hat = b0 + b1*x1 + b2*x2 + ... + bp*xp` | One coefficient per feature |
| Normal equation | `b = (X'X)^-1 X'y` | All coefficients in one step |
| Column of 1s | First column of `X` | Carries the intercept b₀ |
| Residual | `e = y - y_hat` | Actual minus predicted |
| MAE | `mean(abs(e))` | Typical miss, in lakh |
| RMSE | `sqrt(mean(e^2))` | Typical miss, punishes big errors more |
| R² | `1 - SSE / SST` | Share of the guessing error removed |
| Dummy rule | `k` categories, `k - 1` columns | The dropped one is the baseline |

| Metric | Age only | All features | Verdict |
|:--|--:|--:|:--|
| Test MAE | 3.081 lakh | 1.243 lakh | Number to tell a buyer |
| Test RMSE | 3.878 | 1.831 | Big misses also shrank |
| Test R² | 0.539 | 0.897 | Strong, not "90 % accurate" |

---

## 💡 Key learnings

| # | Learning | Evidence from this lab |
|:-:|:--|:--|
| 1 | Check how features relate before modelling | r(Age, KM_k) = 0.695 warned that the two share information |
| 2 | The normal equation is four steps | Write, multiply, invert, multiply gave b = [23.68, -0.990, -0.0115] and matched scikit-learn |
| 3 | A coefficient needs "holding fixed" | -0.990 lakh per year only means cars with the same km |
| 4 | Correlated features share the credit | km dropped from -0.0575 to -0.0115 once age was in |
| 5 | More features are not always better | Adding km to age moved MAE only from 1.054 to 1.033 |
| 6 | Text must become numbers the right way | One-hot columns, not codes 1, 2, 3 |
| 7 | Drop one dummy | `drop_first=True` avoids the dummy variable trap and sets Alto as baseline |
| 8 | Compare models on one split | Same 766 test ads for Age only and all features |
| 9 | Report MAE first, R² second | MAE 1.24 lakh tells a buyer the miss, R² 0.90 tells how much better than guessing |
| 10 | Check units before judging size | `KM_k` = -0.0118 is per 1,000 km, about 1.2 lakh per 100,000 km |
| 11 | Residuals reveal what R² hides | The U-shape and one negative prediction show one shared slope is too simple |
| 12 | Big errors can be data mistakes | A 2015 Civic listed at 2.00 lakh |

---

## 🚧 Common pitfalls

| Pitfall | Where it appears | Remedy |
|:--|:--|:--|
| Forgetting the column of 1s | Task 2b | `np.c_[np.ones(n), X_train]` |
| Using test rows in the normal equation | Task 2b | Build `Xb` from `X_train` only |
| Comparing models on different splits | Tasks 5 to 6 | Split once, reuse `Xc_train` and `Xc_test` |
| Keeping all dummy columns | Task 5a | `drop_first=True` |
| Numbering the models | Task 5 | One-hot encode instead |
| Reading `KM_k` size without its unit | Task 6 | The coefficient is per 1,000 km |
| Reading R² as accuracy | Task 6 | Say "90 % of the guessing error is removed" and quote MAE |
| Column mismatch when predicting | Task 7c | `reindex(columns=X.columns, fill_value=0)` |
| Age for new cars | Task 7c | `Age = 2020 - Year`, the same rule as the data |
| Treating every large error as a model fault | Task 7b | Check the ad: a 2015 Civic at 2.00 lakh is a data mistake |
| Using the model outside its range | Task 7c | Only 2005 to 2018 and these six models |
| Saving without outputs | Submission | Runtime → Restart and run all, then save |

---

## 🚀 Running the notebook

| Step | Google Colab (recommended) | Local Jupyter |
|:-:|:--|:--|
| 1 | Open colab.research.google.com and sign in | Install `notebook`, `pandas`, `numpy`, `matplotlib` and `scikit-learn` with pip |
| 2 | File → Upload notebook, choose `Lab06.ipynb`, then upload `pakistan_used_cars_clean.csv` from the folder icon | Put `Lab06.ipynb` and `pakistan_used_cars_clean.csv` in one folder, start Jupyter and open the notebook |
| 3 | Runtime → Restart and run all | Kernel → Restart and Run All |

**Reproducibility**

| Item | How the output stays the same |
|:--|:--|
| Splits | `random_state=42` gives the same 575 / 144 and 3,062 / 766 ads every run |
| No other randomness | Least squares has one exact answer, so the models never change |
| Fixed input | The same cleaned CSV as Lab 05 is used by everyone |
| Self-checks | `np.allclose` confirms NumPy and scikit-learn agree in Task 2, and every lab-sheet check above matches |

**Repository layout**

| Path | Content |
|:--|:--|
| `ML-Lab-2024-SE-15/Lab05/` | Simple linear regression lab |
| `ML-Lab-2024-SE-15/Lab06/Lab06.ipynb` | Solutions: 8 tasks, written answers, reflection |
| `ML-Lab-2024-SE-15/Lab06/pakistan_used_cars_clean.csv` | Cleaned car ads (20,484 × 11) |
| `ML-Lab-2024-SE-15/Lab06/README.md` | This document |

---

<div align="center">

**Shahzad Ahmed Awan** ·
[GitHub: @ShahzadAhmedAwan](https://github.com/ShahzadAhmedAwan)

</div>

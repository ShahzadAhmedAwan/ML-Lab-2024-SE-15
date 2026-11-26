<div align="center">

# Lab 05 · Simple Linear Regression

### CS-3105 · Machine Learning Lab

*Implementation documentation: approach, function signatures and observations for every task.*

<br>

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Least%20Squares-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LinearRegression-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![CLO](https://img.shields.io/badge/CLO-7-0F766E?style=flat-square)
![Level](https://img.shields.io/badge/Bloom-C--3%20Apply-334155?style=flat-square)
![Seed](https://img.shields.io/badge/random__state-42-DC2626?style=flat-square)

<br>

| 8 | 22 | 1 | 1 | 25+ |
|:---:|:---:|:---:|:---:|:---:|
| **Tasks** | **Parts** | **Dataset** | **Model** | **Functions documented** |

</div>

<br>

## 👤 Submission details

| Field | Detail |
|:--|:--|
| **Student** | [Shahzad Ahmed Awan](https://github.com/ShahzadAhmedAwan) |
| **Roll No** | 2024-SE-15 |
| **Instructor** | Engr. Muhammad Awais |
| **Course** | CS-3105 Machine Learning Lab, Lab 05 |
| **Outcome** | CLO 7 · Cognitive C-3 (Apply) · PLO 4 Investigation |
| **Environment** | Python 3.9+ in Jupyter or Google Colab |
| **Libraries** | `numpy`, `pandas`, `matplotlib`, `scikit-learn` |
| **Deadline** | As announced in class, 11:59 PM PKT |

---

## 📑 Contents

| # | Section | # | Section |
|:-:|:--|:-:|:--|
| 1 | [Overview and workflow](#-overview-and-workflow) | 9 | [Task 6 · Visualise](#-task-6--visualise-the-line-and-the-errors) |
| 2 | [Dataset](#-dataset) | 10 | [Task 7 · Use the model](#-task-7--use-the-model) |
| 3 | [Lab at a glance](#-lab-at-a-glance) | 11 | [Task 8 · Reflection](#-task-8--reflection) |
| 4 | [Task 1 · Load and explore](#-task-1--load-and-explore-the-real-data) | 12 | [Function reference](#-function-reference) |
| 5 | [Task 2 · Split](#-task-2--features-target-and-the-traintest-split) | 13 | [Formula cheat sheet](#-formula-cheat-sheet) |
| 6 | [Task 3 · Least squares](#-task-3--least-squares-with-numpy) | 14 | [Key learnings](#-key-learnings) |
| 7 | [Task 4 · scikit-learn](#-task-4--train-with-scikit-learn) | 15 | [Pitfalls](#-common-pitfalls) |
| 8 | [Task 5 · Evaluate](#-task-5--evaluate-on-the-test-set) | 16 | [Running the notebook](#-running-the-notebook) |

---

## 🗺️ Overview and workflow

```mermaid
flowchart LR
    A["Load and explore<br/><sub>Task 1</sub>"] --> B["Split<br/><sub>Task 2</sub>"]
    B --> C["Train<br/><sub>Tasks 3 to 4</sub>"]
    C --> D["Evaluate<br/><sub>Task 5</sub>"]
    D --> E["Visualise<br/><sub>Task 6</sub>"]
    E --> F["Use and reflect<br/><sub>Tasks 7 to 8</sub>"]
```

| Phase | Tasks | Parts | Focus |
|:--|:-:|:-:|:--|
| Load and explore | 1 | 5 | Filter one model, summary statistics, correlation, scatter plot |
| Split | 2 | 2 | 2-D `X`, 1-D `y`, 80 / 20 split with a fixed seed |
| Train | 3 to 4 | 5 | Least squares by hand in NumPy, then `LinearRegression` |
| Evaluate | 5 | 4 | MAE, MSE, RMSE, R², train vs test, mean baseline |
| Visualise | 6 | 3 | Fitted line, residual plot, five worst predictions |
| Use and reflect | 7 to 8 | 3 | Predict new cars, spot extrapolation, written reflection |

**Working rules followed throughout**

| Rule | How it is applied |
|:--|:--|
| Labelled output | Every print starts with its task ID, for example `T5a:` |
| Fixed seed | `train_test_split(..., test_size=0.2, random_state=42)` |
| Train on train only | Task 3 and Task 4 use `X_train` and `y_train`, never the test set |
| Judge on test | Every reported score in Task 5 comes from the unseen 160 ads |
| 2-D features | `X = gli[["Age"]]` (double brackets), `y = gli["Price_lakh"]` |
| Words in Markdown | Written answers sit in Markdown cells, not inside code cells |
| Run top to bottom | Saved after Restart and Run All |

---

## 📊 Dataset

| Dataset | Variables | Shape | Content | Source |
|:--|:--|:-:|:--|:--|
| 🚗 Clean car ads | `Brand`, `Condition`, `Fuel`, `KMs Driven`, `Model`, `Price`, `Registered City`, `Transaction Type`, `Year`, `Price_lakh`, `Age` | (20,484, 11) | Cleaned OLX Pakistan used-car ads, output of Lab 03 | OLX Pakistan, Open Data Pakistan 2021 |
| 🎯 `gli` subset | Same 11 columns | (796, 11) | Corolla GLI, Cash, `Year` 2005 to 2018, `Price_lakh` 5 to 40 | Derived in Task 1b |

**Filter used to build `gli`**

| Condition | Code | Why |
|:--|:--|:--|
| Model is Corolla GLI | `df["Model"] == "Corolla GLI"` | One car model keeps the comparison fair |
| Cash ads only | `df["Transaction Type"] == "Cash"` | Installment prices are not full prices (Lab 03, Task 4h) |
| Model years 2005 to 2018 | `df["Year"].between(2005, 2018)` | Ages 2 to 15 with enough ads in each year |
| Price 5 to 40 lakh | `df["Price_lakh"].between(5, 40)` | Removes fake and extreme prices |

**Variables used by the model**

| Role | Column | Type | Meaning |
|:--|:--|:-:|:--|
| Feature `X` | `Age` | int64 | `2020 - Year`, in years |
| Target `y` | `Price_lakh` | float64 | Asking price in lakh PKR (1 lakh = 100,000 rupees) |

---

## 🧭 Lab at a glance

| Task | Topic | Core technique | Main signature | Headline result |
|:-:|:--|:--|:--|:--|
| 1 | Explore | Filter, `describe`, `corr` | `Series.corr(other)` | 796 ads, correlation -0.896 |
| 2 | Split | Hold out unseen data | `train_test_split(X, y, test_size=0.2, random_state=42)` | 636 train, 160 test |
| 3 | Least squares | Closed-form slope and intercept | `np.sum((x - x_bar) * (y - y_bar)) / np.sum((x - x_bar) ** 2)` | b₁ = -1.146, b₀ = 23.967 |
| 4 | scikit-learn | `LinearRegression` | `model.fit(X_train, y_train)` | Same slope and intercept |
| 5 | Evaluate | MAE, RMSE, R², baseline | `r2_score(y_true, y_pred)` | MAE 1.185 lakh, R² 0.845 |
| 6 | Visualise | Line and residual plots | `plt.scatter(x, y)` · `plt.axhline(0)` | Mild curve, worst error is a data mistake |
| 7 | Use | Predict new ages | `model.predict(DataFrame)` | 2018: 21.67 lakh, 1995: -4.68 lakh |
| 8 | Reflection | Written summary | n/a | Tell the buyer "within about 1.2 lakh" |

---

## ✅ Task 1 · Load and explore the real data

| Input | Technique | Output |
|:--|:--|:--|
| `pakistan_used_cars_clean.csv` | Filter with masks, describe, correlate, plot | `gli` (796 × 11) and a scatter plot |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Load and print shape | Read the CSV | `pd.read_csv(filepath)` · `df.shape` | (20,484, 11) |
| b | Keep Corolla GLI, Cash, 2005 to 2018, 5 to 40 lakh | Four masks joined with `&`, then `.copy()` | `Series.between(left, right)` | (796, 11) |
| c | Summary of `Age` and `Price_lakh` | Select two columns, describe | `df.describe()` | See table below |
| d | Correlation | Pearson correlation of two columns | `Series.corr(other)` | **-0.896** |
| e | Scatter plot | Price against age with title, labels, grid | `plt.scatter(x, y, alpha=0.5)` | Clear downward band |

**1c · Summary statistics (796 ads)**

| Statistic | Age (years) | Price_lakh |
|:--|--:|--:|
| mean | 6.45 | 16.59 |
| std | 3.11 | 3.98 |
| min | 2 | 6.54 |
| 25 % | 4 | 13.50 |
| 50 % | 6 | 16.50 |
| 75 % | 9 | 19.50 |
| max | 15 | 30.00 |

**Is a straight line a sensible model? Yes.**

| Point | Finding |
|:--|:--|
| Strength | Correlation of -0.896 is a strong negative relationship, so older cars cost less |
| Shape | The scatter plot is a downward band, from about 22 to 25 lakh at age 2 to about 8 to 11 lakh at age 15 |
| Slight bend | Prices fall faster in the first years (about 23.5 lakh at age 2 to about 18 lakh at age 5) than later (about 12.5 lakh at age 10 to about 9 lakh at age 15) |
| Exceptions | A few 2018 ads listed at about 6.5 to 13 lakh sit far from the band, but they are rare |
| Verdict | A line is a good approximation, not a perfect one, and a sensible first model |

---

## ✅ Task 2 · Features, target and the train/test split

| Input | Technique | Output |
|:--|:--|:--|
| `gli` | Select `X` and `y`, hold out 20 % | `X_train`, `X_test`, `y_train`, `y_test` |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | `X` as a 2-D table, `y` as 1-D | Double brackets for `X`, single for `y` | `gli[["Age"]]` · `gli["Price_lakh"]` | `X` (796, 1), `y` (796,) |
| b | 80 / 20 split | Fixed seed for repeatable results | `train_test_split(X, y, test_size=0.2, random_state=42)` | 636 train, 160 test |

| Array | Shape |
|:--|:-:|
| `X_train` | (636, 1) |
| `X_test` | (160, 1) |
| `y_train` | (636,) |
| `y_test` | (160,) |

**Observations**

| Point | Finding |
|:--|:--|
| Why 2-D | scikit-learn expects a table of features, so `gli[["Age"]]` works and `gli["Age"]` raises an error |
| Why split | The test ads must stay unseen, otherwise the score only measures memory |
| Why `random_state=42` | Every run gives the same split, so every number below is reproducible |

---

## ✅ Task 3 · Least squares with NumPy

| Input | Technique | Output |
|:--|:--|:--|
| `X_train`, `y_train` only | Closed-form least squares, no scikit-learn | Means, slope b₁, intercept b₀ |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Means x̄ and ȳ | Average of each training column | `np.mean(a)` | x̄ = 6.3821 years, ȳ = 16.6533 lakh |
| b | Slope and intercept | Apply the least squares formulas | `np.sum(a)` | b₁ = -1.146, b₀ = 23.9669 |
| c | Meaning with units | Written answer | n/a | See below |

**Formulas**

```text
b1 = sum((x - x_bar) * (y - y_bar)) / sum((x - x_bar) ** 2)
b0 = y_bar - b1 * x_bar
```

**3c · What the numbers mean for a Corolla GLI**

| Parameter | Value | Meaning |
|:--|:--|:--|
| Slope b₁ | **-1.146 lakh per year** | Each extra year of age lowers the expected price by about 1.15 lakh (roughly Rs 114,600) on average |
| Intercept b₀ | **23.97 lakh** | The line's price at age 0, so about 23.97 lakh for a brand-new car. The ads start at age 2, so this is the line extended back to the start |

---

## ✅ Task 4 · Train with scikit-learn

| Input | Technique | Output |
|:--|:--|:--|
| `X_train`, `y_train` | `LinearRegression` and a comparison with Task 3 | `model` with `coef_` and `intercept_` |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Create, fit, read parameters | Fit on training data only | `LinearRegression().fit(X, y)` · `model.coef_` · `model.intercept_` | Slope -1.146, intercept 23.9669 |
| b | Compare with NumPy | Check numerically, not by eye | `np.isclose(a, b)` | Both `True` |

**Observations**

| Point | Finding |
|:--|:--|
| Same answer | scikit-learn solves the same least squares problem, so it matches the hand formulas |
| `coef_` is an array | One feature gives one slope, read as `model.coef_[0]` |
| Why `np.isclose` | Floating point numbers can differ in the last digits, so `==` is unsafe |

---

## ✅ Task 5 · Evaluate on the test set

| Input | Technique | Output |
|:--|:--|:--|
| `model`, `X_test`, `y_test` | Formulas in NumPy, check with `sklearn.metrics`, baseline | MAE, MSE, RMSE, R², train vs test |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Four metrics by formula | Errors = actual - predicted | `np.mean(np.abs(e))` · `np.mean(e ** 2)` · `np.sqrt(mse)` · `1 - sse / sst` | See table below |
| b | Check with scikit-learn | Compare each metric | `mean_absolute_error` · `mean_squared_error` · `r2_score` | All `True` |
| c | Train R² against test R² | Score both sets | `r2_score(y_true, y_pred)` | 0.790 and 0.845 |
| d | Baseline | Predict the training mean for every ad | `np.full(n, y_train.mean())` | MAE 3.504, R² -0.006 |

**Formulas used in 5a**

```text
e    = y - y_hat
MAE  = mean(|e|)
MSE  = mean(e ** 2)
RMSE = sqrt(MSE)
R2   = 1 - SSE / SST,  SSE = sum(e ** 2),  SST = sum((y - mean(y)) ** 2)
```

**Test set results (160 ads)**

| Metric | Model | Baseline (training mean) |
|:--|--:|--:|
| MAE | **1.185 lakh** | 3.504 lakh |
| MSE | 2.704 lakh² | n/a |
| RMSE | 1.644 lakh | n/a |
| R² | **0.845** | -0.006 |

| Check | Train | Test |
|:--|--:|--:|
| R² | 0.790 | 0.845 |

**Observations**

| Point | Finding |
|:--|:--|
| MAE in words | On a typical unseen ad the predicted price is off by about 1.19 lakh (roughly Rs 118,500), in either direction |
| RMSE vs MAE | RMSE (1.644) is larger than MAE (1.185) because squaring makes a few big misses count more |
| R² in words | Age alone explains about 84.5 % of the variation in test prices. This is **not** 84.5 % accuracy: R² compares the line with simply guessing the average price |
| What is left | The other 15.5 % comes from things the model does not see, such as kilometres, condition and wrong listings |
| Overfitting | **No.** Test R² (0.845) is not below train R² (0.790). A line with two parameters has almost no room to memorise. The small gap comes from which ads landed in each set |
| Versus baseline | Guessing the mean gives R² of about 0, so it is no better than guessing. The model's MAE is about 3 times smaller (66.2 % lower) |

---

## ✅ Task 6 · Visualise the line and the errors

| Input | Technique | Output |
|:--|:--|:--|
| `model`, train and test sets, residuals | Matplotlib plots and a sorted table | Two figures and the five worst predictions |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | Line over the data | Train ads grey, test ads blue, red fitted line | `plt.scatter(...)` · `plt.plot(x, model.predict(...))` | Line follows the band |
| b | Residual plot | Residual against predicted price, dashed line at 0 | `plt.axhline(0, linestyle="--")` | Mostly random band, mild curve |
| c | Five largest errors | Absolute error, sort, take top 5 | `df.sort_values("Abs error", ascending=False).head(5)` | See table below |

**6c · Five largest test errors (prices in lakh)**

| Year | KMs Driven | Registered City | Actual | Predicted | Abs error | Verdict |
|:-:|--:|:--|--:|--:|--:|:--|
| 2018 | NaN | Unknown | 10.80 | 21.67 | 10.87 | Data mistake |
| 2006 | 220,000 | Islamabad | 11.85 | 7.92 | 3.93 | Model limit (high price for its age) |
| 2018 | NaN | Unknown | 25.00 | 21.67 | 3.33 | Model limit (line under-predicts new cars) |
| 2018 | NaN | Unknown | 25.00 | 21.67 | 3.33 | Model limit (line under-predicts new cars) |
| 2018 | 300 | Unknown | 25.00 | 21.67 | 3.33 | Model limit (line under-predicts new cars) |

**Observations**

| Point | Finding |
|:--|:--|
| Funnel or curve | No strong funnel, but a **mild curve**: residuals are positive for the oldest and newest cars and mostly negative in the middle, so the line under-predicts both ends |
| Spread | Slightly wider for the newest cars, partly because of a few odd ads |
| Vertical stripes | `Age` takes whole numbers, so every car of one age gets one predicted price |
| Biggest error | A 2018 car at 10.80 lakh against 21.67 predicted. The typical 2018 ad is about 23.5 lakh, so this looks like a wrong price or a down payment entered as the price. Three other 2018 ads at 10 to 10.8 lakh show the same pattern |
| Other four | Three 2018 ads at 25 lakh sit about 3.3 lakh above the line, and a 2006 car with 220,000 km asks 11.85 lakh against 7.92. A model that only knows age cannot see mileage or condition |

---

## ✅ Task 7 · Use the model

| Input | Technique | Output |
|:--|:--|:--|
| Trained `model`, new ages | Predict from a DataFrame with an `Age` column | Prices for 2018, 2015, 2010 and 1995 |

| Part | Goal | Approach | Function signature | Result |
|:-:|:--|:--|:--|:--|
| a | 2018, 2015, 2010 Corolla GLI | Age = 2020 - year, column named `Age` | `model.predict(pd.DataFrame({"Age": [...]}))` | 21.67, 18.24, 12.51 lakh |
| b | 1995 Corolla GLI (age 25) | Same call, age far outside the data | `model.predict(pd.DataFrame({"Age": [25]}))` | **-4.68 lakh** |

| Year | Age | Predicted price (lakh) | Inside trained range (2 to 15)? |
|:-:|:-:|--:|:-:|
| 2018 | 2 | 21.67 | Yes |
| 2015 | 5 | 18.24 | Yes |
| 2010 | 10 | 12.51 | Yes |
| 1995 | 25 | -4.68 | **No** |

**Is the 1995 answer believable? No.**

| Point | Finding |
|:--|:--|
| Impossible value | A car cannot have a negative price |
| Cause | **Extrapolation.** The model learned from ages 2 to 15 only, and age 25 is far outside |
| Why a line fails | A straight line falls forever, while real prices flatten at some floor value |
| Safe use | The predictions for 2018, 2015 and 2010 are inside the learned range, so they are believable |

---

## ✅ Task 8 · Reflection

| Question | Answer |
|:--|:--|
| Steps followed | Load cleaned file, filter to 796 Corolla GLI cash ads, split 80 / 20 with `random_state=42`, least squares in NumPy on training data, confirm with scikit-learn, test on 160 unseen ads |
| Why judge on the test set | The model has never seen those ads, while a training score only shows how well it fits data it already learned from |
| Number for a car buyer | The **test MAE of about 1.2 lakh**, because "usually within 1.2 lakh" is easy to understand and R² is not a percentage of accuracy. Also, the error is about a third of the baseline's 3.5 lakh |
| Limitation of age alone | Ignores kilometres, condition and city, so two cars of the same age get the same price, and the line should not be used beyond ages 2 to 15 |

---

## 📚 Function reference

**Loading and preparing**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `pd.read_csv` | `pd.read_csv(filepath_or_buffer)` | DataFrame | Load the clean car ads | 1 |
| `df.shape` | attribute | (rows, columns) | Print sizes at every step | 1, 2 |
| `Series.between` | `Series.between(left, right, inclusive="both")` | Boolean mask | Years 2005 to 2018, price 5 to 40 lakh | 1 |
| `df[mask]` | `df[boolean_series]` | Rows where True | Build `gli` | 1 |
| `df.copy` | `df.copy()` | Independent copy | Safe `gli` that can be edited | 1 |
| `df.describe` | `df.describe()` | Count, mean, std, quartiles | Summary of `Age` and `Price_lakh` | 1 |
| `Series.corr` | `Series.corr(other, method="pearson")` | Correlation coefficient | Age against price | 1 |
| `df.round` | `df.round(decimals=0)` | Rounded values | Tidy printed tables | 1 |

**Splitting and training**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `train_test_split` | `train_test_split(*arrays, test_size=0.25, random_state=None)` | Train and test parts of each array | 80 / 20 split | 2 |
| `LinearRegression` | `LinearRegression(fit_intercept=True)` | Model object | Simple linear regression | 4 |
| `model.fit` | `model.fit(X, y)` | The fitted model | Learn slope and intercept from training data | 4 |
| `model.predict` | `model.predict(X)` | Array of predictions | Test, train and new-car prices | 5, 6, 7 |
| `model.coef_` | attribute | Array of slopes | Slope b₁ (`coef_[0]`) | 4 |
| `model.intercept_` | attribute | Number | Intercept b₀ | 4 |
| `Series.to_numpy` | `Series.to_numpy()` | NumPy array | Feed columns to NumPy formulas | 3, 5 |

**NumPy**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `np.mean` | `np.mean(a)` | Average | x̄, ȳ, MAE, MSE | 3, 5 |
| `np.sum` | `np.sum(a)` | Total | Numerator and denominator of b₁, SSE, SST | 3, 5 |
| `np.abs` | `np.abs(a)` | Absolute values | MAE and largest errors | 5, 6 |
| `np.sqrt` | `np.sqrt(a)` | Square root | RMSE | 5 |
| `np.isclose` | `np.isclose(a, b)` | Boolean | Compare NumPy with scikit-learn | 4, 5 |
| `np.full` | `np.full(shape, fill_value)` | Constant array | Baseline predictions | 5 |
| `np.arange` | `np.arange(start, stop)` | Evenly spaced values | Ages along the fitted line | 6 |

**Metrics**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `mean_absolute_error` | `mean_absolute_error(y_true, y_pred)` | MAE | Check the formula, baseline MAE | 5 |
| `mean_squared_error` | `mean_squared_error(y_true, y_pred)` | MSE | Check the formula and RMSE | 5 |
| `r2_score` | `r2_score(y_true, y_pred)` | R² | Train, test and baseline R² | 5 |

**Plotting and sorting**

| Function | Signature | Returns | Used in this lab for | Tasks |
|:--|:--|:--|:--|:-:|
| `plt.scatter` | `plt.scatter(x, y, color=None, alpha=1, label=None)` | Point plot | Data, train and test ads, residuals | 1, 6 |
| `plt.plot` | `plt.plot(x, y, color=None, linewidth=1)` | Line plot | Fitted line | 6 |
| `plt.axhline` | `plt.axhline(y=0, color=None, linestyle="-")` | Horizontal line | Zero line on the residual plot | 6 |
| `plt.title` · `xlabel` · `ylabel` | `plt.title(text)` | Labels | Title and axis labels on every plot | 1, 6 |
| `plt.legend` · `grid` | `plt.legend()` · `plt.grid(alpha=0.3)` | Legend, grid | Readable plots | 6 |
| `df.sort_values` | `df.sort_values(by, ascending=True)` | Sorted table | Largest errors first | 6 |
| `df.loc` | `df.loc[row_labels, col_labels]` | Label-based selection | Details of the test ads | 6 |

---

## 🧩 Formula cheat sheet

| Quantity | Formula | Meaning |
|:--|:--|:--|
| Line | `y_hat = b0 + b1 * x` | Predicted price for age `x` |
| Slope | `b1 = sum((x - x_bar)(y - y_bar)) / sum((x - x_bar)^2)` | Change in price per extra year |
| Intercept | `b0 = y_bar - b1 * x_bar` | Predicted price at age 0 |
| Residual | `e = y - y_hat` | Actual minus predicted |
| MAE | `mean(abs(e))` | Typical miss, in lakh |
| MSE | `mean(e^2)` | Average squared miss, in lakh squared |
| RMSE | `sqrt(MSE)` | Typical miss, punishes big errors more |
| R² | `1 - SSE / SST` | Share of variation explained compared with the mean |

| Metric | Model | Verdict |
|:--|--:|:--|
| Slope | -1.146 lakh per year | Older means cheaper |
| Test MAE | 1.185 lakh | Number to tell a buyer |
| Test R² | 0.845 | Strong, not "84.5 % accurate" |

---

## 💡 Key learnings

| # | Learning | Evidence from this lab |
|:-:|:--|:--|
| 1 | Look at the data before choosing a model | Correlation -0.896 and a downward band justified a line |
| 2 | Compare one model of car at a time | Filtering to Corolla GLI cash ads removed brand, model and payment differences |
| 3 | Always split before training | 636 ads to learn from, 160 kept unseen |
| 4 | Least squares is just two formulas | NumPy gave b₁ = -1.146 and b₀ = 23.967, and scikit-learn matched |
| 5 | Judge on the test set | Test R² 0.845 is the honest score |
| 6 | A baseline gives a score its meaning | Guessing the mean gave MAE 3.504, the model gave 1.185 |
| 7 | R² is not accuracy | 84.5 % of variation explained, yet a typical miss of 1.2 lakh |
| 8 | Residuals reveal what R² hides | A mild curve shows the line under-predicts the oldest and newest cars |
| 9 | Big errors can be data mistakes | A 2018 car at 10.8 lakh was probably a wrong price |
| 10 | Never trust a prediction outside the data | 1995 gave -4.68 lakh, an impossible price |

---

## ⚠️ Common pitfalls

| Pitfall | Where it appears | Remedy |
|:--|:--|:--|
| 1-D `X` passed to `fit` | Task 2a | Use double brackets: `gli[["Age"]]` |
| Fitting or scoring on the wrong set | Tasks 3 to 5 | Train on train, report on test |
| Forgetting `random_state` | Task 2b | `random_state=42` for a repeatable split |
| Comparing floats with `==` | Task 4b | `np.isclose` |
| Reading R² as accuracy | Task 5 | Report MAE in lakh and explain R² as "variation explained" |
| Judging overfitting by one number | Task 5c | Compare train and test R² |
| Treating all large errors as model faults | Task 6c | Check the ad: a price of 10.8 lakh for a 2018 car is a data mistake |
| Residual plot stripes | Task 6b | Expected, because `Age` has whole-number values |
| Wrong column name in `predict` | Task 7a | Build `pd.DataFrame({"Age": [...]})` so it matches training |
| Using the line far from the data | Task 7b | Stay inside ages 2 to 15 |
| Saving without outputs | Submission | Runtime → Restart and run all, then save |

---

## 🚀 Running the notebook

| Step | Google Colab (recommended) | Local Jupyter |
|:-:|:--|:--|
| 1 | Open colab.research.google.com and sign in | Install `notebook`, `pandas`, `numpy`, `matplotlib` and `scikit-learn` with pip |
| 2 | File → Upload notebook, choose `Lab05.ipynb`, then upload `pakistan_used_cars_clean.csv` from the folder icon | Put `Lab05.ipynb` and `pakistan_used_cars_clean.csv` in one folder, start Jupyter and open the notebook |
| 3 | Runtime → Restart and run all | Kernel → Restart and Run All |

**Reproducibility**

| Item | How the output stays the same |
|:--|:--|
| Split | `random_state=42` gives the same 636 / 160 ads every run |
| No other randomness | Least squares has one exact answer, so the model never changes |
| Fixed input | The same cleaned CSV from Lab 03 is used by everyone |
| Self-checks | `np.isclose` confirms NumPy and scikit-learn agree in Tasks 4 and 5 |

**Repository layout**

| Path | Content |
|:--|:--|
| `ML-Lab-2024-SE-15/Lab03/` | Pandas cleaning lab, produces the clean CSV |
| `ML-Lab-2024-SE-15/Lab05/Lab05.ipynb` | Solutions: 8 tasks, written answers, reflection |
| `ML-Lab-2024-SE-15/Lab05/pakistan_used_cars_clean.csv` | Cleaned car ads (20,484 × 11) |
| `ML-Lab-2024-SE-15/Lab05/README.md` | This document |

---

<div align="center">

**Shahzad Ahmed Awan** ·
[GitHub: @ShahzadAhmedAwan](https://github.com/ShahzadAhmedAwan)

</div>

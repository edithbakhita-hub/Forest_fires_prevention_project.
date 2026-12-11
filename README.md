
# Forest Fires Prevention: Predictive Modeling and Risk Analysis

##  Project Overview
This repository contains a comprehensive data science project aimed at supporting forestry management and emergency response teams. By analyzing the UCI Forest Fires dataset, this project investigates the environmental and geographic factors that contribute to fire size and severity. 

The goal is to provide data-driven insights to help allocate firefighting resources efficiently and predict areas at high risk of severe wildfires.

##  Dataset
* **Source:** [UCI Machine Learning Repository - Forest Fires](https://archive.ics.uci.edu/ml/datasets/Forest+Fires)
* **Features:** 12 attributes including spatial coordinates, Fine Fuel Moisture Code (FFMC), Drought Code (DC), temperature, relative humidity, wind, and rain.
* **Target Variable:** Burned area (in hectares) and a derived binary classification (High-Risk vs. Low-Risk).

##  Methodology (CRISP-DM)
The project follows the Cross-Industry Standard Process for Data Mining (CRISP-DM):

1. **Data Understanding & EDA:** Explored correlations, distributions, and identified severe right-skewness in the target variable (`area`). Applied a `log1p` transformation to normalize the target.

2. **Feature Engineering:** Created dummy variables for months/days, quadratic terms for weather indices, and interaction terms between key weather predictors.

3. **Regression Modeling (OLS):** Developed baseline, quadratic, interaction, and full models. Diagnostics (Q-Q plots, Residual plots, Cook's Distance) revealed severe multicollinearity and extreme outliers, causing OLS to fail (negative Test \(R^2\)).

4. **Regularization:** Applied Ridge and Lasso regression using `scikit-learn` to combat overfitting. Ridge significantly outperformed OLS, while Lasso performed feature selection by zeroing out 53 of 54 features. 

5. **Classification Modeling:** Converted the target into a binary variable (75th percentile threshold = 6.57 hectares). Trained a Logistic Regression model with `class_weight='balanced'` to handle the 75/25 class imbalance.

6. **Assumption Checks:** Calculated Variance Inflation Factor (VIF) to identify multicollinearity, revealing high scores for August, September, and the Duff Code (DC).

##  Key Insights
* **Weather drives fire size:** FFMC, DMC, and temperature are the most critical weather predictors, though they lose significance in raw OLS due to multicollinearity. 

* **Ridge is the winner for regression:** Ridge regression stabilized the erratic coefficients of the interaction terms, yielding the lowest test MSE and preventing overfitting. 

* **Classification is challenging:** The Logistic Regression model achieved ~60% accuracy but struggled with precision/recall on high-risk fires. This indicates that weather alone is insufficient; geographic data (vegetation density, elevation) is needed for better predictive power.

* **Day of the week is irrelevant:** Adding day-of-the-week dummies did not improve model performance or significance.

##  Recommendations
1. **Deploy Ridge Regression** for estimating expected burned area and resource sizing. 
2. **Use Logistic Regression** as a triage/early-warning system to flag high-probability severe fires based on real-time weather indices.
3. **Avoid Pure OLS** for this dataset due to severe multicollinearity and outlier sensitivity.
4. **Enrich the Dataset:** Integrate GIS data (topography, fuel load, proximity to urban areas) to improve both regression and classification accuracy.

##  Technologies Used
* **Python 3**
* **Pandas & NumPy** (Data manipulation)
* **Matplotlib & Seaborn** (Data visualization)
* **Statsmodels** (OLS Regression, VIF, Diagnostics)
* **Scikit-Learn** (Ridge, Lasso, Logistic Regression, StandardScaler, Metrics)

##  Repository Structure
* `Forest_fires_prevention_project.ipynb`: The main Jupyter Notebook containing all code, visualizations, and interpretations.
* `README.md`: Project overview and summary.

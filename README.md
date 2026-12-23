# Cognifyz Technologies – Data Science Internship

## Project Overview

This repository contains the tasks and projects completed during my **Data Science Internship at Cognifyz Technologies**. The internship focused on practical applications of Python, data analysis, exploratory data analysis (EDA), data visualization, feature engineering, and machine learning using a restaurant dataset.

The project involved analyzing approximately **9,551 restaurant records across 21 columns** to identify business insights, understand restaurant trends, and develop predictive models for restaurant ratings.

## Objectives

- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Analyze restaurant ratings, cuisines, pricing, and geographical distribution.
- Identify relationships between restaurant services and customer ratings.
- Apply feature engineering techniques.
- Develop and evaluate machine learning regression models.
- Generate meaningful insights through data visualization.

## Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development Environment | Python Scripts / VS Code |

## Project Structure

```text
Cognifyz-Data-Science-Internship/
│
├── Dataset_.csv
├── level1.py
├── level2.py
├── level3.py
│
├── cleaned_dataset.csv
├── featured_dataset.csv
│
└── README.md
```

## Tasks & Implementation

### Level 1 – Data Exploration and Analysis

**Task 1: Data Cleaning and Preprocessing**
- Loaded and inspected the restaurant dataset using Pandas.
- Examined dataset dimensions, data types, and missing values.
- Handled missing values in the Cuisines column.
- Analyzed restaurant rating distributions.
- Exported the cleaned dataset for further analysis.

**Task 2: Descriptive Analysis**
- Calculated statistical summaries of numerical variables.
- Identified restaurant distributions across countries and cities.
- Analyzed popular cuisines using frequency counts.
- Explored geographical restaurant distribution using latitude and longitude.
- Examined correlations and average ratings across cities.

**Task 3: Geospatial Analysis**
- Visualized restaurant locations using geographical coordinates.
- Analyzed restaurant distribution across geographical regions.
- Examined the relationship between location and restaurant ratings.

### Level 2 – Business Analysis and Feature Engineering

**Task 1: Restaurant Services Analysis**
- Calculated the percentage of restaurants offering table booking.
- Analyzed online delivery availability.
- Compared average ratings of restaurants with and without these services.
- Examined online delivery availability across different price ranges.

**Task 2: Price Range Analysis**
- Identified the most common restaurant price range.
- Compared average ratings across different price categories.
- Explored relationships between pricing and customer ratings.

**Task 3: Feature Engineering**
- Created new numerical features such as Name Length and Address Length.
- Converted categorical Yes/No variables into numerical representations.
- Prepared the feature-engineered dataset for machine learning.

### Level 3 – Machine Learning and Advanced Analysis

**Task 1: Predictive Modeling**
- Selected relevant independent variables and the target variable (Aggregate Rating).
- Split the dataset into 80% training and 20% testing sets.
- Developed and compared three regression models:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- Evaluated model performance using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score.
- Analyzed feature importance to identify influential prediction variables.

**Model Performance**

| Model | Result |
|---|---|
| Random Forest Regressor | Best-performing model |
| R² Score | 0.953 |

**Task 2: Cuisine Analysis**
- Identified the most popular cuisines based on total votes.
- Calculated average ratings for individual cuisines

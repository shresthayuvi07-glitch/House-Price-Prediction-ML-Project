# 🏠 House Price Prediction – Machine Learning Project

## 📌 Project Overview

This project focuses on developing a Machine Learning-based House Price Prediction System using the Ames Housing dataset.

The main objective is to analyze residential property data, identify important factors influencing house prices, and develop predictive models to estimate house prices and classify properties into different price categories.

The project combines data analysis, feature engineering, Machine Learning, data visualization, and application deployment to create an end-to-end predictive analytics solution.

### 🎯 Project Objectives

- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA) to identify patterns and relationships.
- Apply feature engineering to improve model performance.
- Develop and evaluate regression models for house price prediction.
- Develop classification models to categorize houses into Low, Medium, and High price ranges.
- Create interactive Power BI dashboards for data visualization and model performance analysis.
- Build a Streamlit application for interactive house price predictions.

## 📂 Dataset Description

The project uses the **Ames Housing Dataset**, which contains residential property information and various features that influence house sale prices.

The dataset includes information about property characteristics, building quality, living areas, garages, basements, location-related features, and other housing attributes.

### Dataset Files

| File | Description |
|---|---|
| `train.csv` | Training dataset containing 1,460 records and 81 columns, including the target variable `SalePrice`. |
| `test.csv` | Test dataset containing 1,459 records and 80 columns. |
| `data_description.txt` | Detailed descriptions of the dataset features and their meanings. |

### Target Variables

- **Regression Target:** `SalePrice` – Predicts the continuous sale price of a house.
- **Classification Target:** `PriceRange` – Categorizes houses into three groups: Low, Medium, and High.

The `PriceRange` variable was created through feature engineering using the sale price distribution.

## 🧹 Data Cleaning and Preprocessing

Data cleaning and preprocessing were performed to improve data quality and prepare the dataset for Exploratory Data Analysis and Machine Learning.

The following steps were completed:

- Inspected dataset structure, dimensions, and data types.
- Identified and handled missing values.
- Checked for duplicate records and duplicate IDs.
- Checked numerical features for invalid negative values.
- Verified the cleaned dataset for data quality issues.
- Prepared the cleaned dataset for further analysis and model development.

### Data Cleaning Results

| Validation | Result |
|---|---:|
| Original Training Records | 1,460 |
| Original Training Columns | 81 |
| Missing Values After Cleaning | 0 |
| Duplicate Records | 0 |
| Duplicate IDs | 0 |
| Invalid Negative Numerical Values | 0 |

The cleaned dataset was successfully prepared for Exploratory Data Analysis and subsequent Machine Learning tasks.

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis (EDA) was performed to understand the distribution of housing features, identify patterns, detect relationships, and gain insights into the factors influencing house sale prices.

### Analysis Performed

- **Univariate Analysis:** Examined individual numerical and categorical features using statistical summaries and visualizations.
- **Bivariate Analysis:** Investigated relationships between individual features and the target variable `SalePrice`.
- **Correlation Analysis:** Analyzed correlations among numerical features to identify important relationships.
- **Feature Distribution Analysis:** Studied the distribution of property characteristics, including living area, basement area, garage area, overall quality, and other housing attributes.
- **Visualization:** Created charts and plots to communicate patterns and important findings.

### Key Insights

- Overall Quality (`OverallQual`) showed a strong positive relationship with Sale Price.
- Above Ground Living Area (`GrLivArea`) was strongly positively correlated with Sale Price.
- Total Basement Area (`TotalBsmtSF`) and Garage Area (`GarageArea`) also showed positive relationships with Sale Price.
- Overall Condition (`OverallCond`) had a relatively weak correlation with Sale Price compared with Overall Quality.

EDA helped identify important property features and provided a foundation for feature engineering and Machine Learning model development.

## ⚙️ Feature Engineering

Feature Engineering was performed to create meaningful features from existing housing attributes and improve the predictive capabilities of the Machine Learning models.

The following new features were created:

| Engineered Feature | Description |
|---|---|
| `HouseAge` | Calculates the age of the house using the year sold and year built. |
| `TotalBathrooms` | Combines full and half bathrooms, including basement bathrooms. |
| `TotalPorchArea` | Combines different porch and deck areas. |
| `TotalPropertyArea` | Combines above-ground living area and basement area. |

### Additional Feature Preparation

- Created date-related and property-related features where applicable.
- Separated numerical and categorical features.
- Applied appropriate preprocessing techniques to prepare features for Machine Learning.
- Used One-Hot Encoding for categorical variables.
- Applied feature scaling to numerical variables where required.

### Classification Target Creation

A new target variable, `PriceRange`, was created using the `SalePrice` distribution.

The houses were categorized into three groups:

- **Low:** Lower-priced properties.
- **Medium:** Mid-priced properties.
- **High:** Higher-priced properties.

These engineered features and preprocessing steps helped prepare the dataset for both regression and classification tasks.

### Feature Selection

Feature selection was performed to identify the appropriate input variables for regression and classification model development.

The following steps were carried out:

- Excluded `Id` because it is an identification variable rather than a meaningful predictive feature.
- Excluded the target variable `SalePrice` from the model input features.
- Retained relevant numerical and categorical features for model training.
- Included the engineered features in the model input dataset.
- Separated numerical and categorical features for preprocessing.

### Selected Feature Summary

| Feature Type | Number of Features |
|---|---:|
| Numerical Features | 39 |
| Categorical Features | 44 |
| Total Input Features | 83 |

The selected features were used as inputs for both regression and classification models.

## 🤖 Regression Model Development

Regression models were developed to predict the continuous sale prices of residential properties using the selected housing features.

### Model Development Process

The following steps were performed:

- Separated the input features and target variable (`SalePrice`).
- Split the dataset into training and testing sets using an 80:20 ratio.
- Applied preprocessing techniques to numerical and categorical features.
- Used One-Hot Encoding for categorical variables.
- Applied feature scaling where appropriate.
- Trained multiple regression algorithms.
- Evaluated model performance using appropriate regression metrics.
- Performed hyperparameter tuning to improve model performance.
- Compared model results to select the final regression model.

### Regression Algorithms Evaluated

The following algorithms were developed and evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor

### Final Regression Model

After model evaluation and hyperparameter tuning, **Tuned Lasso Regression** was selected as the final regression model.

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 17,117.94 |
| Root Mean Squared Error (RMSE) | 28,367.92 |
| R² Score | 0.8951 |

### Model Interpretation

- The model achieved an R² score of 0.8951, indicating that it explains approximately 89.51% of the variation in house sale prices on the test dataset.
- The MAE indicates an average absolute prediction error of approximately 17,117.94 price units.
- The RMSE provides additional information about prediction errors, giving greater weight to larger errors.

The final tuned Lasso Regression model was saved and integrated into the Streamlit application for interactive house price prediction.

## 🏷️ Classification Model Development

In addition to predicting continuous house prices, a classification model was developed to categorize residential properties into three price ranges: Low, Medium, and High.

### Classification Target

The target variable `PriceRange` was created using the 33rd and 66th percentiles of the `SalePrice` distribution.

| Price Category | Description |
|---|---|
| Low | Properties in the lower price range |
| Medium | Properties in the middle price range |
| High | Properties in the higher price range |

### Model Development Process

The following steps were performed:

- Created the `PriceRange` classification target.
- Separated input features and the target variable.
- Split the dataset into training and testing sets using an 80:20 ratio.
- Applied preprocessing to numerical and categorical features.
- Used One-Hot Encoding for categorical variables.
- Trained multiple classification models.
- Evaluated model performance using classification metrics.
- Compared model results and selected the final classifier.

### Classification Algorithms Evaluated

The following algorithms were developed and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Classifier (SVC)

### Final Classification Model

After comparing model performance, the **Original Random Forest Classifier** was selected as the final classification model.

## 📈 Model Evaluation and Comparison

Both regression and classification models were evaluated using appropriate performance metrics to compare their predictive capabilities and select the final models.

### 1. Regression Model Evaluation

Regression models were evaluated using the following metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted house prices.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while giving greater weight to larger errors.
- **R² Score:** Measures how much variation in house prices is explained by the model.

After comparing the evaluated regression models and performing hyperparameter tuning, Tuned Lasso Regression achieved the best overall test performance.

### 2. Classification Model Evaluation

Classification models were evaluated using the following metrics:

- **Accuracy:** Measures the proportion of correctly classified observations.
- **Precision:** Measures the proportion of correct positive predictions.
- **Recall:** Measures the proportion of actual positive cases correctly identified.
- **F1 Score:** Represents the harmonic mean of precision and recall.

The Original Random Forest Classifier was selected as the final classification model based on its overall performance and cross-validation results.

### 3. Final Model Performance Comparison

| Model | Evaluation Metric | Test Result |
|---|---|---:|
| Tuned Lasso Regression | MAE | 17,117.94 |
| Tuned Lasso Regression | RMSE | 28,367.92 |
| Tuned Lasso Regression | R² Score | 0.8951 |
| Original Random Forest Classifier | Accuracy | 0.8870 |
| Original Random Forest Classifier | Precision | 0.8908 |
| Original Random Forest Classifier | Recall | 0.8870 |
| Original Random Forest Classifier | F1 Score | 0.8883 |

## 📊 Power BI Dashboard and Visualization

Power BI was used to create interactive dashboards to visualize housing data, analyze property distributions, and evaluate the performance of the developed Machine Learning models.

The project includes three dashboard pages:

### 1. House Price Overview

This dashboard provides an overview of the housing dataset and its key characteristics.

It includes:
- Key Performance Indicators (KPIs).
- House price analysis.
- Property distribution by different characteristics.
- Visualizations of important housing features.

### 2. Regression Model Performance

This dashboard focuses on evaluating the performance of the final regression model.

It includes:
- Actual versus predicted house prices.
- Regression model performance metrics.
- Prediction error analysis.
- Comparison of actual and predicted values.

### 3. Classification Model Performance

This dashboard presents the performance of the final classification model.

It includes:
- Classification performance metrics.
- Predicted versus actual price categories.
- Classification results and property-level analysis.
- Visualization of classification performance.

### Dashboard Previews

Screenshots of all three dashboard pages are available in the `images/` folder.

The complete Power BI dashboard file is available in the `power_bi/` folder for download and interactive exploration using the complete Power BI dashboard file is available in the repository for download and interactive exploration using Power BI Desktop.

## 🌐 Streamlit Web Application

A web application was developed using Streamlit to make the trained Machine Learning models accessible through an interactive user interface.

The application integrates both the final regression and classification models, allowing users to enter residential property details and generate predictions.

### Application Features

- Interactive property input forms covering 79 model input features.
- House price prediction using the trained Tuned Lasso Regression model.
- Price category prediction using the trained Random Forest Classifier.
- Displays the estimated house price.
- Displays the predicted price category (Low, Medium, or High).
- Uses the saved Machine Learning pipelines for consistent preprocessing and prediction.

### Models Integrated

| Model | Purpose |
|---|---|
| Tuned Lasso Regression | Predicts estimated house sale prices. |
| Original Random Forest Classifier | Classifies properties into Low, Medium, and High price ranges. |

### Application Files

The Streamlit application and its deployment notebook are available in the repository:

### Application Files

The Streamlit application and its deployment notebook are available in the repository:

- `app/app.py` – Main Streamlit application.
- `notebooks/House_Price_Prediction_Streamlit_Deployment.ipynb` – Deployment notebook.

The trained model files are stored in the `models/` folder.

## 📁 Project Folder Structure

The project repository is organized into separate folders to maintain a clear structure and make files easy to access.

```text
House-Price-Prediction-ML-Project/
│
├── notebooks/
│   ├── House_Price_Prediction.ipynb
│   └── House_Price_Prediction_Streamlit_Deployment.ipynb
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── data_description.txt
│
├── models/
│   ├── final_regression_model.pkl
│   └── final_classification_model.pkl
│
├── app/
│   └── app.py
│
├── power_bi/
│   └── Power BI Dashboard (.pbix)
│
├── images/
│   └── Power BI Dashboard Screenshots (.png)
│
├── README.md
│
└── requirements.txt
```

### Folder Descriptions

| Folder/File | Description |
|---|---|
| `notebooks/` | Contains the completed Machine Learning and Streamlit deployment notebooks. |
| `data/` | Contains the original training and testing datasets and feature descriptions. |
| `models/` | Stores the trained regression and classification models. |
| `app/` | Contains the Streamlit web application. |
| `power_bi/` | Contains the Power BI dashboard file. |
| `images/` | Contains dashboard screenshots and visual previews. |
| `README.md` | Provides project documentation and an overview. |
| `requirements.txt` | Lists the Python dependencies required to run the project. |

## ⚙️ Installation and Setup Instructions

Follow the steps below to set up and run the House Price Prediction project on your local machine.

### 1. Clone the Repository

Open your terminal or command prompt and run:

```bash
git clone https://github.com/YOUR-USERNAME/House-Price-Prediction-ML-Project.git
```

Navigate to the project directory:

```bash
cd House-Price-Prediction-ML-Project
```

### 2. Create a Virtual Environment (Optional)

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 3. Install Required Libraries

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

Launch the application using:

```bash
streamlit run app/app.py
```

The application will open in your default web browser.

### 5. Explore the Project

- Open the Jupyter notebooks to explore the data analysis and Machine Learning workflow.
- Open the Power BI dashboard using Power BI Desktop.
- Interact with the Streamlit application to generate house price and price category predictions.

## 🛠️ Technologies and Tools Used

The following technologies, programming languages, and tools were used throughout the development of this project.

### Programming Language
- Python

### Data Analysis and Manipulation
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn
- Power BI

### Machine Learning
- Scikit-learn
- Regression Algorithms
- Classification Algorithms
- Feature Engineering
- Model Evaluation and Hyperparameter Tuning

### Application Development
- Streamlit
- Joblib

### Development Environment and Tools
- Google Colab
- Jupyter Notebook
- Git
- GitHub

### Dataset Source
- Kaggle – Ames Housing Dataset

## 📝 Conclusion

This project successfully demonstrates an end-to-end Machine Learning workflow for residential house price prediction using the Ames Housing Dataset.

Throughout the project, data cleaning, Exploratory Data Analysis, feature engineering, feature selection, model development, and evaluation were performed to build predictive solutions for both regression and classification tasks.

The final Tuned Lasso Regression model achieved an R² score of 0.8951, while the Original Random Forest Classifier achieved an accuracy of 88.70%.

Additionally, interactive Power BI dashboards were developed to visualize housing data and model performance, and a Streamlit web application was created to allow users to generate house price and price category predictions.

Overall, this project provided practical experience in data analysis, Machine Learning, data visualization, model evaluation, and application development.

### 🚀 Future Improvements

Potential future enhancements include:

- Experimenting with additional Machine Learning algorithms and advanced optimization techniques.
- Exploring additional property-related features to improve prediction accuracy.
- Improving model generalization using additional housing datasets.
- Deploying the Streamlit application to a cloud hosting platform.
- Enhancing the application with additional prediction insights and visualizations.
- Developing more advanced analytical dashboards for deeper housing market insights.

## 👨‍💻 Author

**Yubaraj Shrestha**

Aspiring Data Analyst and Machine Learning Enthusiast.

This project was developed as part of my learning journey in Data Analytics and Machine Learning, with the goal of applying theoretical knowledge to a practical end-to-end project.

### Project Repository

GitHub: [House Price Prediction – Machine Learning Project](https://github.com/YOUR-USERNAME/House-Price-Prediction-ML-Project)

### Acknowledgements

- Kaggle for providing the Ames Housing Dataset.
- The open-source Python community for the libraries and tools used in this project.
- Learning resources and educational materials that supported the development of this project.

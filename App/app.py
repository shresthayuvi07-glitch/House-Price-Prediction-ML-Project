
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")

st.write(
    "An interactive Machine Learning application "
    "for predicting house prices and price categories."
)

st.divider()


# --------------------------------------------------
# 2. Load Reference Dataset
# --------------------------------------------------

@st.cache_data
def load_reference_data():

    dataset_path = (
        "/content/drive/MyDrive/Project for Internship /Data/"
        "house_price_cleaned_data- df_fe.csv"
    )

    return pd.read_csv(
        dataset_path,
        keep_default_na=False
    )


try:
    df_app = load_reference_data()

    X_app = df_app.drop(
        columns=["Id", "SalePrice"]
    )

    # Identify categorical features
    categorical_columns = X_app.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Treat MSSubClass as categorical
    if "MSSubClass" not in categorical_columns:
        categorical_columns.append("MSSubClass")

    # Identify numerical features
    numerical_columns = [
        col for col in X_app.columns
        if col not in categorical_columns
    ]

    st.success("Reference dataset loaded successfully!")

except Exception as e:
    st.error(f"Error loading reference dataset: {e}")
    st.stop()


# --------------------------------------------------
# 3. Load Trained Machine Learning Models
# --------------------------------------------------

@st.cache_resource
def load_models():

    data_folder = (
        "/content/drive/MyDrive/Project for Internship /Data/"
    )

    regression_model = joblib.load(
        data_folder + "final_regression_model.pkl"
    )

    classification_model = joblib.load(
        data_folder + "final_classification_model.pkl"
    )

    return regression_model, classification_model


try:
    regression_model, classification_model = load_models()

    st.success("Both trained ML models loaded successfully!")

except Exception as e:
    st.error(f"Error loading trained models: {e}")
    st.stop()


# --------------------------------------------------
# 4. Feature Engineering Function
# --------------------------------------------------

def calculate_engineered_features(property_data):

    property_data = property_data.copy()

    property_data["HouseAge"] = (
        property_data["YrSold"]
        - property_data["YearBuilt"]
    )

    property_data["TotalBathrooms"] = (
        property_data["FullBath"]
        + 0.5 * property_data["HalfBath"]
        + property_data["BsmtFullBath"]
        + 0.5 * property_data["BsmtHalfBath"]
    )

    property_data["TotalPorchArea"] = (
        property_data["WoodDeckSF"]
        + property_data["OpenPorchSF"]
        + property_data["EnclosedPorch"]
        + property_data["3SsnPorch"]
        + property_data["ScreenPorch"]
    )

    property_data["TotalPropertyArea"] = (
        property_data["GrLivArea"]
        + property_data["TotalBsmtSF"]
    )

    return property_data


# --------------------------------------------------
# 5. Dataset Verification
# --------------------------------------------------

st.sidebar.header("Dataset Information")

st.sidebar.write("Properties:", len(df_app))
st.sidebar.write("Input Features:", len(X_app.columns))
st.sidebar.write("Categorical Features:", len(categorical_columns))
st.sidebar.write("Numerical Features:", len(numerical_columns))

st.divider()

st.info(
    "The prediction models and reference dataset "
    "are ready. Property input forms will be added next."
)


# --------------------------------------------------
# 6. Property Input Form
# --------------------------------------------------

st.header("Enter Property Details")

property_input = {}

st.subheader("Group 1: Property & Building Details")

col1, col2 = st.columns(2)

with col1:

    property_input["MSSubClass"] = st.selectbox(
        "Building Class (MSSubClass)",
        sorted(X_app["MSSubClass"].unique().tolist())
    )

    property_input["MSZoning"] = st.selectbox(
        "General Zoning Classification",
        sorted(X_app["MSZoning"].unique().tolist())
    )

    property_input["BldgType"] = st.selectbox(
        "Building Type",
        sorted(X_app["BldgType"].unique().tolist())
    )

    property_input["HouseStyle"] = st.selectbox(
        "House Style",
        sorted(X_app["HouseStyle"].unique().tolist())
    )

with col2:

    property_input["OverallQual"] = st.number_input(
        "Overall Material and Finish Quality",
        min_value=int(X_app["OverallQual"].min()),
        max_value=int(X_app["OverallQual"].max()),
        value=int(X_app["OverallQual"].median()),
        step=1
    )

    property_input["OverallCond"] = st.number_input(
        "Overall Condition",
        min_value=int(X_app["OverallCond"].min()),
        max_value=int(X_app["OverallCond"].max()),
        value=int(X_app["OverallCond"].median()),
        step=1
    )

    property_input["YearBuilt"] = st.number_input(
        "Year Built",
        min_value=int(X_app["YearBuilt"].min()),
        max_value=int(X_app["YearBuilt"].max()),
        value=int(X_app["YearBuilt"].median()),
        step=1
    )

    property_input["YearRemodAdd"] = st.number_input(
        "Year Remodeled",
        min_value=int(X_app["YearRemodAdd"].min()),
        max_value=int(X_app["YearRemodAdd"].max()),
        value=int(X_app["YearRemodAdd"].median()),
        step=1
    )

st.write("Group 1 input fields created successfully.")


# --------------------------------------------------
# Group 2: Location & Lot Details
# --------------------------------------------------

st.subheader("Group 2: Location & Lot Details")

col1, col2 = st.columns(2)

with col1:

    property_input["LotFrontage"] = st.number_input(
        "Lot Frontage (Linear Feet)",
        min_value=float(X_app["LotFrontage"].min()),
        max_value=float(X_app["LotFrontage"].max()),
        value=float(X_app["LotFrontage"].median()),
        step=1.0
    )

    property_input["LotArea"] = st.number_input(
        "Lot Area (Square Feet)",
        min_value=int(X_app["LotArea"].min()),
        max_value=int(X_app["LotArea"].max()),
        value=int(X_app["LotArea"].median()),
        step=100
    )

    property_input["Street"] = st.selectbox(
        "Street Type",
        sorted(X_app["Street"].unique().tolist())
    )

    property_input["Alley"] = st.selectbox(
        "Alley Access",
        sorted(X_app["Alley"].unique().tolist())
    )

    property_input["LotShape"] = st.selectbox(
        "Lot Shape",
        sorted(X_app["LotShape"].unique().tolist())
    )

    property_input["LandContour"] = st.selectbox(
        "Land Contour",
        sorted(X_app["LandContour"].unique().tolist())
    )

with col2:

    property_input["Utilities"] = st.selectbox(
        "Available Utilities",
        sorted(X_app["Utilities"].unique().tolist())
    )

    property_input["LotConfig"] = st.selectbox(
        "Lot Configuration",
        sorted(X_app["LotConfig"].unique().tolist())
    )

    property_input["LandSlope"] = st.selectbox(
        "LandSlope",
        sorted(X_app["LandSlope"].unique().tolist())
    )

    property_input["Neighborhood"] = st.selectbox(
        "Neighborhood",
        sorted(X_app["Neighborhood"].unique().tolist())
    )

    property_input["Condition1"] = st.selectbox(
        "Proximity Condition 1",
        sorted(X_app["Condition1"].unique().tolist())
    )

    property_input["Condition2"] = st.selectbox(
        "Proximity Condition 2",
        sorted(X_app["Condition2"].unique().tolist())
    )

st.write("Group 2 input fields created successfully.")


# --------------------------------------------------
# Group 3: Quality & Condition
# --------------------------------------------------

st.subheader("Group 3: Quality & Condition")

col1, col2 = st.columns(2)

with col1:

    property_input["RoofStyle"] = st.selectbox(
        "Roof Style",
        sorted(X_app["RoofStyle"].unique().tolist())
    )

    property_input["RoofMatl"] = st.selectbox(
        "Roof Material",
        sorted(X_app["RoofMatl"].unique().tolist())
    )

    property_input["Exterior1st"] = st.selectbox(
        "Primary Exterior Material",
        sorted(X_app["Exterior1st"].unique().tolist())
    )

    property_input["Exterior2nd"] = st.selectbox(
        "Secondary Exterior Material",
        sorted(X_app["Exterior2nd"].unique().tolist())
    )

    property_input["MasVnrType"] = st.selectbox(
        "Masonry Veneer Type",
        sorted(X_app["MasVnrType"].unique().tolist())
    )

with col2:

    property_input["MasVnrArea"] = st.number_input(
        "Masonry Veneer Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["MasVnrArea"].max()),
        value=int(X_app["MasVnrArea"].median()),
        step=10
    )

    property_input["ExterQual"] = st.selectbox(
        "Exterior Quality",
        sorted(X_app["ExterQual"].unique().tolist())
    )

    property_input["ExterCond"] = st.selectbox(
        "Exterior Condition",
        sorted(X_app["ExterCond"].unique().tolist())
    )

    property_input["Foundation"] = st.selectbox(
        "Foundation Type",
        sorted(X_app["Foundation"].unique().tolist())
    )

st.write("Group 3 input fields created successfully.")


# --------------------------------------------------
# Group 4: Basement Details
# --------------------------------------------------

st.subheader("Group 4: Basement Details")

col1, col2 = st.columns(2)

with col1:

    property_input["BsmtQual"] = st.selectbox(
        "Basement Quality",
        sorted(X_app["BsmtQual"].unique().tolist())
    )

    property_input["BsmtCond"] = st.selectbox(
        "Basement Condition",
        sorted(X_app["BsmtCond"].unique().tolist())
    )

    property_input["BsmtExposure"] = st.selectbox(
        "Basement Exposure",
        sorted(X_app["BsmtExposure"].unique().tolist())
    )

    property_input["BsmtFinType1"] = st.selectbox(
        "Basement Finish Type 1",
        sorted(X_app["BsmtFinType1"].unique().tolist())
    )

    property_input["BsmtFinSF1"] = st.number_input(
        "Finished Basement Area 1 (Square Feet)",
        min_value=0,
        max_value=int(X_app["BsmtFinSF1"].max()),
        value=int(X_app["BsmtFinSF1"].median()),
        step=10
    )

    property_input["BsmtFinType2"] = st.selectbox(
        "Basement Finish Type 2",
        sorted(X_app["BsmtFinType2"].unique().tolist())
    )

with col2:

    property_input["BsmtFinSF2"] = st.number_input(
        "Finished Basement Area 2 (Square Feet)",
        min_value=0,
        max_value=int(X_app["BsmtFinSF2"].max()),
        value=int(X_app["BsmtFinSF2"].median()),
        step=10
    )

    property_input["BsmtUnfSF"] = st.number_input(
        "Unfinished Basement Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["BsmtUnfSF"].max()),
        value=int(X_app["BsmtUnfSF"].median()),
        step=10
    )

    property_input["TotalBsmtSF"] = st.number_input(
        "Total Basement Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["TotalBsmtSF"].max()),
        value=int(X_app["TotalBsmtSF"].median()),
        step=10
    )

    property_input["BsmtFullBath"] = st.number_input(
        "Basement Full Bathrooms",
        min_value=0,
        max_value=int(X_app["BsmtFullBath"].max()),
        value=int(X_app["BsmtFullBath"].median()),
        step=1
    )

    property_input["BsmtHalfBath"] = st.number_input(
        "Basement Half Bathrooms",
        min_value=0,
        max_value=int(X_app["BsmtHalfBath"].max()),
        value=int(X_app["BsmtHalfBath"].median()),
        step=1
    )

st.write("Group 4 input fields created successfully.")


# --------------------------------------------------
# Group 5: Living Area & Rooms
# --------------------------------------------------

st.subheader("Group 5: Living Area & Rooms")

col1, col2 = st.columns(2)

with col1:

    property_input["1stFlrSF"] = st.number_input(
        "First Floor Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["1stFlrSF"].max()),
        value=int(X_app["1stFlrSF"].median()),
        step=10
    )

    property_input["2ndFlrSF"] = st.number_input(
        "Second Floor Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["2ndFlrSF"].max()),
        value=int(X_app["2ndFlrSF"].median()),
        step=10
    )

    property_input["LowQualFinSF"] = st.number_input(
        "Low Quality Finished Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["LowQualFinSF"].max()),
        value=int(X_app["LowQualFinSF"].median()),
        step=10
    )

    property_input["GrLivArea"] = st.number_input(
        "Above Ground Living Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["GrLivArea"].max()),
        value=int(X_app["GrLivArea"].median()),
        step=10
    )

    property_input["FullBath"] = st.number_input(
        "Full Bathrooms Above Ground",
        min_value=0,
        max_value=int(X_app["FullBath"].max()),
        value=int(X_app["FullBath"].median()),
        step=1
    )

with col2:

    property_input["HalfBath"] = st.number_input(
        "Half Bathrooms Above Ground",
        min_value=0,
        max_value=int(X_app["HalfBath"].max()),
        value=int(X_app["HalfBath"].median()),
        step=1
    )

    property_input["BedroomAbvGr"] = st.number_input(
        "Bedrooms Above Ground",
        min_value=0,
        max_value=int(X_app["BedroomAbvGr"].max()),
        value=int(X_app["BedroomAbvGr"].median()),
        step=1
    )

    property_input["KitchenAbvGr"] = st.number_input(
        "Kitchens Above Ground",
        min_value=0,
        max_value=int(X_app["KitchenAbvGr"].max()),
        value=int(X_app["KitchenAbvGr"].median()),
        step=1
    )

    property_input["KitchenQual"] = st.selectbox(
        "Kitchen Quality",
        sorted(X_app["KitchenQual"].unique().tolist())
    )

    property_input["TotRmsAbvGrd"] = st.number_input(
        "Total Rooms Above Ground",
        min_value=0,
        max_value=int(X_app["TotRmsAbvGrd"].max()),
        value=int(X_app["TotRmsAbvGrd"].median()),
        step=1
    )

st.write("Group 5 input fields created successfully.")


# --------------------------------------------------
# Group 6: Garage & Parking
# --------------------------------------------------

st.subheader("Group 6: Garage & Parking")

col1, col2 = st.columns(2)

with col1:

    property_input["GarageType"] = st.selectbox(
        "Garage Type",
        sorted(X_app["GarageType"].unique().tolist())
    )

    property_input["GarageYrBlt"] = st.number_input(
        "Garage Construction Year",
        min_value=int(X_app["GarageYrBlt"].min()),
        max_value=int(X_app["GarageYrBlt"].max()),
        value=int(X_app["GarageYrBlt"].median()),
        step=1
    )

    property_input["GarageFinish"] = st.selectbox(
        "Garage Interior Finish",
        sorted(X_app["GarageFinish"].unique().tolist())
    )

    property_input["GarageCars"] = st.number_input(
        "Garage Capacity (Cars)",
        min_value=0,
        max_value=int(X_app["GarageCars"].max()),
        value=int(X_app["GarageCars"].median()),
        step=1
    )

with col2:

    property_input["GarageArea"] = st.number_input(
        "Garage Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["GarageArea"].max()),
        value=int(X_app["GarageArea"].median()),
        step=10
    )

    property_input["GarageQual"] = st.selectbox(
        "Garage Quality",
        sorted(X_app["GarageQual"].unique().tolist())
    )

    property_input["GarageCond"] = st.selectbox(
        "GarageCond",
        sorted(X_app["GarageCond"].unique().tolist())
    )

    property_input["PavedDrive"] = st.selectbox(
        "Driveway Paving",
        sorted(X_app["PavedDrive"].unique().tolist())
    )

st.write("Group 6 input fields created successfully.")


# --------------------------------------------------
# Group 7: Exterior & Outdoor Features
# --------------------------------------------------

st.subheader("Group 7: Exterior & Outdoor Features")

col1, col2 = st.columns(2)

with col1:

    property_input["Heating"] = st.selectbox(
        "Heating System",
        sorted(X_app["Heating"].unique().tolist())
    )

    property_input["HeatingQC"] = st.selectbox(
        "Heating Quality",
        sorted(X_app["HeatingQC"].unique().tolist())
    )

    property_input["CentralAir"] = st.selectbox(
        "Central Air Conditioning",
        sorted(X_app["CentralAir"].unique().tolist())
    )

    property_input["Electrical"] = st.selectbox(
        "Electrical System",
        sorted(X_app["Electrical"].unique().tolist())
    )

    property_input["Fireplaces"] = st.number_input(
        "Number of Fireplaces",
        min_value=0,
        max_value=int(X_app["Fireplaces"].max()),
        value=int(X_app["Fireplaces"].median()),
        step=1
    )

    property_input["FireplaceQu"] = st.selectbox(
        "Fireplace Quality",
        sorted(X_app["FireplaceQu"].unique().tolist())
    )

    property_input["WoodDeckSF"] = st.number_input(
        "Wood Deck Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["WoodDeckSF"].max()),
        value=int(X_app["WoodDeckSF"].median()),
        step=10
    )

    property_input["OpenPorchSF"] = st.number_input(
        "Open Porch Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["OpenPorchSF"].max()),
        value=int(X_app["OpenPorchSF"].median()),
        step=10
    )

    property_input["EnclosedPorch"] = st.number_input(
        "Enclosed Porch Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["EnclosedPorch"].max()),
        value=int(X_app["EnclosedPorch"].median()),
        step=10
    )

with col2:

    property_input["3SsnPorch"] = st.number_input(
        "Three-Season Porch Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["3SsnPorch"].max()),
        value=int(X_app["3SsnPorch"].median()),
        step=10
    )

    property_input["ScreenPorch"] = st.number_input(
        "Screen Porch Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["ScreenPorch"].max()),
        value=int(X_app["ScreenPorch"].median()),
        step=10
    )

    property_input["PoolArea"] = st.number_input(
        "Pool Area (Square Feet)",
        min_value=0,
        max_value=int(X_app["PoolArea"].max()),
        value=int(X_app["PoolArea"].median()),
        step=10
    )

    property_input["PoolQC"] = st.selectbox(
        "Pool Quality",
        sorted(X_app["PoolQC"].unique().tolist())
    )

    property_input["Fence"] = st.selectbox(
        "Fence Quality",
        sorted(X_app["Fence"].unique().tolist())
    )

    property_input["MiscFeature"] = st.selectbox(
        "Miscellaneous Property Feature",
        sorted(X_app["MiscFeature"].unique().tolist())
    )

    property_input["MiscVal"] = st.number_input(
        "Miscellaneous Feature Value",
        min_value=0,
        max_value=int(X_app["MiscVal"].max()),
        value=int(X_app["MiscVal"].median()),
        step=10
    )

    property_input["Functional"] = st.selectbox(
        "Home Functionality",
        sorted(X_app["Functional"].unique().tolist())
    )

st.write("Group 7 input fields created successfully.")


# --------------------------------------------------
# Group 8: Sale Details
# --------------------------------------------------

st.subheader("Group 8: Sale Details")

col1, col2 = st.columns(2)

with col1:

    property_input["MoSold"] = st.number_input(
        "Month Sold (1–12)",
        min_value=int(X_app["MoSold"].min()),
        max_value=int(X_app["MoSold"].max()),
        value=int(X_app["MoSold"].median()),
        step=1
    )

    property_input["YrSold"] = st.number_input(
        "Year Sold",
        min_value=int(X_app["YrSold"].min()),
        max_value=int(X_app["YrSold"].max()),
        value=int(X_app["YrSold"].median()),
        step=1
    )

with col2:

    property_input["SaleType"] = st.selectbox(
        "Type of Sale",
        sorted(X_app["SaleType"].unique().tolist())
    )

    property_input["SaleCondition"] = st.selectbox(
        "Sale Condition",
        sorted(X_app["SaleCondition"].unique().tolist())
    )

st.write("Group 8 input fields created successfully.")


# --------------------------------------------------
# Prediction: House Price & Price Category
# --------------------------------------------------

st.divider()

st.subheader("Generate House Price Prediction")

st.write(
    "Click the button below to estimate the property price "
    "and predict its price category."
)

if st.button("Predict House Price", type="primary"):

    try:

        # Create input DataFrame
        input_df = pd.DataFrame([property_input])

        # Calculate engineered features
        input_df = calculate_engineered_features(input_df)

        # Get expected model features
        expected_features = list(regression_model.feature_names_in_)
        classification_features = list(
            classification_model.feature_names_in_
        )

        # Validate feature compatibility
        missing_features = [
            feature for feature in expected_features
            if feature not in input_df.columns
        ]

        extra_features = [
            feature for feature in input_df.columns
            if feature not in expected_features
        ]

        if (
            missing_features
            or extra_features
            or expected_features != classification_features
        ):

            st.error("Input feature validation failed.")

            if missing_features:
                st.write("Missing features:", missing_features)

            if extra_features:
                st.write("Unexpected features:", extra_features)

            if expected_features != classification_features:
                st.write("The two models have different feature orders.")

        else:

            # Arrange features in the correct order
            input_df = input_df[expected_features]

            # Generate predictions
            predicted_price = float(
                regression_model.predict(input_df)[0]
            )

            predicted_category = classification_model.predict(
                input_df
            )[0]

            # Display prediction results
            st.success("Prediction completed successfully!")

            st.subheader("House Price Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Estimated House Price",
                    f"${predicted_price:,.2f}"
                )

            with col2:
                st.metric(
                    "Predicted Price Category",
                    str(predicted_category)
                )

            st.info(
                "These results are model-generated estimates "
                "based on the property details provided."
            )

    except Exception as e:

        st.error("An error occurred while generating predictions.")
        st.exception(e)


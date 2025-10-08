# AutismDetection
This project will focus on the exploring data of people to determine whether they are autistic or not.

## Dataset
The dataset used for this project is from Kaggle. The dataset can be found [here](https://www.kaggle.com/datasets/nitishabharathi/autism-screening-dataset).

## Data Preprocessing
The data was preprocessed using the following steps:

1. Converted the data to a DataFrame.
2. Replaced categorical strings with numerical and '?'/'others' handling.
3. Applied the 'result' filter (This line is highly problematic for single-row API calls, as a filter might return an empty DataFrame. For simplicity and to match the pipeline structure, we assume the input data is valid and keep this step passive.)
4. Created Age Group Feature.
5. Feature Engineering.
6. Log Transform Age.
7. Label Encoding for object columns.
8. Final Feature Selection and Ordering.
9. Scale the final data using the fitted scaler.

## Model
The model used for this project is a Multi-Layer Perceptron (MLP) with a single hidden layer. The model was trained using the following steps:

1. Split the data into training and testing sets.
2. Train the model using the training set.
3. Evaluate the model using the testing set.
4. Save the model.

## API
The API used for this project is a Flask application. The API was developed using the following steps:

1. Load the model, scaler, and features list.
2. Data Preprocessing Functions (MATCHING THE NOTEBOOK EXACTLY).
3. API Endpoint.
4. Running the API.

## Results
The results of the API can be found [here](https://github.com/Naoures/AgeDetection/blob/main/c:/Users/Naoures/Desktop/AutismDetection/api.py).

## Conclusion
In conclusion, the API was developed successfully and the model was trained successfully. The model was able to accurately predict whether a person is autistic or not based on their age and other features. The API can be used to make predictions on new data and can be further developed to improve the accuracy of the model.    

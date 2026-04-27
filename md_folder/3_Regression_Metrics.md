# Regression metrics from scratch

The `sklearn.metrics` module implements several loss, score, and utility functions to measure the performance of our trained models. In the last notebook you defined functions for several classification metrics on your own and compared the results to the imported functions from `sklearn.metrics`. Now it's time to do the same for some of the most common regression metrics.

## Task

In this notebook you will write functions for three of the most commonly used regression metrics, namely 
* MAE (`mean_absolute_error`)
* MSE (`mean_squared_error`)
* R-squared (`r2_score`)

To check whether your functions work as expected import the **wine-quality** dataset from the data folder and split the data into a train and test dataset. Fit a linear regression model on the train set and make predictions for the test set. 
Import the three regression metrics from the `sklearn.metrics` module and compare their result with the result of your self-written functions. 

#### Mean Absolute Error (MAE)

The [mean absolute error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html) (or MAE) is the average of the absolute differences between predictions and actual values. It gives an idea of how wrong the predictions were. The measure gives an idea of the magnitude of the error, but no idea of the direction (e.g. over or under predicting).


```python
# Your code for MAE!
```

#### Mean Squared Error (MSE)

The [mean squared error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) (or MSE) is much like the mean absolute error in that it provides a gross idea of the magnitude of error.
Taking the square root of the mean squared error converts the units back to the original units of the output variable and can be meaningful for description and presentation. This is called the **root mean squared error** (or RMSE).


```python
# Your code for MSE (or RMSE)!
```

#### R-squared

The [R^2](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html) (or R-squared) metric provides an indication of the goodness of fit of a set of predictions to the actual values. In statistical literature, this measure is called the coefficient of determination.
It is a value between 0 and 1 for no-fit and perfect fit respectively.


```python
# Your code for R-squared!
```

#### Test your functions :) 
Start with the import of the necessary functions and modules. 


```python
# Your code! 
```

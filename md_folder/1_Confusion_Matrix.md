# Confusion Matrix quick Demo

The following code demonstrates how to create a confusion matrix on a predicted model.


For this, we have to import the `confusion_matrix` module from the `sklearn.metrics` library which helps us to generate the confusion matrix. We'll also have a look at the `accuracy_score` and the `classification_report`. 


```python
from sklearn.metrics import confusion_matrix 
from sklearn.metrics import accuracy_score 
from sklearn.metrics import classification_report
```


```python
# Within a confusion matrix, we are comparing the actual target values (y_test) with the values predicted by our model (often called y_pred)
# Here, we are creating random values for our actual and predicted values as example
actual    = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0] 
predicted = [1, 0, 0, 1, 0, 0, 1, 1, 1, 0] 

# Here, we are creating a confusion matrix which compares actual and predicted values
results = confusion_matrix(actual, predicted) 

print ('Confusion Matrix :')
print((results) )

print ('Accuracy Score :',accuracy_score(actual, predicted) )

print ('Report : ')
print (classification_report(actual, predicted) )
```

    Confusion Matrix :
    [[4 2]
     [1 3]]
    Accuracy Score : 0.7
    Report : 
                  precision    recall  f1-score   support
    
               0       0.80      0.67      0.73         6
               1       0.60      0.75      0.67         4
    
        accuracy                           0.70        10
       macro avg       0.70      0.71      0.70        10
    weighted avg       0.72      0.70      0.70        10
    


## Orientation
Take a moment to orient yourself so you don't mix things up:  
- In the confusion matrix, what do rows mean and what do columns mean?  
- Where are the TP, FP, TN, and FN? 
> Hint: They are easily identifiable by counting.

## Further Reading


https://machinelearningmastery.com/confusion-matrix-machine-learning/ 

http://www.dataschool.io/simple-guide-to-confusion-matrix-terminology/ 


A classic Data Science interview question is to ask "What is better--more false positives, or false negatives?" 


This is a trick question designed to test your critical thinking on the topics of precision and recall. 



As you're probably thinking, the answer is "It depends on the problem!". 



Sometimes, our model may be focused on a problem where False Positives are much worse than False Negatives, or vice versa. For instance, detecting credit card fraud. A False Positive would be when our model flags a transaction as fraudulent, and it isn't. This results in a slightly annoyed customer. On the other hand, a False Negative might be a fraudulent transaction that the company mistakenly lets through as normal consumer behavior. In this case, the credit card company could be on the hook for reimbursing the customer for thousands of dollars because they missed the signs that the transaction was fraudulent! Although being wrong is never ideal, it makes sense that credit card companies tend to build their models to be a bit too sensitive, because having a high recall saves them more money than having a high precision score.

Take a few minutes and see if you can think of at least 2 examples each of situations where a high precision might be preferable to high recall, and 2 examples where high recall might be preferable to high precision. 


```python

```

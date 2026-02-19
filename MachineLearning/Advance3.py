import time
from functools import wraps


print("use of decorator")

def train_random_forest(X,y):
    print("Starting Random Forest training..")
    start = time.time()
    model = "Random forest trained"

    #Actual training Logic
    time.sleep(2)
    end = time.time()
    print(f"Training completed in {end - start:.2f}s")
    return model

def train_logistic_regression(X,y):
    print("Starting to train Logistic regression training...")
    start = time.time()

    time.sleep(1) #Simulating training
    model = "Logistic Regression complted"
    return model

def greet():
    return "hello"



func = greet()

print(greet())
print(func)

def execute_function(func):
    """This function receieves another function"""
    print("About to run the function...")
    result = func()
    print("function executed!")
    return result

result = execute_function(greet)
print(result)
#Normal function passing in function
def add_timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("start code")
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"funtion end:{end - start:.2f}s")
        return result
    return wrapper

def simple_training():
    print("model is training")
    time.sleep(1)
    return "model trained"

time_training = add_timer(simple_training())

@add_timer
def train_model():
    print("Training random forest model..")
    time.sleep(2)
    return "rf model"

train_model()

@add_timer
def preprocess_func():
    print("hello")
    time.sleep(3)
    return ("clean_data")

preprocess_func()

@add_timer
def train_with_data(X , y):
    print(f"hello")
    time.sleep(2)
    return ("training data:")

train_with_data([1,2,3],[4,5,6])

import time
from functools import wraps
# def mlops_timer(func):
#     @wraps(func)
#     def wrapper(*args, **kwargs):
#         start = time.time()
#         print("starting to process")
#         result = func(*args,**kwargs)
#         end = time.time()
#         print(f"time taken for the process{end - start:.2f}s")
#         return result
#     return wrapper()


def mlops_timer(func):
    """A decorator for timing ML operations"""

    @wraps(func)

    def wrapper(*args, **kwargs):
        func_name = func.__name__
        print(f"⏱️  Started {func_name}")

        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start

        # Smart formatting
        if duration < 1:
            duration_str = f"{duration * 1000:.1f}ms"
        else:
            duration_str = f"{duration:.2f}s"

        print(f"✅ {func_name} completed in {duration_str}")
        return result

    return wrapper

# @mlops_timer
# def load_data(filepath):
#     print("starting to load")
#     time.sleep(2)
#     return "loading finished"
#
# @mlops_timer
# def preprocess(data):
#     print("starting to process")
#     time.sleep(2)
#     return "Processed"
#
# @mlops_timer
# def training(data):
#     print("starting to training")
#     time.sleep(2)
#     return "training finished"
#
# @mlops_timer
# def evaluate(data):
#     print("starting to evaluate")
#     time.sleep(3)
#     return "data evaluated"

#
# data = load_data("train.csv")
# preprocess(data)
# training(data)
# evaluate(data)




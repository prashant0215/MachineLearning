import time


def loglevel(level):
    '''This decorator is designed to see the logs under different levels'''
    print(f"log levels are: {level}")
    def decorator(func):
        print(f"log levels are: {level} for {func.__name__}")
        def wrapper(*args, **kwargs):
            print(f"starting the logs {level} for {func.__name__}")
            result = func(*args, **kwargs)
            print(f"function got processed for {level} for {func.__name__}")
            return result
        return wrapper
    return decorator

@loglevel("debug")
def trainModel():
    print("🚀 Starting training")
    time.sleep(2)
    print("🏁 Training finished")

trainModel()

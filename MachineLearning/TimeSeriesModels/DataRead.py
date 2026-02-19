import pandas as pd
class DataRead:
    @staticmethod
    def readFile(data_path, file_type):
        if file_type == 'xlsx':
            return pd.read_excel(data_path)
        else:
            raise ValueError(f"file type :{file_type} is not supported")

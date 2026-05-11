import os

def delete_old(folder_path: str):
    """Delete old results of a folder.

    Args:
        folder_path (str): path to folder to clean.
    """
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)

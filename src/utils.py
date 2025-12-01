import os
import warnings

# Silence some noisy warnings (e.g. from sklearn/matplotlib)
warnings.filterwarnings("ignore", category=UserWarning)

def info(msg: str) -> None:
    """
    Print an informational message with a standard ``[INFO]`` prefix.
    
    Steps
    -----
    1. Prefix the message string with ``"[INFO] "``.
    2. Print the resulting line to standard output.
    
    Parameters
    ----------
    msg : str
        Message text to display.
    
    Returns
    -------
    None
        This function is used for side-effect logging only.
    """
    print(f"[INFO] {msg}")

def warn(msg: str) -> None:
    """
    Print a warning message with a standard ``[WARN]`` prefix.
    
    Steps
    -----
    1. Prefix the message string with ``"[WARN] "``.
    2. Print the resulting line to standard output.
    
    Parameters
    ----------
    msg : str
        Warning text to display.
    
    Returns
    -------
    None
        This function is used for side-effect logging only.
    """
    print(f"[WARN] {msg}")

def ensure_dir(path: str) -> None:
    """
    Ensure that the parent directory of a file path exists.
    
    Steps
    -----
    1. Extract the directory component from the given path.
    2. If the directory is non-empty and does not yet exist, create it recursively.
    3. Do nothing if the directory already exists or the path has no directory part.
    
    Parameters
    ----------
    path : str
        File path whose parent directory should be created if missing.
    
    Returns
    -------
    None
        The function only performs filesystem side effects.
    """
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

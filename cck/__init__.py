"""Cut-Cone Kriging (CCK): kriging on a cut (l1) metric learned from label increments."""
from .estimators import CCKClassifier, CCKRegressor

__all__ = ["CCKRegressor", "CCKClassifier"]
__version__ = "0.1.0"

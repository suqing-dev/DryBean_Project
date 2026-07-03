from abc import ABC, abstractmethod
from sklearn.metrics import accuracy_score
from src.utils.logger import logger

class BaseModel(ABC):
    def __init__(self):
        self.model = None

    @abstractmethod
    def fit(self, X_train, y_train):
        pass

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        acc = accuracy_score(y_true, y_pred)
        logger.info(f"模型准确率: {acc:.4f}")
        return acc
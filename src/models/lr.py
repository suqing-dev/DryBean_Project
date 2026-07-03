from sklearn.linear_model import LogisticRegression
from src.models.base import BaseModel
from src.utils.tools import CFG
from src.utils.logger import logger

class LRModel(BaseModel):
    def fit(self, X_train, y_train):
        self.model = LogisticRegression(
            max_iter=CFG["model"]["lr"]["max_iter"],
            random_state=CFG["model"]["lr"]["random_state"]
        )
        self.model.fit(X_train, y_train)
        logger.info("逻辑回归模型训练完成")
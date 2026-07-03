from sklearn.ensemble import RandomForestClassifier
from src.models.base import BaseModel
from src.utils.tools import CFG
from src.utils.logger import logger

class RFModel(BaseModel):
    def fit(self, X_train, y_train):
        self.model = RandomForestClassifier(
            n_estimators=CFG["model"]["rf"]["n_estimators"],
            random_state=CFG["model"]["rf"]["random_state"]
        )
        self.model.fit(X_train, y_train)
        logger.info("随机森林模型训练完成")
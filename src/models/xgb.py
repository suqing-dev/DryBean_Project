from xgboost import XGBClassifier
from src.models.base import BaseModel
from src.utils.tools import CFG
from src.utils.logger import logger

class XGBModel(BaseModel):
    def fit(self, X_train, y_train):
        self.model = XGBClassifier(
            n_estimators=CFG["model"]["xgb"]["n_estimators"],
            learning_rate=CFG["model"]["xgb"]["learning_rate"],
            random_state=CFG["model"]["xgb"]["random_state"]
        )
        self.model.fit(X_train, y_train)
        logger.info("XGBoost模型训练完成")
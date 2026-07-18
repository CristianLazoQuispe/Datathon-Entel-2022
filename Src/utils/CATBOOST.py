from catboost import CatBoostRegressor, Pool, cv
import numpy as np
import pandas as pd

class my_catboost:
    
    def __init__(self,model_name):
        self.model_name = model_name
        self.hyper_params = { 
                            'iterations':10000, 
                            'learning_rate':0.004, 
                            'depth':7,
                            'random_strength':3, 
                            'min_data_in_leaf':10, 
                            'leaf_estimation_iterations':1,
                            'l2_leaf_reg':5.2, 
                            'loss_function' : 'RMSE',#'Tweedie:variance_power=1.07', #'RMSE',#
                            'random_seed':42, 
                            'boosting_type':'Plain',
                            'eval_metric':'RMSE', 
                            #'grow_policy':'Depthwise', 
                            'max_bin':512, 
                            'task_type': 'GPU', 
                            'od_type':'Iter', 
                            'thread_count':-1,
                            'od_wait':50, 
                            'metric_period':500 
        }
    def train(self,X_train,y_train,X_validation,y_validation):
        objects = []
        numerics = []
        for c in X_train:
            if (str(X_train[c].dtype) in ['str','object','category','datetime64[ns]','bool']):
                objects.append(c)
            else:
                numerics.append(c)
        
        self.objects  = objects
        self.numerics = numerics
        self.columns  = X_train.columns
        
        train_pool = Pool(X_train, y_train, cat_features=objects)
        dev_pool   = Pool(X_validation, y_validation, cat_features=objects)

        self.model = CatBoostRegressor(**self.hyper_params)

        self.model_result = self.model.fit(train_pool, eval_set=dev_pool, 
           use_best_model=True, plot=False, 
           early_stopping_rounds=400)
        
        return self.model
    
    def predict(self,X_data):
        
        return np.maximum(self.model.predict(X_data),0)
    
    def model_save(self,path):
        self.model.save_model(path)
    
    def get_feature_importance(self):
        df_feature_importance =  self.model.get_feature_importance(prettified=True).rename(columns = {'Feature Id':'feature','Importances':'importance'})
        df_feature_importance = df_feature_importance.sort_values(['importance'],ascending=False)
        return df_feature_importance

import lightgbm as lgb
import numpy as np
import pandas as pd
from time import time

# Skopt functions
from skopt import BayesSearchCV
from skopt.callbacks import DeadlineStopper, DeltaYStopper
from skopt.space import Real, Categorical, Integer
# Metrics
from sklearn.metrics import mean_squared_error
from sklearn.metrics import make_scorer
from functools import partial
# Model selection
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.model_selection import train_test_split
# Suppressing warnings because of skopt verbosity
import warnings
warnings.filterwarnings("ignore")

'''
                    'boosting_type': 'gbdt',
                    'objective': 'tweedie',
                    'tweedie_variance_power': 1.07, 
                    'metric': 'rmse',
                    'subsample': 0.5,
                    'subsample_freq': 1,
                    'learning_rate': 0.015,
                    'num_leaves': 2**8-1,
                    'min_data_in_leaf': 2**8-1,
                    'feature_fraction': 0.5,
                    'max_bin': 100,
                    'n_estimators': 3000,
                    'boost_from_average': False,
                    'verbose': -1,
                    'seed' : 1995,
                    'num_boost_round':5000
                    
                    
            'bagging_fraction': 0.66,
        'bagging_freq': 2, 
        'colsample_bytree': 0.77
        
                    
'''



def bayes_parameter_skpot_lgb(X, y, title="model", callbacks=None):
    print('X size before optimization :',X.shape)
    print('Subsample X to bayes optimization')
    X, X_test, y, y_test = train_test_split(X, y, test_size=0.9, random_state=42)
    print('X size after optimization : ',X.shape)
    print("bayes_parameter_opt_lgb")
    # Stratifying the target
    y_stratified = pd.cut(y, bins=10, labels=False)
    # Setting the scoring function
    scoring = make_scorer(partial(mean_squared_error, squared=False),greater_is_better=False)
    # Setting the validation strategy
    skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=0)
    cv_strategy = list(skf.split(X, y_stratified))
    
    
    # Setting the search space
    search_spaces = {
        'reg_sqrt': Categorical([True, False]),
        'learning_rate': Real(0.01, 1.0, 'log-uniform'),     # Boosting learning rate
        'n_estimators': Integer(30, 5000),                   # Number of boosted trees to fit
        'num_leaves': Integer(2, 512),                       # Maximum tree leaves for base learners
        'max_depth': Integer(-1, 256),                       # Maximum tree depth for base learners, <=0 means no limit
        'subsample': Real(0.01, 1.0, 'uniform'),             # Subsample ratio of the training instance
        'subsample_freq': Integer(1, 10),                    # Frequency of subsample, <=0 means no enable
        'colsample_bytree': Real(0.01, 1.0, 'uniform'),      # Subsample ratio of columns when constructing each tree
        'reg_lambda': Real(1e-9, 100.0, 'log-uniform'),      # L2 regularization
        'reg_alpha': Real(1e-9, 100.0, 'log-uniform'),       # L1 regularization
        'tweedie_variance_power' : Real(1.001, 1.999, 'log-uniform'),
       }
    
    # Setting the basic regressor
    reg = lgb.LGBMRegressor(boosting_type='dart',
                            objective='tweedie',
                            metric='rmse',
                            n_jobs=1, 
                            verbose=-1,
                            random_state=0)


    # Wrapping everything up into the Bayesian optimizer
    optimizer = BayesSearchCV(estimator=reg,                                    
                        search_spaces=search_spaces,                      
                        scoring=scoring,                           
                        cv=cv_strategy,                                           
                        n_iter=60,                                        # max number of trials
                        n_points=3,                                       # number of hyperparameter sets evaluated at the same time
                        n_jobs=-1,                                        # number of jobs
                        iid=False,                                        # if not iid it optimizes on the cv score
                        return_train_score=False,                         
                        refit=False,                                      
                        optimizer_kwargs={'base_estimator': 'GP'},        # optmizer parameters: we use Gaussian Process (GP)
                        random_state=0)   
        
    start = time()
    print("bayes_parameter_opt_lgb training ...")
    
    if callbacks is not None:
        optimizer.fit(X, y, callback=callbacks)
    else:
        optimizer.fit(X, y)
        
    print("bayes_parameter_opt_lgb training completed ! ")
    d=pd.DataFrame(optimizer.cv_results_)
    best_score = optimizer.best_score_
    best_score_std = d.iloc[optimizer.best_index_].std_test_score
    best_params = optimizer.best_params_
    
    print((title + " took %.2f seconds,  candidates checked: %d, best CV score: %.3f "
           + u"\u00B1"+" %.3f") % (time() - start, 
                                   len(optimizer.cv_results_['params']),
                                   best_score,
                                   best_score_std))    
    print('Best parameters:')
    pprint.pprint(best_params)
    print()
    return dict(best_params)



class my_lgbm:
    
    def __init__(self,model_name,optimization=False):
        self.model_name = model_name
        self.optimization = optimization
        self.hyper_params = {
                    'boosting_type': 'gbdt',
                    'objective': 'regression',
                    #'objective': 'tweedie','tweedie_variance_power': 1.1, 
                    'metric': 'rmse',
                    'subsample': 0.8,
                    'subsample_freq': 1,
                    'learning_rate': 0.1,
                    'num_leaves': 2**8-1,
                    'min_data_in_leaf': 2**8-1,
                    'feature_fraction': 0.8,
                    #'max_bin': 100,
                    #'tree_method':'hist',
                    'n_estimators': 3000,
                    #'boost_from_average': False,
                    'verbose': -1,
                    #'device':'gpu',
                    'n_jobs': -1,
                    'seed' : 42,
                } 
    def train(self,X_train,y_train,X_validation,y_validation):
        objects = []
        numerics = []
        for c in X_train:
            if (str(X_train[c].dtype) in ['str','object','category','datetime64[ns]','bool']):
                objects.append(c)
            else:
                numerics.append(c)
        
        self.columns = X_train.columns
        
        self.hyper_params["categorical_feature"] = objects
        
        if self.optimization:
            # Running the optimizer
            overdone_control = DeltaYStopper(delta=0.0001)               # We stop if the gain of the optimization becomes too small
            time_limit_control = DeadlineStopper(total_time=1*2 * 5 * 7) # We impose a time limit (30 min) 60 * 5 * 7

            self.best_params = bayes_parameter_skpot_lgb(X_train, y_train,'LightGBM_regression', 
                                      callbacks=[overdone_control, time_limit_control])

            self.model = lgb.LGBMRegressor(**self.best_params)
        else:
            self.model = lgb.LGBMRegressor(**self.hyper_params)
            
        self.model_result = self.model.fit(X_train, y_train,
                eval_set=[(X_train, y_train),(X_validation, y_validation)],
                eval_metric='rmse',
                early_stopping_rounds=200,verbose=50)
        
        return self.model
    
    def predict(self,X_data):
        
        return np.maximum(self.model.predict(X_data),0)
    
    def model_save(self,path):
        self.model.booster_.save_model(path)
    
    def get_feature_importance(self):
        df_feature_importance = pd.DataFrame()
        df_feature_importance["feature"] = self.columns
        df_feature_importance["importance"] = self.model.feature_importances_
        df_feature_importance = df_feature_importance.sort_values(['importance'],ascending=False)
        return df_feature_importance
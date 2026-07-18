import os
import numpy as np
# General imports
import numpy as np
import pandas as pd
import os, sys, gc, time, warnings, pickle, psutil, random

from math import ceil

from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


warnings.filterwarnings('ignore')

def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    
def columns_to_str(df,columns):
    for name in columns:
        df[name] = df[name].astype(str)
    return df

def columns_to_int(df,columns):
    for name in columns:
        df[name] = df[name].astype(int)
    return df


def get_item_id(df):
    df["item_id"] = df["I100"].astype(str) +"_"+ df["C100"].astype(str) +"_"+ df["C101"].astype(str) 
    return df

def unique_comparations(training_df,submission_df,column_name,name=''):
    if name == '':
        name = column_name

    ids_submission = submission_df[column_name].unique()
    ids_training    = training_df[column_name].unique()
    print('unique '+name+' : ',len(set(ids_submission) | set(ids_training)))
    print('unknown '+name+' in submission :',set(ids_submission)-set(ids_training))
    return ids_training,ids_submission

def string_to_categorical(df):
    for name in df.columns:
        aux = df[name].dtype
        if str(aux) in ['str','object']:
            df[name] = df[name].astype('category')
            print(name,aux,df[name].dtype)
    return df

def categorical_to_numeric(df):
    cat_columns = df.select_dtypes(['category']).columns
    print(cat_columns)
    df[cat_columns] = df[cat_columns].apply(lambda x: x.cat.codes)
    df[cat_columns] = df[cat_columns].astype(int)
    return df

#This is a function that downcast the float columns, if you have too many columns to adjust and do not want to see to many messages proceesing, you could comment our the print() columns
def downcast_df_float_columns(df):
    list_of_columns = list(df.select_dtypes(include=["float64","float16","float32"]).columns)
        
    if len(list_of_columns)>=1:
        max_string_length = max([len(col) for col in list_of_columns]) # finds max string length for better status printing
        print("downcasting float for:", list_of_columns, "\n")
        
        for col in list_of_columns:
            print("reduced memory usage for:  ", col.ljust(max_string_length+2)[:max_string_length+2],
                  "from", str(round(df[col].memory_usage(deep=True)*1e-6,2)).rjust(8), "to", end=" ")
            df[col] = pd.to_numeric(df[col], downcast="float")
            print(str(round(df[col].memory_usage(deep=True)*1e-6,2)).rjust(8))
    else:
        print("no columns to downcast")
    
    gc.collect()
    print("done")
    
    return df


def downcast_df_int_columns(df):
    list_of_columns = list(df.select_dtypes(include=["int32", "int64"]).columns)
        
    if len(list_of_columns)>=1:
        max_string_length = max([len(col) for col in list_of_columns]) # finds max string length for better status printing
        print("downcasting integers for:", list_of_columns, "\n")
        
        for col in list_of_columns:
            print("reduced memory usage for:  ", col.ljust(max_string_length+2)[:max_string_length+2],
                  "from", str(round(df[col].memory_usage(deep=True)*1e-6,2)).rjust(8), "to", end=" ")
            df[col] = pd.to_numeric(df[col], downcast="integer")
            print(str(round(df[col].memory_usage(deep=True)*1e-6,2)).rjust(8))
    else:
        print("no columns to downcast")
    
    gc.collect()
    
    print("done")
    return df


def reduce_mem_usage(df):
    """ iterate through all the columns of a dataframe and modify the data type
        to reduce memory usage.        
    """
    start_mem = df.memory_usage().sum() / 1024**2
    print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            if str(col_type) == numerics:
                c_min = df[col].min()
                c_max = df[col].max()

                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            if str(col_type)[:5] == 'float':
                c_min = df[col].min()
                c_max = df[col].max()

                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            df[col] = df[col].astype('category')

    end_mem = df.memory_usage().sum() / 1024**2
    print('Memory usage after optimization is: {:.2f} MB'.format(end_mem))
    print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))
    
    print('*'*20)
    print('*'*20)
    start_mem = df.memory_usage().sum() / 1024**2
    print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))

    print("downcast_df_float_columns")
    #df = downcast_df_float_columns(df)
    print("downcast_df_int_columns")
    #df = downcast_df_float_columns(df)
    
    end_mem = df.memory_usage().sum() / 1024**2
    print('Memory usage after optimization is: {:.2f} MB'.format(end_mem))
    print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))

    return df

## Simple "Memory profilers" to see memory usage
def get_memory_usage():
    return np.round(psutil.Process(os.getpid()).memory_info()[0]/2.**30, 2) 
        

## Merging by concat to not lose dtypes
def merge_by_concat(df1, df2, merge_on):
    merged_gf = df1[merge_on]
    merged_gf = merged_gf.merge(df2, on=merge_on, how='left')
    new_columns = [col for col in list(merged_gf) if col not in merge_on]
    merged_gf.reset_index(inplace=True,drop=True)
    df1.reset_index(inplace=True,drop=True)
    df1 = pd.concat([df1, merged_gf[new_columns]], axis=1)
    return df1



def join_columns_string(data,columns):
    auxiliar = None
    for column in columns:
        if auxiliar is None:
            auxiliar = data[column].astype(str)
        else:
            auxiliar += '_' +data[column].astype(str)        
    return auxiliar

# describe for analysis
def my_df_describe(df,name = 'dataset',show = True,path='',save=False):
    
    path_analisis    = ''
    path_description = ''
    if save:
        path_analisis        = os.path.join(path,'analysis')
        path_description = os.path.join(path_analisis,'description') 
        for folder in [path,path_analisis,path_description]:
            if not os.path.isdir(folder):
                os.mkdir(folder)

    print(20*'*'+name+20*'*')
    objects = []
    numerics = []
    for c in df:
        if (str(df[c].dtype) in ['str','object','category','datetime64[ns]','bool']):
            objects.append(c)
        else:
            numerics.append(c)
    
    df = df.replace(to_replace=['',' ','None','NaN'], value=np.nan)
    numeric_desc, categorical_desc = None,None
    
    if len(numerics)>0:
        print('shape numerics : ',len(numerics))
        numeric_desc = df[numerics].describe().transpose()
        counting = df.nunique().transpose()
        numeric_desc['unique'] = counting[numerics]
        print('shape numeric_desc : ',numeric_desc.shape)
        numeric_desc['nulls'] = df[numerics].isna().sum().values
        numeric_desc['nulls_perc'] = df[numerics].isna().sum().values/df.shape[0]
        if save:
            filename = os.path.join(path_description,name+'_numeric_variables_description.csv')
            print('saving ',filename)
            numeric_desc.to_csv(filename)#,index=None

    if len(objects)>0:
        categorical_desc = df[objects].describe().transpose()
        #print(df[objects].isna().sum())
        #print(categorical_desc.shape)
        categorical_desc['nulls'] = df[objects].isna().sum().values
        categorical_desc['nulls_perc'] = df[objects].isna().sum().values/df.shape[0]
        if save:
            filename = os.path.join(path_description,name+'_categorical_variables_description.csv')
            print('saving',filename)
            categorical_desc.to_csv(filename)
    
    print('shape ',df.shape)
    if show:
        if len(numerics)>0:
            print(10*'*'+'numerics'+10*'*')
            display(numeric_desc)
        if len(objects)>0:
            print(10*'*'+'categorical'+10*'*')
            display(categorical_desc)
    
    return numeric_desc, categorical_desc

#removing nan

def remove_nan_train_test(df_train,df_test,main_columns,threshold):
    #main_columns = ['Z_MODELO','Z_PUNTO_VENTA','Z_GAMA','Z_WEEK','Z_WEEK_DATE','Demanda']
    df_train_numeric_desc, df_train_categorical_desc = my_df_describe(df_train,name = 'df_train',show = False,path='',save=False)

    df_test_numeric_desc, df_test_categorical_desc = my_df_describe(df_test,name = 'df_test',show = False,path='',save=False)


    print('df_train.shape',df_train.shape)
    print('df_test.shape ',df_test.shape)

    main_columns = set(main_columns) 
    drop_columns = set()

    drop_train_columns_nan = set((df_train_numeric_desc[df_train_numeric_desc['nulls_perc']>threshold]).index)
    drop_test_columns_nan = set((df_test_numeric_desc[df_test_numeric_desc['nulls_perc']>threshold]).index)

    drop_columns = drop_columns | drop_train_columns_nan | drop_test_columns_nan

    drop_train_columns_nan = set((df_train_categorical_desc[df_train_categorical_desc['nulls_perc']>threshold]).index)
    drop_test_columns_nan = set((df_test_categorical_desc[df_test_categorical_desc['nulls_perc']>threshold]).index)


    drop_columns = drop_columns | drop_train_columns_nan | drop_test_columns_nan


    columns = list((set(df_train.columns)-drop_columns)|main_columns)

    df_train = df_train[columns]
    df_test  = df_test[columns]

    print('df_train.shape',df_train.shape)
    print('df_test.shape ',df_test.shape)
    
    return df_train,df_test
import pandas as pd
import os

def get_store_item(df,s100,i100,c100,):
    return df[(df['Z_MODELO']==s100) & (df['Z_PUNTO_VENTA']==i100)& (df['Z_GAMA']==c100)]
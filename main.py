'''
In this file we are going to load the data and pass the data to all ML pipeline
to built complete Machine learning system
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import warnings
warnings.filterwarnings("ignore")
import logging
import sys
from log_code import setup_logging
logger = setup_logging("main")
from sklearn.model_selection import train_test_split
from missing_data_handling import missing
from vt_outlier import varibale_outlier_handling
from fs import best_columns
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler # Z_score
from all_models import common
from  sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import pickle

class CREDIT_CARD_APPLICATION_DEVELOPMENT:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path) # reading the dataset
            logger.info(f"The shape of the data was : {self.df.shape}")
            logger.info(f"Before Number of Null values : {self.df.isnull().sum()}")
            self.df = self.df.drop([150000,150001],axis=0)
            self.df = self.df.drop(['MonthlyIncome.1'],axis=1)
            logger.info(f"After Number of Null values : {self.df.isnull().sum()}")
            logger.info("=================Before=========================")
            logger.info(f"{self.df['MonthlyIncome'].dtype}")
            logger.info(f"{self.df['NumberOfDependents'].dtype}")
            self.df['NumberOfDependents'] = pd.to_numeric(self.df['NumberOfDependents'])
            logger.info("=================After=========================")
            logger.info(f"{self.df['MonthlyIncome'].dtype}")
            logger.info(f"{self.df['NumberOfDependents'].dtype}")
            self.X = self.df.iloc[: , :-1] # independent
            self.y = self.df.iloc[: , -1] # dependent
            self.y = self.y.map({'Good':1 , 'Bad':0}).astype(int)
            logger.info(f"Independent data : {self.X.shape} : \n : {self.X.isnull().sum()}")
            logger.info(f"Dependent data : {self.y.shape} : \n : {self.y.isnull().sum()}")
            logger.info(f"{self.y.value_counts()}")
            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)
            logger.info(f"Train Dataset size : {self.X_train.shape} => {self.y_train.shape}")
            logger.info(f"Test Dataset size : {self.X_test.shape} => {self.y_test.shape}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")

    def handling_missing_values(self):

        try:

            '''
             here we are going to implement to random sample imputation technique
            '''
            logger.info(f" Before Missing Value in train data :{self.X_train.isnull().sum()} ")
            logger.info(f" Before Missing Value in test data :{self.X_test.isnull().sum()} ")

            self.X_train, self.X_test = missing(self.X_train, self.X_test)

            logger.info(f" After Missing Value in train data :{self.X_train.isnull().sum()} ")
            logger.info(f" After Missing Value in test data :{self.X_test.isnull().sum()} ")

            '''
            since missing values completed we need to divide the data into 2 parts numerical column and categorical column
            '''

            logger.info(f"total data in x_train : {self.X_train.shape}")
            logger.info(f" total data in x_test : {self.X_test.shape}")
            #logger.info(f"{self.X_train.info()}")
            self.X_train_numerical=self.X_train.select_dtypes(exclude='str')
            self.X_train_categorical = self.X_train.select_dtypes(include='str')
            self.X_test_numerical = self.X_test.select_dtypes(exclude='str')
            self.X_test_categorical = self.X_test.select_dtypes(include='str')

            logger.info(f"===================X_train_saperation_detaile=================")
            logger.info(f"X_train : {self.X_train.shape} ")
            logger.info(f"X_train_numerical : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
            logger.info(f"X_train_categorical : {self.X_train_categorical.shape} : \n : {self.X_train_categorical.columns}")
            logger.info(f"====================X_test_saperation_detaile===================")
            logger.info(f"X_test : {self.X_test.shape} ")
            logger.info(f"X_test_numerical : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")
            logger.info(f"X_test_categorical : {self.X_test_categorical.shape} : \n : {self.X_test_categorical.columns}")

            '''
           from the above data we got to know that we training total we have 16 columns in 16 we have 11 num 5 categorical
           this info this for training data(X_train) and also for testing data (X_test)
            '''

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")

    def vt_outlier_handling(self):

        try:
            logger.info(f" Before X_train_numerical : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
            logger.info(f" Before X_test_numerical : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")
            self.X_train_numerical,self.X_test_numerical = varibale_outlier_handling(self.X_train_numerical,self.X_test_numerical)
            logger.info(f" After X_train_numerical : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
            logger.info(f" After X_test_numerical : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")


    def feature_selection(self):
        try:
           logger.info(f"Before feature Selection : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
           logger.info(f"Before feature Selection : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")
           self.X_train_numerical, self.X_test_numerical=best_columns(self.X_train_numerical,self.X_test_numerical,self.y_train)

           logger.info(f"After feature Selection : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
           logger.info(f"After feature Selection : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")

    def cat_to_num(self):
        try:
           logger.info(f"Categorical Columns : {self.X_train_categorical.columns}")
           '''
           Apply Nominal(One_hot_encoding) on Gender and Region column
           '''
           one_hot_obj=OneHotEncoder(drop='first')
           one_hot_obj.fit_transform(self.X_train_categorical[["Gender","Region"]])
           values_1=one_hot_obj.transform(self.X_train_categorical[["Gender","Region"]]).toarray()
           values_2=one_hot_obj.transform(self.X_test_categorical[["Gender","Region"]]).toarray()
           t1= pd.DataFrame(data=values_1,columns=one_hot_obj.get_feature_names_out())
           t2= pd.DataFrame(data=values_2,columns=one_hot_obj.get_feature_names_out())
           self.X_train_categorical.reset_index(drop=True, inplace=True)
           self.X_test_categorical.reset_index(drop=True, inplace=True)
           t1.reset_index(drop=True, inplace=True)
           t2.reset_index(drop=True, inplace=True)
           self.X_train_categorical_new = pd.concat([self.X_train_categorical,t1],axis=1)
           self.X_test_categorical_new = pd.concat([self.X_test_categorical,t2],axis=1)
           self.X_train_categorical_new=self.X_train_categorical_new.drop(['Gender','Region'],axis=1)
           self.X_test_categorical_new=self.X_test_categorical_new.drop(['Gender','Region'],axis=1)

           '''
           Odina Encoding on Rent Own House | Occupation | Education 
           '''

           odi_obj=OrdinalEncoder()
           odi_obj.fit(self.X_train_categorical[["Rented_OwnHouse","Occupation","Education"]])
           values_3=odi_obj.transform(self.X_train_categorical[["Rented_OwnHouse","Occupation","Education"]])
           values_4=odi_obj.transform(self.X_test_categorical[["Rented_OwnHouse","Occupation","Education"]])

           t3=pd.DataFrame(data=values_3,columns=odi_obj.get_feature_names_out()+"_odinal")
           t4=pd.DataFrame(data=values_4,columns=odi_obj.get_feature_names_out()+"_odinal")

           t3.reset_index(drop=True, inplace=True)
           t4.reset_index(drop=True, inplace=True)

           self.X_train_categorical_new.reset_index(drop=True, inplace=True)
           self.X_test_categorical_new.reset_index(drop=True, inplace=True)

           self.X_train_categorical_new=pd.concat([self.X_train_categorical_new,t3],axis=1)
           self.X_test_categorical_new=pd.concat([self.X_test_categorical_new,t4],axis=1)

           self.X_train_categorical_new=self.X_train_categorical_new.drop(["Rented_OwnHouse","Occupation","Education"],axis=1)
           self.X_test_categorical_new=self.X_test_categorical_new.drop(["Rented_OwnHouse","Occupation","Education"],axis=1)

           logger.info(f"After Converting categorical data to Numerical")
           logger.info(f"X_train_cat_data :{self.X_train_categorical_new.shape} : \n : {self.X_train_categorical_new.columns} : {self.X_train_categorical_new.isnull().sum()}")
           logger.info(f"X_test_cat_data : {self.X_test_categorical_new.shape} : \n : {self.X_test_categorical_new.columns} : { self.X_test_categorical_new.isnull().sum()}")

           '''
           Finally we need to combine the data (numerical column and categorical column)
           '''
           self.X_train_numerical.reset_index(drop=True, inplace=True)
           self.X_test_numerical.reset_index(drop=True, inplace=True)

           self.X_train_categorical_new.reset_index(drop=True, inplace=True)
           self.X_test_categorical_new.reset_index(drop=True, inplace=True)

           self.final_training_data=pd.concat([self.X_train_numerical,self.X_train_categorical_new],axis=1)
           self.final_testing_data=pd.concat([self.X_test_numerical, self.X_test_categorical_new],axis=1)

           logger.info(f"========================= Final Dataset =======================")
           logger.info(f"Final Train Independent data")
           logger.info(f"{self.final_training_data.shape} : \n : {self.final_training_data.columns} : \n : {self.final_training_data.isnull().sum()}")
           logger.info(f"{self.final_testing_data.shape} : \n : {self.final_testing_data.columns} : \n : {self.final_testing_data.isnull().sum()}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")

    def balance_data(self):
        try:

            logger.info(f"===========Before Checking Data is Balanced or Not=============")
            logger.info(f"Number of rows for Good Customers : {1} -> : {sum(self.y_train == 1) }")
            logger.info(f"Number of rows for Bad Customers : {0} -> : {sum(self.y_train == 0)}")
            smote_reg=SMOTE(random_state=42)
            self.final_training_data_up,self.y_train_up = smote_reg.fit_resample(self.final_training_data,self.y_train)
            logger.info(f"===========After Checking Data is Balanced or Not=============")
            logger.info(f"Number of rows for Good Customers : {1} -> : {sum(self.y_train_up == 1)}")
            logger.info(f"Number of rows for Bad Customers : {0} -> : {sum(self.y_train_up == 0)}")

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")

    def scaling_data(self):
        try:

           print(self.final_training_data_up)
           sc=StandardScaler()
           sc.fit(self.final_training_data_up)
           self.final_training_data_up_scaled = sc.transform(self.final_training_data_up)
           self.final_testing_data_scaled = sc.transform(self.final_testing_data)
           print(self.final_training_data_up_scaled)
          # common(self.final_training_data_up_scaled,self.y_train_up,self.final_testing_data_scaled,self.y_test)
           logger.info(f"===========Training Logistic Regression==============")
           self.reg=LogisticRegression()
           self.reg.fit(self.final_training_data_up_scaled,self.y_train_up) # trainnig completed
           self.y_test_prediction=self.reg.predict(self.final_testing_data_scaled)
           logger.info(f"Test Data Accuracy :{accuracy_score(self.y_test,self.y_test_prediction)}")
           logger.info(f"Confusion Matrix : {confusion_matrix(self.y_test,self.y_test_prediction)}")
           logger.info(f"Classification Report : {classification_report(self.y_test,self.y_test_prediction)}")
           logger.info(f"==============Saving the Scaled and Logistic Regression Model into Pickle File=================")
           with open("standard_scaler.pkl", "wb") as f:
               pickle.dump(sc,f)

           with open("Credit_card_APP.pkl", "wb") as f1:
               pickle.dump(self.reg,f1)




        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")






if __name__ == "__main__":
    try:
      obj = CREDIT_CARD_APPLICATION_DEVELOPMENT("creditcard.csv")
      obj.handling_missing_values()
      obj.vt_outlier_handling()
      obj.feature_selection()
      obj.cat_to_num()
      obj.balance_data()
      obj.scaling_data()

    except Exception as e:
         er_ty, er_msg, er_line = sys.exc_info()
         logger.warning(f"Error in line no : {er_line.tb_lineno} : due to : {er_ty} and reason : {er_msg}")


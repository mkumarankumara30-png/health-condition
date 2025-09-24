import pandas as pd
from sklearn.preprocessing import  OneHotEncoder,OrdinalEncoder,LabelEncoder
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import  seaborn as sns
from sklearn import  tree



pd.set_option("display.max_columns",None) #this code helps to view maxi column
pd.set_option("display.max_colwidth",None) # this code helps to max width in between the columns

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")  # reading file
print(df)

total_columns = df.columns # to know total number of columns
print(total_columns)

data_types =df.dtypes # to know data types
print(data_types)

data_information = df.info() # to know about complete data set info
print(data_information)

null_data = df.isna().sum() # finding empty data
print(null_data)

df.dropna(inplace=True) # delete empty data for entire data set
print(df)

df["Physical Activity Level"] = df["Physical Activity Level"].fillna(df["Physical Activity Level"].mean())
print(df["Physical Activity Level"])   # delete  empty data for particular column


df.reset_index(inplace=True) # rest index all rows
print(df)

finding_duplicate =df.duplicated() # finding duplicate data
print(finding_duplicate)

null_data = df.isna().sum() # finding empty data
print(null_data)

category_bmi = df["BMI Category"].unique() # finding particular columns unique name
print(category_bmi)
category = df["Gender"].unique() # finding particular columns unique name
print(category)
category = df["Gender"].nunique() # finding particular columns  of total number of unique categorical data
print(category)


category_value = df["Occupation"].value_counts()# finding particular columns  of total number of  categorical value counts
print(category_value)



df["Gender_encoded"] = df["Gender"].map({"Male":1,"Female":2}) # mapping the unique data in gender & bmi category columns
print(df["Gender_encoded"]),print(df)

df["BMI Category"] = df["BMI Category"].map({"Obese":"3","Normal Weight":"2","Normal":"1","Overweight":"4"}).astype(str) # mapping the unique data
print(df["BMI Category"]),print(df)


# transform the data from str to int

od = OrdinalEncoder()
df["Stress_encode"]= od.fit_transform(df[["Stress Level"]])
print(df["Stress_encode"]),print(df)


lb = LabelEncoder()
df["Occupation_encode"]= lb.fit_transform(df[["Occupation"]])
print(df["Occupation_encode"]),print(df)

"""od =OrdinalEncoder()
df["BMI"]=od.fit_transform(df[["BMI Category"]])
print(df["BMI"])"""

lb = LabelEncoder()
df["physical_encode"]= lb.fit_transform(df[["Physical Activity Level"]])
print(df["physical_encode"]),print(df)


# select features and target

x = df[["physical_encode","Gender_encoded","Sleep Duration","Age","Quality of Sleep","Occupation_encode","Stress_encode"]]
y = df["BMI Category"]
print(x)


# to train and set the the model

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# model name decisiontreeclassifier

model = DecisionTreeClassifier(criterion="gini",max_depth=3,random_state=42)
model.fit(x_train,y_train)
print(x_test)

# to predicted target

y_predi =model.predict(x_test)
print(y_predi)

# to predicted accurracy

accuracy =accuracy_score(y_test,y_predi)
print(f"accuracy value:{accuracy:.2f}")


# to create visualization

data_for_pie = df
label =data_for_pie["Gender"].astype(str)


selected_columns =["physical_encode","Gender_encoded","Sleep Duration","Occupation_encode"]
plt.figure(figsize=(10,10))
tree.plot_tree(model,feature_names=x.columns,class_names=np.unique(y).astype(str),rounded=True,filled=True,fontsize=5)
plt.show()


plt.figure(figsize=(6,6))
plt.pie(df["BMI Category"].value_counts(),labels=df["BMI Category"].value_counts().index,autopct='%1.1f%%', startangle=90)
plt.title("BMI LEVEL")
plt.show()



plt.figure(figsize=(6,6))
plt.pie(df["Gender"].value_counts(),labels=df["Gender"].value_counts().index,autopct='%1.1f%%' ,startangle=90)
plt.title("health condition")
plt.axis("equal")
plt.show()




sns.set(style="darkgrid")
for columns in selected_columns:
    plt.figure(figsize=(6,6))
    sns.kdeplot(data=df,x=columns,fill=True,color="blue")
    plt.ylabel("density")
    plt.xlabel(columns)
    plt.title("human lifestyle")
    plt.show()


# Set the plot style
sns.set(style="whitegrid")

# Create the box plot
plt.figure(figsize=(12, 6))
sns.boxplot(x="Occupation", y="Sleep Duration", data=df, palette="Set3")
# Rotate x-axis labels for better readability
plt.xticks(rotation=45)

# Add title and labels
plt.title("Sleep Duration by Occupation")
plt.xlabel("Occupation")
plt.ylabel("Sleep Duration (hours)")

# Show the plot
plt.tight_layout()
plt.show()


# Count the occurrences of each gender
gender_counts = df['Gender'].value_counts()

# Plot pie chart
plt.figure(figsize=(6,6))
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
plt.title('Gender Distribution')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.show()

# Set the plot style
sns.set(style="whitegrid")

# Create the box plot
plt.figure(figsize=(8, 6))
sns.boxplot(x="Gender", y="Stress Level", data=df, palette="pastel")

# Add title and labels
plt.title("Stress Level by Gender")
plt.xlabel("Gender")
plt.ylabel("Stress Level")

# Show the plot
plt.tight_layout()
plt.show()

sns.set(style="whitegrid")

# Create the violin plot
plt.figure(figsize=(10, 6))
sns.violinplot(x="Gender", y="Sleep Duration", data=df, palette="Set2")

# Add title and axis labels
plt.title("Sleep Duration Distribution by Gender")
plt.xlabel("Gender")
plt.ylabel("Sleep Duration (hours)")

# Show the plot
plt.tight_layout()
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

data= pd.read_csv("data.csv")

x = data[["load"]]
y = data[["extension"]]

plt.scatter(x,y)
plt.show()
model = LinearRegression()
model.fit(x,y)



new_extension = model.predict([[55]])
print(new_extension)







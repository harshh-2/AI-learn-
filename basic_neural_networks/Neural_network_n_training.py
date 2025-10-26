import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data={
    'feat1':[0.1,0.2,0.3,0.7,0.9],
     'feat2':[0.5,0.4,0.3,0.7,0.9],
     'label':[0,0,1,1,1]
}

df= pd.DataFrame(data)
x=df[['feat1','feat2']].values
y=df['label'].values
model=Sequential()
model.add(Dense(8,input_dim=2,activation='relu'))
model.add(Dense(1,activation='sigmoid'))
model.compile(loss='binary_crossentropy',
              optimizer='adam',metrics=['accuracy'])

model.fit(x,y,epochs=100,batch_size=1,verbose=1)
test_data=np.array([[0.9,0.9]])
prediction=model.predict(test_data)
prediction_label=(prediction>0.5).astype(int)

print(prediction)
print(prediction_label)

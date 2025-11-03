import sys
sys.stdout.reconfigure(encoding='utf-8')




from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
(x_train,y_train ),(x_test,y_test)= mnist.load_data()

import matplotlib.pyplot as plt
n=10
plt.figure(figsize=(20,4))
for i in range(n):
    ax = plt.subplot(2,n ,i+1)
    plt.imshow(x_test[i].reshape(28,28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
# plt.show()
plt.close()

print("Previous x_train Shape: {} \n Previous y_train Shape:{}".format(x_train.shape,y_train.shape))
x_train=x_train.reshape(60000,784)
x_test = x_test.reshape(10000,784)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /=255
x_test /=255
classes = 10
y_train = to_categorical(y_train ,classes)
y_test = to_categorical(y_test ,classes)
print("New x-train Shape : {} \nNew Y-Train shape:{}".format(x_train.shape ,y_train.shape))

input_size = 784
batch_size = 100
hidden1 = 784
hidden2=20
classes = 10
epochs = 2

model = Sequential()
model.add(Dense(20,input_dim=input_size, activation ='relu'))
model.add(Dense (20, activation='relu') )
model.add(Dense(classes , activation='softmax'))

model.compile(loss='categorical_crossentropy',
              metrics =['accuracy'],optimizer='sgd')

model.summary()


from time import time
tic = time()
model.fit(x_train ,y_train ,batch_size=batch_size, epochs=epochs ,verbose=1)
toc = time()
print("Model traning took {} secs".format(toc - tic))

from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt

y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.where(y_pred_probs > 0.5,1,0)

test_accuracy = accuracy_score(y_pred,y_test)
print("\n Test Accuracy : {}".format(test_accuracy))

mask = range(20,5)

x_valid = x_test[0:20]
actual_labels = y_test[0:20]

y_pred_probs_valid = model.predict(x_valid)
y_pred_valid = np.where(y_pred_probs_valid>0.5,1,0)

n= len(x_valid)
plt.figure(figsize=(20,4))

for i in range(n):
    ax = plt.subplot(2,n ,i+1)
    plt.imshow(x_valid[i].reshape(28,28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    predicted_digit = np.argmax(y_pred_probs_valid[i])
    ax = plt.subplot(2,n,i + 1 + n)
    plt.text(0.5,0.5, str(predicted_digit),fontsize=12, ha='center' ,va='center')
    plt.axis('off')

plt.show()
plt.close()
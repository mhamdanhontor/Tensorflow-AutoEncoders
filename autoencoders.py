
# import tensorflow as tf 
# from tensorflow.keras.datasets import mnist
# import numpy as np
# import matplotlib.pyplot as plt

# (x_train , _ ),(x_test , _ ) = mnist.load_data()

# n=10
# plt.figure(figsize=(20,4))
# for i in range(n):
#     ax = plt.subplot(1,n,i + 1)
#     plt.imshow(x_test[i].reshape(28,28))
#     plt.gray()
#     ax.get_xaxis().set_visible(False)
#     ax.get_yaxis().set_visible(False)
# # plt.show()
# # plt.close()

# x_train = x_train.astype('float32') / 255
# x_test = x_test.astype('float32') / 255

# x_train = x_train.reshape((len(x_train), 28*28*1))
# x_test = x_test.reshape((len(x_test), 28*28*1))
# # print("X_TRain Shape :",x_train.shape)
# # print("X_Test Shape :",x_test.shape)

# from tensorflow.keras.layers import Input ,Conv2D , MaxPooling2D ,UpSampling2D ,Flatten ,Reshape
# from tensorflow.keras.models import  Model 

# input_layer_cnv = Input(shape = (28,28,1))

# ae_cnv_en = Conv2D(32,(3,3), activation = "relu",padding = "same",kernel_initializer="he_normal")(input_layer_cnv)
# ae_cnv_en = MaxPooling2D((2,2),padding="same")(ae_cnv_en)

# ae_cnv_en = Conv2D(32,(3,3), activation = "relu",padding = "same")(input_layer_cnv)
# ae_cnv_en = MaxPooling2D((2,2),padding="same")(ae_cnv_en)

# ae_cnv_en = Conv2D(4,(3,3), activation = "relu",padding = "same")(input_layer_cnv)
# ae_cnv_en = MaxPooling2D((2,2),padding="same")(ae_cnv_en)

# ae_cnv_en = Flatten(name="bot")(ae_cnv_en)

# ae_cnv_de = Reshape((4,4,4),input_shape=(64,),name = "botnext0")(ae_cnv_en)
# ae_cnv_de = Conv2D(4,(3,3), activation= "relu",padding="same",name="botnext1")(ae_cnv_de)
# ae_cnv_de = UpSampling2D((2,2),name="botnext2")(ae_cnv_de)

# ae_cnv_de = Conv2D(32,(3,3), activation= "relu",padding="same",name="botnext3")(ae_cnv_de)
# ae_cnv_de = UpSampling2D((2,2),name="botnext4")(ae_cnv_de)

# ae_cnv_de = Conv2D(32,(3,3), activation= "relu",padding="same",name="botnext5")(ae_cnv_de)
# ae_cnv_de = UpSampling2D((2,2),name="botnext6")(ae_cnv_de)

# ae_cnv_de = Conv2D (1,(3,3),activation = "sigmoid",padding="same", name="botnext7")(ae_cnv_de)
# Ae_Conv = Model(inputs = input_layer_cnv,outputs=ae_cnv_de)

# Ae_Conv.compile(optimizer=tf.keras.optimizers.SGD(0.09 ,clipvalue=2.5 ,loss='binary_crossentropy' , metrics=['accuracy']))
# Ae_Conv.summary()




import sys
sys.stdout.reconfigure(encoding='utf-8')

import tensorflow as tf 
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, _), (x_test, _) = mnist.load_data()

n=10
plt.figure(figsize=(20,4))
for i in range(n):
    ax = plt.subplot(1,n,i + 1)
    plt.imshow(x_test[i].reshape(28,28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
# plt.show()
# plt.close()


# Normalize and reshape data
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255
x_train = np.reshape(x_train, (len(x_train), 28, 28, 1))
x_test = np.reshape(x_test, (len(x_test), 28, 28, 1))

from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Flatten, Dense, Reshape, Cropping2D
from tensorflow.keras.models import Model 

# Define the input layer
input_layer_cnv = Input(shape=(28, 28, 1))

# Encoder
ae_cnv_en = Conv2D(32, (3, 3), activation="relu", padding="same")(input_layer_cnv)
ae_cnv_en = MaxPooling2D((2, 2), padding="same")(ae_cnv_en)
ae_cnv_en = Conv2D(32, (3, 3), activation="relu", padding="same")(ae_cnv_en)
ae_cnv_en = MaxPooling2D((2, 2), padding="same")(ae_cnv_en)
ae_cnv_en = Conv2D(4, (3, 3), activation="relu", padding="same")(ae_cnv_en)
ae_cnv_en = MaxPooling2D((2, 2), padding="same")(ae_cnv_en)

# Bottleneck (no reshape here, just keep it flat)
ae_cnv_en = Flatten(name="bot")(ae_cnv_en)

# Decoder
ae_cnv_de = Dense(4 * 4 * 4, activation="relu")(ae_cnv_en)  # Ensure correct dimensions for the next Conv2D layer
ae_cnv_de = Reshape((4, 4, 4), name="botnext0")(ae_cnv_de)
ae_cnv_de = Conv2D(4, (3, 3), activation="relu", padding="same", name="botnext1")(ae_cnv_de)
ae_cnv_de = UpSampling2D((2, 2), name="botnext2")(ae_cnv_de)

ae_cnv_de = Conv2D(32, (3, 3), activation="relu", padding="same", name="botnext3")(ae_cnv_de)
ae_cnv_de = UpSampling2D((2, 2), name="botnext4")(ae_cnv_de)

ae_cnv_de = Conv2D(32, (3, 3), activation="relu", padding="same", name="botnext5")(ae_cnv_de)
ae_cnv_de = UpSampling2D((2, 2), name="botnext6")(ae_cnv_de)

# Crop the extra pixels to return to (28, 28, 1)
ae_cnv_de = Cropping2D(((2, 2), (2, 2)), name="botnext7")(ae_cnv_de)

# Output layer
ae_cnv_de = Conv2D(1, (3, 3), activation="sigmoid", padding="same", name="botnext8")(ae_cnv_de)

# Model definition
Ae_Conv = Model(inputs=input_layer_cnv, outputs=ae_cnv_de)

# Compile model
Ae_Conv.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.09, clipvalue=2.5), 
                loss='binary_crossentropy', 
                metrics=['accuracy'])

# Summary of the model
Ae_Conv.summary()


# Train the model
from time import time
tic = time()
Ae_Conv.fit(x_train, x_train, epochs=50, verbose=2, batch_size=256, shuffle=False, validation_split=0.1)
toc = time()
print("Training took {} seconds".format(toc - tic))




decoded_images = Ae_Conv.predict(x_test)
print("Recreates Images Representation of Shape {} using Decoder and reduced image Representation ".format(toc - tic))
n = 10
k = 12 
plt.figure(figsize=(20,4))
for i in range(n):
    ax = plt.subplot(2,n,i+1)
    plt.imshow(x_test[i*k].reshape(28,28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    ax = plt.subplot(2,n,i+1+n)
    plt.imshow(decoded_images[i*k].reshape(28,28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()


ae_conv_encoders = Model(inputs = input_layer_cnv , outputs = Ae_Conv.get_layer("bot").output , name = "Conv_AE_encders")
ae_conv_encoders.summary()
encoded_imgs = ae_conv_encoders.predict(x_test)
print(encoded_imgs.shape)

encode_inp_cnv = Input(shape = (64,))
tmp_dec = Ae_Conv.get_layer("botnext0")(encode_inp_cnv)
for i in range(1,8):
    st = "botnext{}.format(i)"
    tmp_dec = Ae_Conv.get_layer(f"botnext{i}")(tmp_dec)

ae_cnv_decoder = Model(inputs = encode_inp_cnv , outputs = tmp_dec ,  name="Conv_AE_decoder")
ae_cnv_decoder.summary()

x_train = x_train.reshape(x_train.shape[0], 28,28,1)
x_test = x_test.reshape(x_test.shape[0], 28,28,1)
print(x_train.shape , x_test.shape)
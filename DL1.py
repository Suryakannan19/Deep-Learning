import tensorflow as tf
import numpy as np

(x_train,y_train),(x_test,y_test) = tf.keras.datasets.mnist.load_data() ##mnist dataset
x_train = x_train.astype("float32")/255.0
x_test = x_test.astype("float32")/255.0
x_train = x_train.reshape(-1,28*28)
x_test = x_test.reshape(-1,28*28)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128,activation="relu",input_shape=(784,)),##layer 1
    tf.keras.layers.Dropout(0.3),##dropout layer
    tf.keras.layers.Dense(64,activation='relu'),##layer 2
    tf.keras.layers.Dropout(0.3),##dropout layer
    tf.keras.layers.Dense(10,activation='softmax')##Output layer 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])##compile the model

history = model.fit(x_train,y_train,epochs=5,batch_size=32,validation_split=0.1)##train the model

test_loss, test_acc = model.evaluate(x_test,y_test, verbose =0)##evaluate the model
print("Test accuracy:", f"{test_acc:.3f}")

pred = model.predict(x_test[:10])##predict the output
print("Predicted:", np.argmax(pred, axis=1))##print the predicted labels
print("True :", y_test[:10])##print the true labels

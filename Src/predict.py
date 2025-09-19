import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


model = tf.keras.models.load_model("../models/cifar10_cnn.h5")


class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test / 255.0

idx = 12
img = np.expand_dims(x_test[idx], axis=0)
prediction = model.predict(img)
pred_label = class_names[np.argmax(prediction)]

plt.imshow(x_test[idx])
plt.title(f"Predicted: {pred_label}")
plt.show()

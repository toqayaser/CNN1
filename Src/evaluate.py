import tensorflow as tf

model = tf.keras.models.load_model("../models/cifar10_cnn.h5")

(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test / 255.0
y_test = tf.keras.utils.to_categorical(y_test, 10)

loss, acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {acc:.4f}")

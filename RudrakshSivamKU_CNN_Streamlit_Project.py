import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from tensorflow import keras
from tensorflow.keras import layers


def show_images(images, titles, filename):
    plt.figure(figsize=(10, 4.5))
    for i, (image, title) in enumerate(zip(images[:10], titles[:10])):
        plt.subplot(2, 5, i + 1)
        plt.imshow(image.squeeze(), cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_history(history):
    plt.figure(figsize=(10, 3.5))
    for position, metric in enumerate(["accuracy", "loss"]):
        plt.subplot(1, 2, position + 1)
        plt.plot(history.history[metric], label="Training")
        plt.plot(history.history["val_" + metric], label="Validation")
        plt.title(metric.title())
        plt.xlabel("Epoch (starting at 0)")
        plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()


def load_data():
    return keras.datasets.mnist.load_data()


def run_cnn():
    keras.utils.set_random_seed(42)

    (x_train, y_train), (x_test, y_test) = load_data()
    print("Train:", x_train.shape, "Test:", x_test.shape)
    print("Classes:", np.unique(y_train))
    show_images(x_train, [f"Label: {y}" for y in y_train[:10]], "samples.png")

    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255
    y_train_hot = keras.utils.to_categorical(y_train, 10)
    y_test_hot = keras.utils.to_categorical(y_test, 10)

    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    history = model.fit(
        x_train,
        y_train_hot,
        epochs=5,
        batch_size=128,
        validation_split=0.1,
        verbose=2,
    )
    plot_history(history)

    loss, accuracy = model.evaluate(x_test, y_test_hot, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}  Test loss: {loss:.4f}")

    predicted = model.predict(x_test, verbose=0).argmax(axis=1)
    for name, mask in [("correct", predicted == y_test), ("incorrect", predicted != y_test)]:
        indices = np.where(mask)[0][:10]
        titles = [f"Actual {y_test[index]}, Pred {predicted[index]}" for index in indices]
        show_images(x_test[indices], titles, name + ".png")
    print("Wrong predictions:", int((predicted != y_test).sum()))


def get_grade(percentage):
    for minimum, grade in [(90, "O"), (80, "A+"), (70, "A"), (60, "B+"), (50, "B")]:
        if percentage >= minimum:
            return grade
    return "RA"


def run_app():
    st.title("Student Marks Calculator")
    st.write(
        "Enter your name and marks (0 to 100), then press Calculate. "
        "Pass mark is 50 in every subject."
    )
    name = st.text_input("Student name")
    subjects = ["Maths", "Physics", "Chemistry", "English", "Computer Science"]
    entries = {subject: st.text_input(f"{subject} marks") for subject in subjects}

    if not st.button("Calculate"):
        return
    if not name.strip():
        st.error("Please enter the student name.")
        return

    marks = {}
    for subject, text in entries.items():
        try:
            value = float(text)
        except ValueError:
            st.error(f"{subject}: enter a number.")
            return
        if not 0 <= value <= 100:
            st.error(f"{subject}: marks must be between 0 and 100.")
            return
        marks[subject] = value

    total = sum(marks.values())
    percentage = total / len(marks)
    passed = all(mark >= 50 for mark in marks.values())

    st.subheader(f"Result for {name.strip()}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total", f"{total:g} / {100 * len(marks)}")
    col2.metric("Percentage", f"{percentage:.2f}%")
    col3.metric("Grade", get_grade(percentage) if passed else "RA")
    if passed:
        st.success("PASS")
    else:
        st.warning("FAIL: at least one subject is below 50.")
    st.bar_chart(marks)


if __name__ == "__main__":
    if st.runtime.exists():
        run_app()
    else:
        run_cnn()

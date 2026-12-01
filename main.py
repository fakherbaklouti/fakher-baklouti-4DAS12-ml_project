"""Command-line interface for the machine learning pipeline."""

import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    """Execute the machine learning pipeline based on CLI arguments."""

    parser = argparse.ArgumentParser(description="Modular Machine Learning Pipeline")

    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--predict", action="store_true")

    args = parser.parse_args()

    if args.prepare:
        x_train, x_test, y_train, y_test = prepare_data()
        print("Data preparation completed!")

    if args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model training completed!")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)

    if args.load:
        model = load_model()

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        predictions = predict(x_test)
        print("Predictions:", predictions[:10])


if __name__ == "__main__":
    main()

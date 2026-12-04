import joblib

# Load the trained ML pipeline
model = joblib.load("model/spam_classifier.pkl")

# Test messages
messages = [
    "Hey dude, how are you?",
    "Congratulations! You won a free prize. Click here!",
    "Your payment was successful."
]

# Make predictions
predictions = model.predict(messages)

# Get prediction probabilities
probabilities = model.predict_proba(messages)

# Find the Spam probability column
spam_index = list(model.classes_).index("Spam")

# Display results
for message, prediction, probability in zip(
    messages, predictions, probabilities
):
    print("Message:", message)
    print("Prediction:", prediction)
    print("Spam Probability:", probability[spam_index])
    print("-" * 50)
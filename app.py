import os
import json
import requests
import gradio as gr

# Your Azure ML endpoint
AZURE_URL = "https://fraud-detection-1df0.eastasia.inference.ml.azure.com/score"
AZURE_KEY = os.getenv("Credit_card_fraud_detection_endpoint_key")  # from Hugging Face secret

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {AZURE_KEY}",
    "azureml-model-deployment": "blue",  # optional if you want to force a specific deployment
}

# Function to call Azure endpoint
def predict_fraud(Time, V1, V2, V3, V4, V5, V6, V7, V8, V9,
                  V10, V11, V12, V13, V14, V15, V16, V17, V18, V19,
                  V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount):

    # Prepare input payload
    data = {
        "input_data": {
            "columns": [
                "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
                "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
                "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount"
            ],
            "data": [[Time, V1, V2, V3, V4, V5, V6, V7, V8, V9,
                      V10, V11, V12, V13, V14, V15, V16, V17, V18, V19,
                      V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount]]
        }
    }

    response = requests.post(AZURE_URL, headers=headers, data=json.dumps(data))

    if response.status_code != 200:
        return f"❌ Request failed: {response.status_code}\n{response.text}"

    try:
        result = response.json()
        return f"✅ Prediction: {result}"
    except Exception as e:
        return f"Error parsing response: {e}\n\nRaw: {response.text}"


# Build a Gradio interface
inputs = [
    gr.Number(label="Time"),
    *[gr.Number(label=f"V{i}") for i in range(1, 29)],
    gr.Number(label="Amount"),
]

iface = gr.Interface(
    fn=predict_fraud,
    inputs=inputs,
    outputs="text",
    title="💳 Fraud Detection Model",
    description="Enter transaction data to predict if it's fraudulent using an Azure ML endpoint.",
)

iface.launch()
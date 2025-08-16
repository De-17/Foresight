import gradio as gr
from pipeline import pipeline

def interface(models):
    if not models:
        return "No models selected", "No models selected", None, None, None
    # The pipeline function is now called without the dataset argument.
    return pipeline(models)

gr.Interface(
    fn=interface,
    inputs=[
        gr.CheckboxGroup(["LSTM", "Transformer", "LNN", "XGBoost"], label="Select Models")
    ],
    outputs=[
        gr.Text(label="Train RMSE"),
        gr.Text(label="Test RMSE"),
        gr.Plot(label="Train Forecast"),
        gr.Plot(label="Test Forecast"),
        gr.Plot(label="Model RMSE Comparison")
    ],
    title="Caruana Ensemble Stock Forecaster",
    description="Run a greedy Caruana ensemble on time series predictions from base learners for stock price prediction."
).launch()
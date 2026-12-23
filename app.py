from fastai.vision.all import *
import gradio as gr

# Load the trained model
learn = load_learner('export.pkl')

# Function to classify an image
def classify_image(img):
    pred, idx, probs = learn.predict(img)

    return {
        str(learn.dls.vocab[i]): float(probs[i])
        for i in range(len(probs))
    }

# Create the Gradio interface
demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Bear Classifier 🐻",
    description="Upload an image of a bear to identify its species!"
)

# Launch the application
import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
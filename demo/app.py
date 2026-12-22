from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import torch

from src.config import RESULTS_DIR
from src.inference import export_demo_examples, load_inference_models, run_demo_inference, select_default_demo_checkpoints


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the GTSRB style-robustness demo.")
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser


def build_demo(models, *, example_paths: list[Path] | None = None):
    labels = list(models.keys())

    def _predict(upload_image, selected_model, severity):
        return run_demo_inference(
            models,
            upload_image=upload_image,
            selected_model=selected_model,
            severity=severity,
        )

    with gr.Blocks(title="Cross-Dataset Style Robustness Demo") as demo:
        gr.Markdown(
            """
            # GTSRB Style Robustness Demo
            Upload a traffic sign image, choose a trained checkpoint, and inspect how prediction confidence changes under evaluation-time corruptions.
            """
        )
        with gr.Row():
            upload = gr.Image(type="pil", label="Upload a road sign image")
        if example_paths:
            gr.Examples(
                examples=[[str(path)] for path in example_paths],
                inputs=[upload],
                label="Example GTSRB Images",
            )
        with gr.Row():
            selected_model = gr.Dropdown(
                choices=labels,
                value=labels[0],
                label="Model",
            )
            severity = gr.Slider(minimum=0.0, maximum=0.8, value=0.0, step=0.1, label="Corruption Severity")
        run_button = gr.Button("Predict")
        with gr.Row():
            preview = gr.Image(type="pil", label="Normalized / Corrupted Input")
            prediction = gr.Textbox(label="Prediction", interactive=False)
            probabilities = gr.Label(num_top_classes=3, label="Top Probabilities")
        run_button.click(
            _predict,
            inputs=[upload, selected_model, severity],
            outputs=[preview, prediction, probabilities],
        )
    return demo


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_paths = [Path(path) for path in args.checkpoints] if args.checkpoints else select_default_demo_checkpoints()
    if not checkpoint_paths:
        raise FileNotFoundError("No GTSRB checkpoints were found. Pass them with --checkpoints.")
    models = load_inference_models(checkpoint_paths, device=torch.device("cpu"))
    for label, loaded in models.items():
        if loaded.dataset_name != "gtsrb":
            raise ValueError(f"Demo only supports GTSRB checkpoints. '{label}' belongs to '{loaded.dataset_name}'.")
    example_paths = export_demo_examples(output_dir=RESULTS_DIR / "gtsrb" / "demo_examples")
    demo = build_demo(models, example_paths=example_paths)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()

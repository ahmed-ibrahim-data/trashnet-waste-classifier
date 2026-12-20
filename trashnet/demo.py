import argparse

import torch

from .config import ARTIFACTS, CLASSES, CLASS_NAMES_AR, MODELS
from .images import NORMALIZE, prepare_image
from .models import load_checkpoint

import gradio as gr

CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin-inline: auto !important;
    padding-top: 1.25rem !important;
}
#intro {
    direction: rtl;
    background: #123f35;
    color: #eef7f2;
    border-radius: 18px;
    padding: clamp(1.25rem, 4vw, 2rem);
    margin-bottom: .5rem;
}
#intro h1 {
    margin: 0 0 .3rem;
    color: #fff;
    font-size: clamp(1.8rem, 5vw, 2.7rem);
    font-weight: 700;
}
#intro p {
    margin: 0;
    color: #e2f3ec !important;
    font-size: 1rem;
    line-height: 1.75;
}
#demo-controls, #upload-image, #prediction, #choose-model, #sample-images { direction: rtl; }
#prediction { min-height: 13rem; }
#predict-button {
    min-height: 44px;
    font-weight: 700;
    background: #08664d !important;
    color: white !important;
    border-color: #08664d !important;
}
#predict-button:hover { background: #07513e !important; }
"""


def build_app():
    loaded = {
        name: load_checkpoint(name)
        for name in MODELS
        if (ARTIFACTS / "models" / f"{name}.pt").is_file()
    }
    if not loaded:
        raise FileNotFoundError("Train a TrashNet model before opening the demo. See Run Training.cmd.")
    selected = max(loaded, key=lambda name: loaded[name][1]["val_macro_f1"])
    models = {name: model for name, (model, _) in loaded.items()}
    example_paths = [ARTIFACTS / "examples" / f"{label}.jpg" for label in CLASSES]
    examples = [[str(path)] for path in example_paths if path.is_file()]

    @torch.inference_mode()
    def classify(image, selected_model):
        if image is None:
            raise gr.Error("اختار صورة الأول.")
        model = models[selected_model]
        pixels = NORMALIZE(prepare_image(image)).unsqueeze(0)
        scores = model(pixels).softmax(dim=1)[0].tolist()
        return dict(zip(CLASS_NAMES_AR, scores))

    with gr.Blocks(title="تصنيف المخلفات بالصور", analytics_enabled=False, delete_cache=(900, 3600)) as app:
        gr.HTML(
            '<div id="intro" lang="ar" dir="rtl">'
            '<h1>صنّف قطعة مخلفات</h1>'
            '<p>ارفع صورة واضحة لقطعة واحدة، أو جرّب صورة من الداتا.</p>'
            '</div>',
            padding=False,
        )
        with gr.Row(elem_id="demo-controls"):
            with gr.Column(scale=3, min_width=300):
                image = gr.Image(
                    label="الصورة", type="pil", image_mode="RGB",
                    sources=["upload"], height=330, elem_id="upload-image",
                )
            with gr.Column(scale=2, min_width=260):
                model = gr.Dropdown(
                    choices=[(MODELS[name], name) for name in models],
                    value=selected, label="الموديل", interactive=True, elem_id="choose-model",
                )
                submit = gr.Button("صنّف الصورة", variant="primary", elem_id="predict-button")
                prediction = gr.Label(label="أعلى ترجيحات الموديل", num_top_classes=3, elem_id="prediction")

        submit.click(classify, inputs=[image, model], outputs=prediction, api_name="classify")
        image.change(lambda: None, outputs=prediction, queue=False, api_visibility="private")
        model.change(lambda: None, outputs=prediction, queue=False, api_visibility="private")
        if examples:
            with gr.Group(elem_id="sample-images"):
                gr.Examples(examples, inputs=image, label="جرّب صورة من الداتا", cache_examples=False)
    return app


def launch(port=None, in_browser=True):
    torch.set_num_threads(4)
    theme = gr.themes.Soft(
        primary_hue="emerald", neutral_hue="slate",
        font=["Tahoma", "Segoe UI", "sans-serif"],
        font_mono=["Tahoma", "Segoe UI", "monospace"],
    )
    build_app().launch(
        server_name="127.0.0.1", server_port=port, inbrowser=in_browser,
        share=False, theme=theme, css=CSS, max_file_size="10mb", footer_links=[],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open the local TrashNet classification demo.")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    launch(port=args.port, in_browser=not args.no_browser)

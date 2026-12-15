from pathlib import Path
import joblib
import pandas as pd
import gradio as gr

MODEL_DIR = Path(__file__).parent / "models"
CACHE = {}

def load_model(species, variant):
    key = f"{species.lower()}_{variant}"
    if key not in CACHE:
        CACHE[key] = joblib.load(MODEL_DIR / f"{key}.joblib")
    return CACHE[key]

def estimate(species, variant, heart_girth, rump_height, withers_height):
    try:
        if heart_girth is None or float(heart_girth) <= 0:
            raise ValueError("Enter a positive heart-girth measurement in centimetres.")
        row = {
            "Heart_Girth_cm_model": float(heart_girth),
            "Height_Rump_cm_model": None if rump_height is None else float(rump_height),
            "Height_Withers_cm_model": None if withers_height is None else float(withers_height)
        }
        if variant == "multi_morphometric":
            if row["Height_Rump_cm_model"] is None or row["Height_Withers_cm_model"] is None:
                raise ValueError("The multi-morphometric model requires heart girth, rump height and withers height.")
            for label, value in [("Heart girth",row["Heart_Girth_cm_model"]),
                                 ("Rump height",row["Height_Rump_cm_model"]),
                                 ("Withers height",row["Height_Withers_cm_model"])]:
                if not 35 <= value <= 150:
                    raise ValueError(f"{label} must be between 35 and 150 cm. Check the measurement.")
        elif not 35 <= row["Heart_Girth_cm_model"] <= 150:
            raise ValueError("Heart girth must be between 35 and 150 cm. Check the measurement.")
        bundle = load_model(species, variant)
        X = pd.DataFrame([{f: row[f] for f in bundle["features"]}])
        pred = float(bundle["pipeline"].predict(X)[0])
        pred = max(0.0, pred)
        return f"## Estimated body weight: {pred:.1f} kg\n\nSpecies: **{species}**  \nModel: **{bundle['model_name']}**  \nModel version: **{bundle['version']}**  \nPrediction is an estimate, not a measured weight. Confirm important animal-management decisions using a calibrated scale."
    except Exception as exc:
        return f"**Input or prediction error:** {exc}"

with gr.Blocks(title="Mali Small Ruminant Body Weight Estimator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Mali Small Ruminant Body Weight Estimator")
    gr.Markdown("Estimate live body weight from field morphometric measurements. Models are species-specific and were trained on the Mali phenotypic characterization dataset.")
    with gr.Row():
        species = gr.Radio(["Goat","Sheep"], value="Goat", label="Species")
        variant = gr.Radio(
            choices=[("Published equation benchmark","published_baseline"),("ML: heart girth only","heart_girth"),("ML: three morphometric measurements","multi_morphometric")],
            value="published_baseline", label="Model configuration")
    with gr.Row():
        hg = gr.Number(label="Heart girth (cm)", value=66, precision=1)
        rh = gr.Number(label="Height at rump (cm)", value=None, precision=1)
        wh = gr.Number(label="Height at withers (cm)", value=None, precision=1)
    predict = gr.Button("Estimate body weight", variant="primary")
    output = gr.Markdown()
    predict.click(estimate, inputs=[species,variant,hg,rh,wh], outputs=output)
    gr.Markdown("---\n**Scientific note:** The current release uses a grouped train/test holdout by farmer where farmer identifiers are available. It has not undergone independent external validation. Model performance is reported in the accompanying technical report.")
demo.launch()

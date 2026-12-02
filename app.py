"""FastAPI backend for the Cardiovascular Disease Risk Prediction web application."""

from __future__ import annotations

import html
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import sklearn._loss._loss as _sklearn_loss
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hist_gb_cardio_model_cleaned.pkl"
STATIC_DIR = BASE_DIR / "static"

MODEL_COLUMNS = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "age_years",
    "bmi",
    "pulse_pressure",
]


def load_cardio_model(model_path: Path):
    """Load the pre-trained HistGradientBoostingClassifier with cross-version compatibility."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")

    # Models pickled with older scikit-learn releases may reference top-level `_loss`.
    if "_loss" not in sys.modules:
        sys.modules["_loss"] = _sklearn_loss

    return joblib.load(model_path)


model_store: dict[str, object] = {}
history_state: dict[str, object] = {"counter": 0, "records": []}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the scikit-learn model once at startup."""
    model_store["model"] = load_cardio_model(MODEL_PATH)
    yield
    model_store.clear()


app = FastAPI(
    title="CardioRisk — Cardiovascular Risk Assessment Portal",
    description="Academic ML clinical screening prototype powered by HistGradientBoostingClassifier.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PatientInput(BaseModel):
    """Validated clinical input payload matching the user-facing form fields."""

    patient_name: str | None = Field(
        default=None, max_length=80, description="Optional patient name or case ID"
    )
    age_years: float = Field(..., ge=18.0, le=100.0, description="Patient age in years (18–100)")
    gender: Literal[1, 2] = Field(..., description="1 = Female, 2 = Male")
    height: int = Field(..., ge=130, le=220, description="Height in cm (130–220)")
    weight: float = Field(..., ge=35.0, le=200.0, description="Weight in kg (35–200)")
    ap_hi: int = Field(..., ge=60, le=250, description="Systolic BP in mmHg (60–250)")
    ap_lo: int = Field(..., ge=40, le=180, description="Diastolic BP in mmHg (40–180)")
    cholesterol: Literal[1, 2, 3] = Field(
        ..., description="1 = Normal, 2 = Above Normal, 3 = Well Above Normal"
    )
    gluc: Literal[1, 2, 3] = Field(
        ..., description="1 = Normal, 2 = Above Normal, 3 = Well Above Normal"
    )
    smoke: Literal[0, 1] = Field(..., description="0 = No, 1 = Yes")
    alco: Literal[0, 1] = Field(..., description="0 = No, 1 = Yes")
    active: Literal[0, 1] = Field(..., description="0 = No, 1 = Yes")

    @model_validator(mode="after")
    def validate_blood_pressure(self) -> "PatientInput":
        """Ensure systolic blood pressure strictly exceeds diastolic blood pressure."""
        if self.ap_hi <= self.ap_lo:
            raise ValueError(
                f"Systolic BP ({self.ap_hi} mmHg) must be strictly greater than Diastolic BP ({self.ap_lo} mmHg)."
            )
        return self


class ContributingFactor(BaseModel):
    """Structured explanation item for a clinical risk or protective factor."""

    label: str
    detail: str
    severity: Literal["high", "moderate", "positive"]
    category: str


class PredictionResponse(BaseModel):
    """Risk probability, tier classification, engineered features, and factor breakdown."""

    patient_label: str
    probability: float
    probability_percent: float
    risk_level: Literal["Low Risk", "Moderate Risk", "High Risk"]
    predicted_class: int
    computed_features: dict[str, float | int]
    contributing_factors: list[ContributingFactor]


def build_feature_dataframe(data: PatientInput) -> pd.DataFrame:
    """Construct the exact 14-column DataFrame expected by HistGradientBoostingClassifier."""
    age_years = round(float(data.age_years), 1)
    age_days = int(round(age_years * 365.25))
    bmi = float(data.weight) / ((float(data.height) / 100.0) ** 2)
    pulse_pressure = int(data.ap_hi - data.ap_lo)

    row = {
        "age": age_days,
        "gender": int(data.gender),
        "height": int(data.height),
        "weight": float(data.weight),
        "ap_hi": int(data.ap_hi),
        "ap_lo": int(data.ap_lo),
        "cholesterol": int(data.cholesterol),
        "gluc": int(data.gluc),
        "smoke": int(data.smoke),
        "alco": int(data.alco),
        "active": int(data.active),
        "age_years": age_years,
        "bmi": bmi,
        "pulse_pressure": pulse_pressure,
    }
    return pd.DataFrame([row], columns=MODEL_COLUMNS)


def analyze_contributing_factors(
    data: PatientInput, bmi: float, pulse_pressure: int, age_years: float
) -> list[ContributingFactor]:
    """Identify clinical risk contributors and protective indicators for UI display."""
    factors: list[ContributingFactor] = []

    if data.ap_hi >= 140 or data.ap_lo >= 90:
        factors.append(
            ContributingFactor(
                label="Hypertensive Blood Pressure",
                detail=f"{data.ap_hi}/{data.ap_lo} mmHg exceeds the 140/90 mmHg clinical threshold.",
                severity="high",
                category="Vitals",
            )
        )
    elif data.ap_hi >= 130 or data.ap_lo >= 80:
        factors.append(
            ContributingFactor(
                label="Elevated Blood Pressure",
                detail=f"{data.ap_hi}/{data.ap_lo} mmHg sits above optimal (<120/80 mmHg) range.",
                severity="moderate",
                category="Vitals",
            )
        )
    else:
        factors.append(
            ContributingFactor(
                label="Normal Blood Pressure",
                detail=f"{data.ap_hi}/{data.ap_lo} mmHg is within healthy clinical limits.",
                severity="positive",
                category="Vitals",
            )
        )

    if pulse_pressure >= 60:
        factors.append(
            ContributingFactor(
                label="Widened Pulse Pressure",
                detail=f"{pulse_pressure} mmHg (>= 60 mmHg) can indicate increased arterial stiffness.",
                severity="moderate",
                category="Vitals",
            )
        )

    if bmi >= 30.0:
        factors.append(
            ContributingFactor(
                label="Obesity-Range BMI",
                detail=f"BMI of {bmi:.1f} kg/m² (>= 30.0) substantially increases cardiovascular workload.",
                severity="high",
                category="Body Metrics",
            )
        )
    elif bmi >= 25.0:
        factors.append(
            ContributingFactor(
                label="Overweight BMI",
                detail=f"BMI of {bmi:.1f} kg/m² (25.0–29.9) is an actionable metabolic risk factor.",
                severity="moderate",
                category="Body Metrics",
            )
        )
    elif bmi < 18.5:
        factors.append(
            ContributingFactor(
                label="Underweight BMI",
                detail=f"BMI of {bmi:.1f} kg/m² is below the 18.5–24.9 healthy reference range.",
                severity="moderate",
                category="Body Metrics",
            )
        )
    else:
        factors.append(
            ContributingFactor(
                label="Healthy BMI Range",
                detail=f"BMI of {bmi:.1f} kg/m² lies within the optimal 18.5–24.9 range.",
                severity="positive",
                category="Body Metrics",
            )
        )

    if data.cholesterol == 3:
        factors.append(
            ContributingFactor(
                label="Well Above Normal Cholesterol",
                detail="Markedly elevated lipid profile promotes arterial plaque buildup.",
                severity="high",
                category="Lab Levels",
            )
        )
    elif data.cholesterol == 2:
        factors.append(
            ContributingFactor(
                label="Above Normal Cholesterol",
                detail="Borderline-high cholesterol contributes to long-term vascular risk.",
                severity="moderate",
                category="Lab Levels",
            )
        )

    if data.gluc == 3:
        factors.append(
            ContributingFactor(
                label="Well Above Normal Glucose",
                detail="Significantly elevated blood glucose is strongly linked to vascular stress.",
                severity="high",
                category="Lab Levels",
            )
        )
    elif data.gluc == 2:
        factors.append(
            ContributingFactor(
                label="Above Normal Glucose",
                detail="Elevated fasting/serum glucose adds moderate cardiometabolic strain.",
                severity="moderate",
                category="Lab Levels",
            )
        )

    if age_years >= 55.0:
        factors.append(
            ContributingFactor(
                label="Age-Related Risk",
                detail=f"Age {age_years:.0f} yrs (>= 55) is associated with higher baseline CVD incidence.",
                severity="moderate",
                category="Demographics",
            )
        )

    if data.smoke == 1:
        factors.append(
            ContributingFactor(
                label="Active Smoking",
                detail="Tobacco exposure accelerates endothelial damage and thrombosis risk.",
                severity="high",
                category="Lifestyle",
            )
        )

    if data.alco == 1:
        factors.append(
            ContributingFactor(
                label="Alcohol Consumption",
                detail="Regular alcohol intake can raise blood pressure and triglyceride levels.",
                severity="moderate",
                category="Lifestyle",
            )
        )

    if data.active == 0:
        factors.append(
            ContributingFactor(
                label="Physical Inactivity",
                detail="Sedentary lifestyle reduces cardiovascular conditioning and insulin sensitivity.",
                severity="moderate",
                category="Lifestyle",
            )
        )
    else:
        factors.append(
            ContributingFactor(
                label="Physically Active",
                detail="Regular physical activity supports blood pressure and lipid regulation.",
                severity="positive",
                category="Lifestyle",
            )
        )

    return factors


def classify_risk(probability_percent: float) -> Literal["Low Risk", "Moderate Risk", "High Risk"]:
    """Map predicted percentage probability into the three requested risk tiers."""
    if probability_percent < 40.0:
        return "Low Risk"
    if probability_percent <= 65.0:
        return "Moderate Risk"
    return "High Risk"


@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the single-page clinical web interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
async def health_check():
    """Verify server and model readiness."""
    model = model_store.get("model")
    return {
        "status": "ok" if model is not None else "unavailable",
        "model_loaded": model is not None,
        "expected_features": MODEL_COLUMNS,
    }


def resolve_patient_label(patient_name: str | None, increment_if_blank: bool = True) -> str:
    """Use trimmed patient name/case ID if provided, otherwise assign sequential Patient #N."""
    cleaned = (patient_name or "").strip()
    if cleaned:
        return cleaned
    if increment_if_blank:
        history_state["counter"] = int(history_state["counter"]) + 1
        return f"Patient #{history_state['counter']}"
    return "Patient"


def run_prediction(payload: PatientInput, patient_label: str) -> PredictionResponse:
    """Validate model availability, run inference, and build structured risk output."""
    model = model_store.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not loaded.")

    features_df = build_feature_dataframe(payload)
    proba = float(model.predict_proba(features_df)[0][1])
    probability_percent = round(proba * 100.0, 1)
    risk_level = classify_risk(probability_percent)

    bmi_val = round(float(features_df.loc[0, "bmi"]), 6)
    pulse_pressure_val = int(features_df.loc[0, "pulse_pressure"])
    age_days_val = int(features_df.loc[0, "age"])
    age_years_val = float(features_df.loc[0, "age_years"])

    factors = analyze_contributing_factors(
        payload, bmi=bmi_val, pulse_pressure=pulse_pressure_val, age_years=age_years_val
    )

    return PredictionResponse(
        patient_label=patient_label,
        probability=round(proba, 4),
        probability_percent=probability_percent,
        risk_level=risk_level,
        predicted_class=1 if proba >= 0.5 else 0,
        computed_features={
            "age_days": age_days_val,
            "age_years": age_years_val,
            "bmi": bmi_val,
            "pulse_pressure": pulse_pressure_val,
        },
        contributing_factors=factors,
    )


def render_patient_report_html(payload: PatientInput, result: PredictionResponse) -> str:
    """Render a standalone, print-ready HTML clinical summary report."""
    pct = max(0.0, min(100.0, result.probability_percent))
    bmi = float(result.computed_features["bmi"])
    pulse = int(result.computed_features["pulse_pressure"])
    age_days = int(result.computed_features["age_days"])

    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25.0:
        bmi_cat = "Normal"
    elif bmi < 30.0:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese"

    lab_map = {1: "1 — Normal", 2: "2 — Above Normal", 3: "3 — Well Above Normal"}

    tier_accent, tier_bg, tier_border = "#059669", "#ECFDF5", "#A7F3D0"
    if result.risk_level == "Moderate Risk":
        tier_accent, tier_bg, tier_border = "#D97706", "#FFFBEB", "#FDE68A"
    elif result.risk_level == "High Risk":
        tier_accent, tier_bg, tier_border = "#E11D48", "#FFF1F2", "#FECDD3"

    severity_order = {"high": 0, "moderate": 1, "positive": 2}
    sorted_factors = sorted(result.contributing_factors, key=lambda f: severity_order[f.severity])

    factor_blocks = []
    for f in sorted_factors:
        if f.severity == "high":
            tag, tag_color, tag_bg, row_border = "High Impact", "#9F1239", "#FFE4E6", "#FECDD3"
        elif f.severity == "moderate":
            tag, tag_color, tag_bg, row_border = "Watch", "#92400E", "#FEF3C7", "#FDE68A"
        else:
            tag, tag_color, tag_bg, row_border = "Optimal", "#065F46", "#D1FAE5", "#A7F3D0"

        factor_blocks.append(
            f"""
            <div style="border: 1px solid {row_border}; border-radius: 10px; padding: 10px 12px; margin-bottom: 8px; page-break-inside: avoid;">
              <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px;">
                <strong style="font-size: 13px; color: #0F172A;">{html.escape(f.label)}</strong>
                <span style="font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: {tag_color}; background: {tag_bg}; padding: 2px 8px; border-radius: 999px;">{tag}</span>
              </div>
              <p style="margin: 4px 0 0 0; font-size: 12px; color: #475569; line-height: 1.45;">{html.escape(f.detail)}</p>
            </div>
            """
        )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sex_label = "Female" if payload.gender == 1 else "Male"
    pulse_note = "(Wide)" if pulse >= 60 else "(Normal)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CardioRisk — Patient Report</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 28px 16px; background: #F1F5F9; font-family: Inter, system-ui, -apple-system, sans-serif; color: #0F172A; }}
    .toolbar {{ max-width: 780px; margin: 0 auto 14px auto; display: flex; justify-content: flex-end; }}
    .print-btn {{ background: #0F172A; color: #FFFFFF; border: none; border-radius: 8px; padding: 9px 16px; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
    .print-btn:hover {{ background: #1E293B; }}
    .sheet {{ max-width: 780px; margin: 0 auto; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 28px 32px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06); }}
    @media print {{
      @page {{ margin: 14mm; }}
      body {{ background: #FFFFFF; padding: 0; }}
      .toolbar {{ display: none; }}
      .sheet {{ border: none; box-shadow: none; padding: 0; max-width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="toolbar">
    <button class="print-btn" onclick="window.print()">Print / Save as PDF</button>
  </div>
  <div class="sheet">
    <div style="display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0F172A; padding-bottom: 14px; margin-bottom: 18px;">
      <div>
        <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #0D9488;">CardioRisk · Cardiovascular Risk Assessment Portal</div>
        <h1 style="margin: 4px 0 2px 0; font-size: 22px; font-weight: 800; color: #0F172A;">Patient Cardiovascular Risk Report</h1>
        <div style="font-size: 12.5px; font-weight: 700; color: #0F172A; margin-top: 2px;">Case: {html.escape(result.patient_label)}</div>
        <div style="font-size: 12px; color: #64748B;">Generated: {html.escape(generated_at)}</div>
      </div>
      <div style="text-align: right; font-size: 11px; color: #475569;">
        <div style="font-weight: 700; color: #0F172A;">HistGradientBoostingClassifier</div>
        <div>Validation ROC-AUC: 0.80</div>
      </div>
    </div>

    <div style="background: {tier_bg}; border: 1px solid {tier_border}; border-radius: 12px; padding: 16px 18px; margin-bottom: 18px;">
      <div style="display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px;">
        <div>
          <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #475569;">Predicted CVD Risk Probability</div>
          <div style="font-size: 34px; font-weight: 800; color: #0F172A; line-height: 1.1; margin-top: 2px;">{pct:.1f}%</div>
        </div>
        <span style="display: inline-block; font-size: 13px; font-weight: 700; color: #FFFFFF; background: {tier_accent}; padding: 6px 14px; border-radius: 999px;">
          {html.escape(result.risk_level)}
        </span>
      </div>
      <div style="width: 100%; height: 10px; background: #E2E8F0; border-radius: 999px; overflow: hidden;">
        <div style="width: {pct:.1f}%; height: 100%; background: {tier_accent};"></div>
      </div>
      <div style="display: flex; justify-content: space-between; font-size: 10px; color: #64748B; margin-top: 4px;">
        <span>0% (Low &lt;40%)</span>
        <span>40%–65% (Moderate)</span>
        <span>&gt;65% (High)</span>
      </div>
    </div>

    <h2 style="font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #475569; margin: 0 0 8px 0;">Patient Vitals &amp; Calculated Metrics</h2>
    <table style="width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 18px;">
      <tbody>
        <tr>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600; width: 25%;">Age</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; width: 25%;">{payload.age_years:.1f} yrs ({age_days:,} days)</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600; width: 25%;">Biological Sex</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; width: 25%;">{sex_label}</td>
        </tr>
        <tr>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Height / Weight</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">{payload.height} cm / {payload.weight} kg</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Calculated BMI</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;"><strong>{bmi:.1f} kg/m²</strong> ({bmi_cat})</td>
        </tr>
        <tr>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Blood Pressure</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;"><strong>{payload.ap_hi} / {payload.ap_lo} mmHg</strong></td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Pulse Pressure</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">{pulse} mmHg {pulse_note}</td>
        </tr>
        <tr>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Cholesterol</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">{html.escape(lab_map[payload.cholesterol])}</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Blood Glucose</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">{html.escape(lab_map[payload.gluc])}</td>
        </tr>
        <tr>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Smoking / Alcohol</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">Smoke: {"Yes" if payload.smoke else "No"} · Alcohol: {"Yes" if payload.alco else "No"}</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0; background: #F8FAFC; font-weight: 600;">Physically Active</td>
          <td style="padding: 8px 10px; border: 1px solid #E2E8F0;">{"Yes (Active)" if payload.active else "No (Sedentary)"}</td>
        </tr>
      </tbody>
    </table>

    <h2 style="font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #475569; margin: 0 0 8px 0;">Flagged Risk Factors &amp; Clinical Indicators</h2>
    <div>{"".join(factor_blocks)}</div>

    <div style="margin-top: 18px; padding-top: 12px; border-top: 1px solid #CBD5E1; font-size: 11px; color: #64748B;">
      <strong>Disclaimer:</strong> Academic ML screening prototype (HistGradientBoostingClassifier · ROC-AUC: 0.80). Intended for educational demonstration only and not a substitute for professional medical diagnosis.
    </div>
  </div>
</body>
</html>"""


@app.post("/predict", response_model=PredictionResponse)
async def predict_risk(payload: PatientInput):
    """Run cardiovascular risk probability inference and record case in Admin history."""
    patient_label = resolve_patient_label(payload.patient_name, increment_if_blank=True)
    result = run_prediction(payload, patient_label=patient_label)

    records: list[dict] = history_state["records"]  # type: ignore[assignment]
    records.append(
        {
            "id": len(records) + 1,
            "patient_label": patient_label,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "age_years": float(result.computed_features["age_years"]),
            "gender": "Female" if payload.gender == 1 else "Male",
            "bp": f"{payload.ap_hi}/{payload.ap_lo}",
            "ap_hi": payload.ap_hi,
            "ap_lo": payload.ap_lo,
            "bmi": round(float(result.computed_features["bmi"]), 1),
            "pulse_pressure": int(result.computed_features["pulse_pressure"]),
            "cholesterol": payload.cholesterol,
            "gluc": payload.gluc,
            "smoke": payload.smoke,
            "alco": payload.alco,
            "active": payload.active,
            "probability_percent": result.probability_percent,
            "risk_level": result.risk_level,
            "flagged_count": sum(1 for f in result.contributing_factors if f.severity != "positive"),
        }
    )
    return result


@app.get("/history")
async def get_assessment_history():
    """Return all recorded assessments (most recent first) for the Admin history table."""
    records: list[dict] = history_state["records"]  # type: ignore[assignment]
    return {"records": list(reversed(records))}


@app.delete("/history")
async def clear_assessment_history():
    """Clear the Admin session assessment history and reset sequential counter."""
    history_state["counter"] = 0
    history_state["records"] = []
    return {"status": "cleared"}


@app.get("/report")
async def download_patient_report(
    patient_name: str | None = Query(default=None),
    age_years: float = Query(...),
    gender: int = Query(...),
    height: int = Query(...),
    weight: float = Query(...),
    ap_hi: int = Query(...),
    ap_lo: int = Query(...),
    cholesterol: int = Query(...),
    gluc: int = Query(...),
    smoke: int = Query(...),
    alco: int = Query(...),
    active: int = Query(...),
):
    """Generate and serve a downloadable, print-ready HTML patient summary report."""
    try:
        payload = PatientInput(
            patient_name=patient_name,
            age_years=age_years,
            gender=gender,
            height=height,
            weight=weight,
            ap_hi=ap_hi,
            ap_lo=ap_lo,
            cholesterol=cholesterol,
            gluc=gluc,
            smoke=smoke,
            alco=alco,
            active=active,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    patient_label = resolve_patient_label(payload.patient_name, increment_if_blank=False)
    result = run_prediction(payload, patient_label=patient_label)
    report_html = render_patient_report_html(payload, result)
    filename = f"CardioRisk_Patient_Report_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.html"
    return Response(
        content=report_html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

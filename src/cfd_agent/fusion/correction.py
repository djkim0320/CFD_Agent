"""Additive multi-fidelity correction model with Gaussian-process discrepancy regression."""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import log10, radians
from typing import Callable, Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

from cfd_agent.domain import (
    AerodynamicCoefficientUncertainty,
    AerodynamicCoefficients,
    AnalysisRequest,
    CorrectedPolarCurve,
    CorrectedPolarPoint,
    HFAnchorResult,
    PolarCurve,
    WorkflowPlan,
)
from cfd_agent.fusion.models import (
    CCFTrackingConfig,
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    DiscrepancyCoefficients,
    HighFidelityTrainingPoint,
)


MODEL_CONFIG = ConfigDict(extra="forbid")
CORRECTION_TARGETS = ("cl", "cd", "cm")
CorrectionTarget = Literal["cl", "cd", "cm"]


class CorrectionModelConfig(BaseModel):
    """Configuration for the initial GP discrepancy models."""

    model_config = MODEL_CONFIG

    gp_alpha: NonNegativeFloat = 1e-8
    anchor_pairing_tolerance_deg: PositiveFloat = 0.25
    kernel_scale: PositiveFloat = 1.0
    kernel_length_scale: PositiveFloat = 1.0
    kernel_noise_level: PositiveFloat = 1e-6
    scale_features: bool = True
    random_state: NonNegativeInt = 0
    ccf_tracking: CCFTrackingConfig = Field(default_factory=CCFTrackingConfig)


class DiscrepancyRegressor(ABC):
    """Narrow interface so the GP backend can be replaced later."""

    @abstractmethod
    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        """Fit the discrepancy model on a feature matrix and target vector."""

    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict discrepancy means for a feature matrix."""

    @abstractmethod
    def predict_std(self, features: np.ndarray) -> np.ndarray:
        """Predict discrepancy standard deviations for a feature matrix."""

    @abstractmethod
    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable model metadata."""


class GaussianProcessDiscrepancyRegressor(DiscrepancyRegressor):
    """Gaussian-process regressor used for one aerodynamic coefficient discrepancy."""

    def __init__(
        self,
        *,
        target_name: CorrectionTarget,
        feature_names: Sequence[str],
        config: CorrectionModelConfig | None = None,
    ) -> None:
        self._target_name = target_name
        self._feature_names = list(feature_names)
        self._config = config or CorrectionModelConfig()
        self._feature_scaler = StandardScaler() if self._config.scale_features else None
        self._target_mean = 0.0
        self._target_scale = 1.0
        self._training_sample_count = 0
        self._kernel = self._build_kernel(feature_count=len(self._feature_names))
        self._model = GaussianProcessRegressor(
            kernel=self._kernel,
            alpha=self._config.gp_alpha,
            normalize_y=False,
            optimizer=None,
            random_state=int(self._config.random_state),
        )

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        """Fit the GP regressor on discrepancy targets."""
        x_train = np.asarray(features, dtype=float)
        y_train = np.asarray(targets, dtype=float).reshape(-1)

        if x_train.ndim != 2:
            msg = "features must be a 2D array"
            raise ValueError(msg)
        if y_train.ndim != 1:
            msg = "targets must be a 1D array"
            raise ValueError(msg)
        if len(x_train) != len(y_train):
            msg = "features and targets must contain the same number of rows"
            raise ValueError(msg)
        if len(y_train) == 0:
            msg = "at least one training sample is required"
            raise ValueError(msg)

        transformed_features = self._transform_fit_features(x_train)
        self._target_mean = float(np.mean(y_train))
        target_std = float(np.std(y_train))
        self._target_scale = target_std if target_std > 1e-12 else 1.0
        transformed_targets = (y_train - self._target_mean) / self._target_scale

        self._model.fit(transformed_features, transformed_targets)
        self._training_sample_count = int(len(y_train))

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict discrepancy means."""
        self._ensure_fitted()
        transformed_features = self._transform_predict_features(features)
        prediction = self._model.predict(transformed_features, return_std=False)
        return prediction * self._target_scale + self._target_mean

    def predict_std(self, features: np.ndarray) -> np.ndarray:
        """Predict discrepancy standard deviations."""
        self._ensure_fitted()
        transformed_features = self._transform_predict_features(features)
        _, std = self._model.predict(transformed_features, return_std=True)
        return std * self._target_scale

    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-safe metadata about the fitted GP model."""
        kernel_text = str(self._model.kernel_)
        return {
            "regressor": "gaussian_process",
            "target_name": self._target_name,
            "feature_names": list(self._feature_names),
            "training_sample_count": self._training_sample_count,
            "kernel": kernel_text,
            "target_mean": self._target_mean,
            "target_scale": self._target_scale,
            "scale_features": self._config.scale_features,
        }

    def _transform_fit_features(self, features: np.ndarray) -> np.ndarray:
        """Fit feature scaling if configured and return transformed features."""
        if self._feature_scaler is None:
            return features
        return self._feature_scaler.fit_transform(features)

    def _transform_predict_features(self, features: np.ndarray) -> np.ndarray:
        """Transform prediction features using the stored scaling state."""
        x_value = np.asarray(features, dtype=float)
        if x_value.ndim != 2:
            msg = "features must be a 2D array"
            raise ValueError(msg)
        if self._feature_scaler is None:
            return x_value
        return self._feature_scaler.transform(x_value)

    def _ensure_fitted(self) -> None:
        """Raise when predictions are attempted before fitting."""
        if self._training_sample_count == 0:
            msg = "discrepancy model must be fit before prediction"
            raise RuntimeError(msg)

    def _build_kernel(self, *, feature_count: int) -> ConstantKernel:
        """Build a deterministic kernel that stays lightweight for the MVP."""
        return ConstantKernel(
            constant_value=self._config.kernel_scale,
            constant_value_bounds="fixed",
        ) * RBF(
            length_scale=np.full(feature_count, self._config.kernel_length_scale, dtype=float),
            length_scale_bounds="fixed",
        ) + WhiteKernel(
            noise_level=self._config.kernel_noise_level,
            noise_level_bounds="fixed",
        )


class CorrectionFeatureBuilder:
    """Build explicit numeric features for additive discrepancy modeling."""

    _shared_feature_names = [
        "geometry_kind_code",
        "chord_m",
        "reference_span_m",
        "reference_area_m2",
        "max_thickness_ratio",
        "max_camber_ratio",
        "aoa_deg",
        "aoa_rad",
        "aoa_abs_deg",
        "aoa_deg_sq",
        "mach",
        "mach_sq",
        "reynolds",
        "reynolds_log10",
        "sideslip_deg",
        "ncrit",
    ]

    def feature_names(self, target_name: CorrectionTarget) -> list[str]:
        """Return the ordered feature names for one target model."""
        return [*self._shared_feature_names, f"lf_baseline_{target_name}"]

    def build_matrix(
        self,
        points: Sequence[CorrectionPredictionPoint],
        *,
        target_name: CorrectionTarget,
    ) -> np.ndarray:
        """Build a 2D feature matrix for the requested target."""
        return np.asarray(
            [self._build_row(point, target_name=target_name) for point in points],
            dtype=float,
        )

    @staticmethod
    def _build_row(
        point: CorrectionPredictionPoint,
        *,
        target_name: CorrectionTarget,
    ) -> list[float]:
        """Build one numeric feature row."""
        geometry = point.geometry
        condition = point.condition
        aoa_deg = float(condition.aoa_deg)
        mach = float(condition.mach)
        reynolds = float(condition.reynolds)
        return [
            0.0 if geometry.geometry_kind.value == "airfoil_2d" else 1.0,
            float(geometry.chord_m),
            float(geometry.reference_span_m),
            float(geometry.reference_area_m2),
            float(geometry.max_thickness_ratio or 0.0),
            float(geometry.max_camber_ratio or 0.0),
            aoa_deg,
            radians(aoa_deg),
            abs(aoa_deg),
            aoa_deg * aoa_deg,
            mach,
            mach * mach,
            reynolds,
            log10(max(reynolds, 1.0)),
            float(condition.sideslip_deg),
            float(condition.ncrit),
            float(getattr(point.low_fidelity_coefficients, target_name)),
        ]


class AdditiveDiscrepancyCorrectionModel:
    """Fit per-coefficient additive discrepancy models and predict corrected polars."""

    model_name = "additive_gp_discrepancy_v1"

    def __init__(
        self,
        *,
        config: CorrectionModelConfig | None = None,
        feature_builder: CorrectionFeatureBuilder | None = None,
        regressor_factory: Callable[
            [CorrectionTarget, Sequence[str], CorrectionModelConfig],
            DiscrepancyRegressor,
        ]
        | None = None,
    ) -> None:
        self._config = config or CorrectionModelConfig()
        self._feature_builder = feature_builder or CorrectionFeatureBuilder()
        self._regressor_factory = regressor_factory or self._default_regressor_factory
        self._models: dict[CorrectionTarget, DiscrepancyRegressor] = {}
        self._training_anchor_count = 0

    @property
    def training_anchor_count(self) -> int:
        """Return the number of anchor samples used during fitting."""
        return self._training_anchor_count

    def fit(self, training_points: Sequence[CorrectionTrainingPoint]) -> "AdditiveDiscrepancyCorrectionModel":
        """Fit separate discrepancy models for CL, CD, and CM."""
        ordered_points = list(training_points)
        if not ordered_points:
            msg = "at least one paired LF/HF anchor sample is required"
            raise ValueError(msg)

        models: dict[CorrectionTarget, DiscrepancyRegressor] = {}
        for target_name in CORRECTION_TARGETS:
            features = self._feature_builder.build_matrix(
                ordered_points,
                target_name=target_name,
            )
            targets = np.asarray(
                [
                    float(getattr(point.high_fidelity_coefficients, target_name))
                    - float(getattr(point.low_fidelity_coefficients, target_name))
                    for point in ordered_points
                ],
                dtype=float,
            )
            regressor = self._regressor_factory(
                target_name,
                self._feature_builder.feature_names(target_name),
                self._config,
            )
            regressor.fit(features, targets)
            models[target_name] = regressor

        self._models = models
        self._training_anchor_count = len(ordered_points)
        return self

    def predict(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict corrected CL, CD, and CM across a batch of LF points."""
        ordered_points = list(prediction_points)
        self._ensure_fitted()
        if not ordered_points:
            return []

        discrepancy_predictions = self.predict_discrepancy(ordered_points)

        corrected_coefficients: list[AerodynamicCoefficients] = []
        for index, point in enumerate(ordered_points):
            corrected_coefficients.append(
                AerodynamicCoefficients(
                    cl=point.low_fidelity_coefficients.cl + discrepancy_predictions[index].cl,
                    cd=max(
                        0.0,
                        point.low_fidelity_coefficients.cd + discrepancy_predictions[index].cd,
                    ),
                    cm=point.low_fidelity_coefficients.cm + discrepancy_predictions[index].cm,
                )
            )
        return corrected_coefficients

    def predict_discrepancy(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict additive discrepancy means relative to the LF baseline."""
        ordered_points = list(prediction_points)
        self._ensure_fitted()
        if not ordered_points:
            return []

        discrepancy_predictions = {
            target_name: self._models[target_name].predict(
                self._feature_builder.build_matrix(
                    ordered_points,
                    target_name=target_name,
                )
            )
            for target_name in CORRECTION_TARGETS
        }
        return [
            DiscrepancyCoefficients(
                cl=float(discrepancy_predictions["cl"][index]),
                cd=float(discrepancy_predictions["cd"][index]),
                cm=float(discrepancy_predictions["cm"][index]),
            )
            for index in range(len(ordered_points))
        ]

    def predict_std(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict per-coefficient uncertainty across a batch of LF points."""
        ordered_points = list(prediction_points)
        self._ensure_fitted()
        if not ordered_points:
            return []

        return self.predict_discrepancy_std(ordered_points)

    def predict_discrepancy_std(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict discrepancy uncertainty relative to the LF baseline."""
        ordered_points = list(prediction_points)
        self._ensure_fitted()
        if not ordered_points:
            return []

        discrepancy_std = {
            target_name: self._models[target_name].predict_std(
                self._feature_builder.build_matrix(
                    ordered_points,
                    target_name=target_name,
                )
            )
            for target_name in CORRECTION_TARGETS
        }

        return [
            AerodynamicCoefficientUncertainty(
                cl_std=max(0.0, float(discrepancy_std["cl"][index])),
                cd_std=max(0.0, float(discrepancy_std["cd"][index])),
                cm_std=max(0.0, float(discrepancy_std["cm"][index])),
            )
            for index in range(len(ordered_points))
        ]

    def serialize_metadata(self) -> dict[str, object]:
        """Return model-level and per-target metadata."""
        self._ensure_fitted()
        return {
            "model_name": self.model_name,
            "training_anchor_count": self._training_anchor_count,
            "targets": {
                target_name: self._models[target_name].serialize_metadata()
                for target_name in CORRECTION_TARGETS
            },
            "config": self._config.model_dump(mode="json"),
        }

    @staticmethod
    def _default_regressor_factory(
        target_name: CorrectionTarget,
        feature_names: Sequence[str],
        config: CorrectionModelConfig,
    ) -> DiscrepancyRegressor:
        """Create the default GP-backed discrepancy regressor."""
        return GaussianProcessDiscrepancyRegressor(
            target_name=target_name,
            feature_names=feature_names,
            config=config,
        )

    def _ensure_fitted(self) -> None:
        """Raise when correction predictions are requested before fitting."""
        if set(self._models) != set(CORRECTION_TARGETS):
            msg = "correction model must be fit before prediction"
            raise RuntimeError(msg)


class CorrectionModelService:
    """Build paired LF/HF samples and assemble corrected full-range predictions."""

    def __init__(self, config: CorrectionModelConfig | None = None) -> None:
        self._config = config or CorrectionModelConfig()

    def build_training_points(
        self,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        *,
        anchor_pairing_tolerance_deg: float,
    ) -> list[CorrectionTrainingPoint]:
        """Build LF/HF paired anchor samples from normalized pipeline outputs.

        Successful HF anchors must be unique by AoA. Duplicate successful anchors at the
        same AoA are treated as an explicit error rather than silently overwriting one run.
        """
        return self._build_collocated_training_points(
            request=request,
            low_fidelity_polar=low_fidelity_polar,
            high_fidelity_anchor_results=high_fidelity_anchor_results,
            anchor_pairing_tolerance_deg=anchor_pairing_tolerance_deg,
            require_non_empty=True,
        )

    def build_high_fidelity_training_points(
        self,
        request: AnalysisRequest,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
    ) -> list[HighFidelityTrainingPoint]:
        """Build reusable HF-only training samples for non-collocated VF backbones."""
        successful_results_by_aoa = self._successful_results_by_aoa(high_fidelity_anchor_results)
        high_fidelity_training_points: list[HighFidelityTrainingPoint] = []
        for aoa_key in sorted(successful_results_by_aoa):
            high_fidelity_point = successful_results_by_aoa[aoa_key].polar_point
            if high_fidelity_point is None:
                continue
            high_fidelity_training_points.append(
                HighFidelityTrainingPoint(
                    geometry=request.geometry,
                    condition=high_fidelity_point.condition,
                    high_fidelity_coefficients=high_fidelity_point.coefficients,
                )
            )
        if not high_fidelity_training_points:
            msg = "at least one successful HF anchor result is required for correction fitting"
            raise ValueError(msg)
        return high_fidelity_training_points

    def _build_collocated_training_points(
        self,
        *,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        anchor_pairing_tolerance_deg: float,
        require_non_empty: bool,
    ) -> list[CorrectionTrainingPoint]:
        """Build collocated LF/HF samples, optionally allowing zero matched pairs."""
        successful_results_by_aoa = self._successful_results_by_aoa(high_fidelity_anchor_results)

        training_points: list[CorrectionTrainingPoint] = []
        for aoa_key in sorted(successful_results_by_aoa):
            high_fidelity_point = successful_results_by_aoa[aoa_key].polar_point
            if high_fidelity_point is None:
                continue
            try:
                low_fidelity_point = self._nearest_low_fidelity_point(
                    anchor_aoa_deg=high_fidelity_point.condition.aoa_deg,
                    low_fidelity_polar=low_fidelity_polar,
                    tolerance_deg=anchor_pairing_tolerance_deg,
                )
            except ValueError:
                if require_non_empty:
                    raise
                continue

            training_points.append(
                CorrectionTrainingPoint(
                    geometry=request.geometry,
                    condition=high_fidelity_point.condition,
                    low_fidelity_coefficients=low_fidelity_point.coefficients,
                    high_fidelity_coefficients=high_fidelity_point.coefficients,
                )
            )

        if require_non_empty and not training_points:
            msg = "at least one successful HF anchor result is required for correction fitting"
            raise ValueError(msg)

        return training_points

    @staticmethod
    def _successful_results_by_aoa(
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
    ) -> dict[float, HFAnchorResult]:
        """Return successful HF anchor results keyed by AoA, rejecting duplicates."""
        successful_results_by_aoa: dict[float, HFAnchorResult] = {}
        for anchor_result in high_fidelity_anchor_results:
            if anchor_result.polar_point is None:
                continue
            aoa_key = round(anchor_result.polar_point.condition.aoa_deg, 8)
            if aoa_key in successful_results_by_aoa:
                msg = (
                    "duplicate successful HF anchor results were provided for AoA "
                    f"{anchor_result.polar_point.condition.aoa_deg}"
                )
                raise ValueError(msg)
            successful_results_by_aoa[aoa_key] = anchor_result
        return successful_results_by_aoa

    @staticmethod
    def _nearest_low_fidelity_point(
        *,
        anchor_aoa_deg: float,
        low_fidelity_polar: PolarCurve,
        tolerance_deg: float,
    ) -> "PolarPoint":
        """Return the nearest LF point within the configurable AoA tolerance."""
        if not low_fidelity_polar.points:
            msg = "low-fidelity polar must contain points"
            raise ValueError(msg)

        nearest_point = min(
            low_fidelity_polar.points,
            key=lambda point: abs(point.condition.aoa_deg - anchor_aoa_deg),
        )
        if abs(nearest_point.condition.aoa_deg - anchor_aoa_deg) > tolerance_deg:
            msg = (
                f"missing LF sample near HF anchor at AoA {anchor_aoa_deg} within "
                f"{tolerance_deg} deg tolerance"
            )
            raise ValueError(msg)
        return nearest_point

    def build_prediction_points(
        self,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
    ) -> list[CorrectionPredictionPoint]:
        """Build full-range LF prediction inputs for correction."""
        return [
            CorrectionPredictionPoint(
                geometry=request.geometry,
                condition=point.condition,
                low_fidelity_coefficients=point.coefficients,
            )
            for point in low_fidelity_polar.points
        ]

    def fit_model(
        self,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        *,
        model: AdditiveDiscrepancyCorrectionModel | None = None,
    ) -> AdditiveDiscrepancyCorrectionModel:
        """Fit a correction model from paired LF/HF anchor data."""
        active_model = model or AdditiveDiscrepancyCorrectionModel(config=self._config)
        if hasattr(active_model, "fit_variable_fidelity"):
            prediction_points = self.build_prediction_points(
                request=request,
                low_fidelity_polar=low_fidelity_polar,
            )
            high_fidelity_samples = self.build_high_fidelity_training_points(
                request=request,
                high_fidelity_anchor_results=high_fidelity_anchor_results,
            )
            collocated_training_points = self._build_collocated_training_points(
                request=request,
                low_fidelity_polar=low_fidelity_polar,
                high_fidelity_anchor_results=high_fidelity_anchor_results,
                anchor_pairing_tolerance_deg=self._config.anchor_pairing_tolerance_deg,
                require_non_empty=False,
            )
            active_model.fit_variable_fidelity(
                low_fidelity_samples=prediction_points,
                high_fidelity_samples=high_fidelity_samples,
                collocated_training_points=collocated_training_points,
            )
            return active_model

        training_points = self.build_training_points(
            request=request,
            low_fidelity_polar=low_fidelity_polar,
            high_fidelity_anchor_results=high_fidelity_anchor_results,
            anchor_pairing_tolerance_deg=self._config.anchor_pairing_tolerance_deg,
        )
        active_model.fit(training_points)
        return active_model

    def predict_full_polar(
        self,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
        *,
        model: AdditiveDiscrepancyCorrectionModel,
    ) -> CorrectedPolarCurve:
        """Predict a corrected full-range polar curve with uncertainty."""
        prediction_points = self.build_prediction_points(
            request=request,
            low_fidelity_polar=low_fidelity_polar,
        )
        if hasattr(model, "predict_batch"):
            prediction_batch = model.predict_batch(prediction_points)
            corrected_points = [
                CorrectedPolarPoint(
                    condition=prediction_point.condition,
                    corrected_coefficients=prediction.mean_coefficients,
                    uncertainty=prediction.uncertainty,
                )
                for prediction_point, prediction in zip(
                    prediction_points,
                    prediction_batch.points,
                    strict=True,
                )
            ]
            return CorrectedPolarCurve(
                points=corrected_points,
                model_name=prediction_batch.model_name,
                training_anchor_count=prediction_batch.training_sample_count,
            )

        corrected_coefficients = model.predict(prediction_points)
        uncertainties = model.predict_std(prediction_points)
        corrected_points = [
            CorrectedPolarPoint(
                condition=prediction_point.condition,
                corrected_coefficients=corrected_coefficient,
                uncertainty=uncertainty,
            )
            for prediction_point, corrected_coefficient, uncertainty in zip(
                prediction_points,
                corrected_coefficients,
                uncertainties,
                strict=True,
            )
        ]
        return CorrectedPolarCurve(
            points=corrected_points,
            model_name=model.model_name,
            training_anchor_count=model.training_anchor_count,
        )

    def fit_and_predict(
        self,
        request: AnalysisRequest,
        low_fidelity_polar: PolarCurve,
        high_fidelity_anchor_results: Sequence[HFAnchorResult],
        *,
        model: AdditiveDiscrepancyCorrectionModel | None = None,
    ) -> tuple[AdditiveDiscrepancyCorrectionModel, CorrectedPolarCurve]:
        """Fit a correction model and return the corrected full polar."""
        active_model = self.fit_model(
            request=request,
            low_fidelity_polar=low_fidelity_polar,
            high_fidelity_anchor_results=high_fidelity_anchor_results,
            model=model,
        )
        corrected_polar = self.predict_full_polar(
            request=request,
            low_fidelity_polar=low_fidelity_polar,
            model=active_model,
        )
        return active_model, corrected_polar


class CorrectionModelWorkflow:
    """Describe the fusion stage for planning and scaffold orchestration."""

    def build_plan(self, request: AnalysisRequest) -> WorkflowPlan:
        """Return the additive discrepancy fitting and full-range prediction stages."""
        del request
        return WorkflowPlan(
            stages=[
                "fit_additive_discrepancy_models",
                "predict_corrected_full_polar",
            ],
            notes=[
                "Fit separate additive discrepancy models for CL, CD, and CM.",
                "Predict HF-equivalent CL/CD/CM with per-point uncertainty across the full AoA sweep.",
            ],
        )

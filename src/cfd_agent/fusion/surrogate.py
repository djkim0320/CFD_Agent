"""Pluggable variable-fidelity surrogate interfaces and integrated implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import log10, radians, sqrt

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from cfd_agent.domain import AerodynamicCoefficientUncertainty, AerodynamicCoefficients
from cfd_agent.fusion.correction import (
    AdditiveDiscrepancyCorrectionModel,
    CorrectionModelConfig,
)
from cfd_agent.fusion.models import (
    CorrectionPredictionPoint,
    CorrectionTrainingPoint,
    DiscrepancyCoefficients,
    HighFidelityTrainingPoint,
    VariableFidelityPredictionBatch,
    VariableFidelityPredictionPoint,
)


MODEL_CONFIG = ConfigDict(extra="forbid")
COEFFICIENT_TARGETS = ("cl", "cd", "cm")


class VFKrigingREIConfig(BaseModel):
    """Config for the global variable-fidelity kriging + regression + REI backbone."""

    model_config = MODEL_CONFIG

    gp_alpha: NonNegativeFloat = 1e-8
    kernel_scale: PositiveFloat = 1.0
    kernel_length_scale: PositiveFloat = 1.0
    kernel_noise_level: PositiveFloat = 1e-6
    scale_features: bool = True
    random_state: NonNegativeInt = 0


class IntegratedStackedSurrogateConfig(BaseModel):
    """Config for the integrated stacked surrogate workflow."""

    model_config = MODEL_CONFIG

    backbone: VFKrigingREIConfig = Field(default_factory=VFKrigingREIConfig)
    bridge: CorrectionModelConfig = Field(default_factory=CorrectionModelConfig)


class VariableFidelitySurrogate(ABC):
    """Extensible surrogate interface for fused LF/HF aerodynamic prediction."""

    model_name: str

    @property
    @abstractmethod
    def training_sample_count(self) -> int:
        """Return the number of LF/HF samples used to fit the surrogate."""

    @abstractmethod
    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "VariableFidelitySurrogate":
        """Fit the surrogate on paired LF/HF training points."""

    def fit_variable_fidelity(
        self,
        *,
        low_fidelity_samples: Sequence[CorrectionPredictionPoint],
        high_fidelity_samples: Sequence[HighFidelityTrainingPoint],
        collocated_training_points: Sequence[CorrectionTrainingPoint] | None = None,
    ) -> "VariableFidelitySurrogate":
        """Fit the surrogate on separate LF/HF sample sets when supported."""
        del low_fidelity_samples, high_fidelity_samples
        collocated_points = list(collocated_training_points or [])
        if not collocated_points:
            msg = "collocated LF/HF samples are required for this surrogate"
            raise ValueError(msg)
        return self.fit(collocated_points)

    @abstractmethod
    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict fused mean coefficients for a batch of LF inputs."""

    @abstractmethod
    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict per-coefficient uncertainty for a batch of LF inputs."""

    @abstractmethod
    def predict_discrepancy_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict additive discrepancy means relative to the LF baseline."""

    @abstractmethod
    def predict_discrepancy_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict discrepancy uncertainty relative to the LF baseline."""

    @abstractmethod
    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable metadata for the fitted surrogate."""

    def predict_batch(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> VariableFidelityPredictionBatch:
        """Return fused mean prediction, uncertainty, and discrepancy diagnostics."""
        ordered_points = list(prediction_points)
        mean_predictions = self.predict_mean(ordered_points)
        uncertainties = self.predict_uncertainty(ordered_points)
        discrepancy_means = self.predict_discrepancy_mean(ordered_points)
        discrepancy_uncertainties = self.predict_discrepancy_uncertainty(ordered_points)
        return VariableFidelityPredictionBatch(
            model_name=self.model_name,
            training_sample_count=self.training_sample_count,
            points=[
                VariableFidelityPredictionPoint(
                    condition=prediction_point.condition,
                    mean_coefficients=mean_prediction,
                    uncertainty=uncertainty,
                    discrepancy_mean=discrepancy_mean,
                    discrepancy_uncertainty=discrepancy_uncertainty,
                )
                for prediction_point, mean_prediction, uncertainty, discrepancy_mean, discrepancy_uncertainty in zip(
                    ordered_points,
                    mean_predictions,
                    uncertainties,
                    discrepancy_means,
                    discrepancy_uncertainties,
                    strict=True,
                )
            ],
        )


class _CoreFeatureBuilder:
    """Build core geometry-and-condition feature vectors without LF baseline terms."""

    feature_names = [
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

    def build_prediction_matrix(
        self,
        points: Sequence[CorrectionPredictionPoint],
    ) -> np.ndarray:
        """Build a 2D feature matrix for LF prediction points."""
        return np.asarray([self._build_row(point) for point in points], dtype=float)

    def build_high_fidelity_matrix(
        self,
        points: Sequence[HighFidelityTrainingPoint],
    ) -> np.ndarray:
        """Build a 2D feature matrix for HF training points."""
        return np.asarray([self._build_row(point) for point in points], dtype=float)

    @staticmethod
    def _build_row(point: CorrectionPredictionPoint | HighFidelityTrainingPoint) -> list[float]:
        """Build one core numeric feature row."""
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
        ]


class _GaussianProcessScalarModel:
    """Lightweight scalar GP with optional feature scaling."""

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        config: VFKrigingREIConfig,
    ) -> None:
        self._feature_names = list(feature_names)
        self._config = config
        self._feature_scaler = StandardScaler() if self._config.scale_features else None
        self._target_mean = 0.0
        self._target_scale = 1.0
        self._training_sample_count = 0
        self._model = GaussianProcessRegressor(
            kernel=self._build_kernel(len(self._feature_names)),
            alpha=self._config.gp_alpha,
            normalize_y=False,
            optimizer=None,
            random_state=int(self._config.random_state),
        )

    def fit(self, features: np.ndarray, targets: np.ndarray) -> None:
        """Fit the GP on one scalar target."""
        x_train = np.asarray(features, dtype=float)
        y_train = np.asarray(targets, dtype=float).reshape(-1)
        if x_train.ndim != 2:
            msg = "features must be a 2D array"
            raise ValueError(msg)
        if len(x_train) != len(y_train):
            msg = "features and targets must contain the same number of rows"
            raise ValueError(msg)
        if len(y_train) == 0:
            msg = "at least one training sample is required"
            raise ValueError(msg)

        transformed_features = self._feature_scaler.fit_transform(x_train) if self._feature_scaler is not None else x_train
        self._target_mean = float(np.mean(y_train))
        target_std = float(np.std(y_train))
        self._target_scale = target_std if target_std > 1e-12 else 1.0
        transformed_targets = (y_train - self._target_mean) / self._target_scale
        self._model.fit(transformed_features, transformed_targets)
        self._training_sample_count = len(y_train)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict mean values for one scalar target."""
        self._ensure_fitted()
        x_value = self._transform_predict_features(features)
        predictions = self._model.predict(x_value, return_std=False)
        return predictions * self._target_scale + self._target_mean

    def predict_std(self, features: np.ndarray) -> np.ndarray:
        """Predict one-standard-deviation uncertainty for one scalar target."""
        self._ensure_fitted()
        x_value = self._transform_predict_features(features)
        _, std = self._model.predict(x_value, return_std=True)
        return std * self._target_scale

    def serialize_metadata(self) -> dict[str, object]:
        """Return compact metadata for inspection and debugging."""
        return {
            "feature_names": list(self._feature_names),
            "training_sample_count": self._training_sample_count,
            "kernel": str(self._model.kernel_),
            "scale_features": self._config.scale_features,
            "target_mean": self._target_mean,
            "target_scale": self._target_scale,
        }

    def _transform_predict_features(self, features: np.ndarray) -> np.ndarray:
        """Transform prediction features using the stored scaler."""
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
            msg = "gaussian-process model must be fit before prediction"
            raise RuntimeError(msg)

    def _build_kernel(self, feature_count: int):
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


class VFKrigingREIModel(VariableFidelitySurrogate):
    """Global VF kriging backbone using LF re-interpolation and HF residual kriging."""

    model_name = "vf_kriging_regression_reinterpolation_v1"

    def __init__(self, *, config: VFKrigingREIConfig | None = None) -> None:
        self._config = config or VFKrigingREIConfig()
        self._feature_builder = _CoreFeatureBuilder()
        self._lf_interpolators: dict[str, _GaussianProcessScalarModel] = {}
        self._residual_models: dict[str, _GaussianProcessScalarModel] = {}
        self._regression_models: dict[str, LinearRegression] = {}
        self._high_fidelity_sample_count = 0

    @property
    def training_sample_count(self) -> int:
        """Return the number of HF samples used by the global backbone."""
        return self._high_fidelity_sample_count

    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "VFKrigingREIModel":
        """Fit the backbone on collocated LF/HF samples for compatibility."""
        ordered_points = list(training_points)
        if not ordered_points:
            msg = "at least one paired LF/HF anchor sample is required"
            raise ValueError(msg)
        return self.fit_variable_fidelity(
            low_fidelity_samples=[
                CorrectionPredictionPoint(
                    geometry=point.geometry,
                    condition=point.condition,
                    low_fidelity_coefficients=point.low_fidelity_coefficients,
                )
                for point in ordered_points
            ],
            high_fidelity_samples=[
                HighFidelityTrainingPoint(
                    geometry=point.geometry,
                    condition=point.condition,
                    high_fidelity_coefficients=point.high_fidelity_coefficients,
                )
                for point in ordered_points
            ],
            collocated_training_points=ordered_points,
        )

    def fit_variable_fidelity(
        self,
        *,
        low_fidelity_samples: Sequence[CorrectionPredictionPoint],
        high_fidelity_samples: Sequence[HighFidelityTrainingPoint],
        collocated_training_points: Sequence[CorrectionTrainingPoint] | None = None,
    ) -> "VFKrigingREIModel":
        """Fit the global VF kriging REI backbone on non-collocated LF/HF samples."""
        del collocated_training_points
        lf_points = list(low_fidelity_samples)
        hf_points = list(high_fidelity_samples)
        if not lf_points:
            msg = "at least one low-fidelity sample is required for VF kriging REI"
            raise ValueError(msg)
        if not hf_points:
            msg = "at least one high-fidelity sample is required for VF kriging REI"
            raise ValueError(msg)

        lf_features = self._feature_builder.build_prediction_matrix(lf_points)
        hf_features = self._feature_builder.build_high_fidelity_matrix(hf_points)

        self._lf_interpolators = {}
        self._residual_models = {}
        self._regression_models = {}

        for coefficient_name in COEFFICIENT_TARGETS:
            lf_targets = np.asarray(
                [float(getattr(point.low_fidelity_coefficients, coefficient_name)) for point in lf_points],
                dtype=float,
            )
            hf_targets = np.asarray(
                [float(getattr(point.high_fidelity_coefficients, coefficient_name)) for point in hf_points],
                dtype=float,
            )
            lf_interpolator = _GaussianProcessScalarModel(
                feature_names=self._feature_builder.feature_names,
                config=self._config,
            )
            lf_interpolator.fit(lf_features, lf_targets)
            self._lf_interpolators[coefficient_name] = lf_interpolator

            reinterpolated_lf = lf_interpolator.predict(hf_features).reshape(-1, 1)
            regression_model = LinearRegression()
            regression_model.fit(reinterpolated_lf, hf_targets)
            self._regression_models[coefficient_name] = regression_model

            residual_targets = hf_targets - regression_model.predict(reinterpolated_lf)
            residual_model = _GaussianProcessScalarModel(
                feature_names=self._feature_builder.feature_names,
                config=self._config,
            )
            residual_model.fit(hf_features, residual_targets)
            self._residual_models[coefficient_name] = residual_model

        self._high_fidelity_sample_count = len(hf_points)
        return self

    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict the global HF-equivalent mean using regression + residual kriging."""
        self._ensure_fitted()
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        component_means = self._predict_component_means(ordered_points)
        return [
            AerodynamicCoefficients(
                cl=float(component_means["cl"][index]),
                cd=max(0.0, float(component_means["cd"][index])),
                cm=float(component_means["cm"][index]),
            )
            for index in range(len(ordered_points))
        ]

    def predict_discrepancy_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict global discrepancy means relative to the LF baseline."""
        self._ensure_fitted()
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        component_means = self._predict_component_means(ordered_points)
        return [
            DiscrepancyCoefficients(
                cl=float(component_means["cl"][index]) - point.low_fidelity_coefficients.cl,
                cd=float(component_means["cd"][index]) - point.low_fidelity_coefficients.cd,
                cm=float(component_means["cm"][index]) - point.low_fidelity_coefficients.cm,
            )
            for index, point in enumerate(ordered_points)
        ]

    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict global model-form uncertainty from the residual kriging layer."""
        return self.predict_discrepancy_uncertainty(prediction_points)

    def predict_discrepancy_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict discrepancy uncertainty from the residual kriging layer."""
        self._ensure_fitted()
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        features = self._feature_builder.build_prediction_matrix(ordered_points)
        std_by_coefficient = {
            coefficient_name: self._residual_models[coefficient_name].predict_std(features)
            for coefficient_name in COEFFICIENT_TARGETS
        }
        return [
            AerodynamicCoefficientUncertainty(
                cl_std=max(0.0, float(std_by_coefficient["cl"][index])),
                cd_std=max(0.0, float(std_by_coefficient["cd"][index])),
                cm_std=max(0.0, float(std_by_coefficient["cm"][index])),
            )
            for index in range(len(ordered_points))
        ]

    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable metadata for the fitted backbone."""
        self._ensure_fitted()
        return {
            "model_name": self.model_name,
            "training_sample_count": self._high_fidelity_sample_count,
            "config": self._config.model_dump(mode="json"),
            "targets": {
                coefficient_name: {
                    "lf_interpolator": self._lf_interpolators[coefficient_name].serialize_metadata(),
                    "residual_model": self._residual_models[coefficient_name].serialize_metadata(),
                    "regression_intercept": float(self._regression_models[coefficient_name].intercept_),
                    "regression_slope": float(self._regression_models[coefficient_name].coef_[0]),
                }
                for coefficient_name in COEFFICIENT_TARGETS
            },
        }

    def _predict_component_means(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> dict[str, np.ndarray]:
        """Predict fused HF-equivalent means per coefficient."""
        features = self._feature_builder.build_prediction_matrix(prediction_points)
        means: dict[str, np.ndarray] = {}
        for coefficient_name in COEFFICIENT_TARGETS:
            lf_baseline = np.asarray(
                [float(getattr(point.low_fidelity_coefficients, coefficient_name)) for point in prediction_points],
                dtype=float,
            ).reshape(-1, 1)
            regression_prediction = self._regression_models[coefficient_name].predict(lf_baseline)
            residual_prediction = self._residual_models[coefficient_name].predict(features)
            means[coefficient_name] = regression_prediction + residual_prediction
        return means

    def _ensure_fitted(self) -> None:
        """Raise when the backbone is used before fitting."""
        if set(self._lf_interpolators) != set(COEFFICIENT_TARGETS):
            msg = "VF kriging REI model must be fit before prediction"
            raise RuntimeError(msg)


class AdditiveBridgeDiscrepancyModel:
    """Local additive bridge that only fits on collocated LF/HF discrepancy samples."""

    model_name = "additive_bridge_discrepancy_v1"

    def __init__(
        self,
        *,
        config: CorrectionModelConfig | None = None,
        correction_model: AdditiveDiscrepancyCorrectionModel | None = None,
    ) -> None:
        self._config = config or CorrectionModelConfig()
        self._correction_model = correction_model or AdditiveDiscrepancyCorrectionModel(
            config=self._config
        )

    @property
    def training_sample_count(self) -> int:
        """Return the number of collocated bridge samples used during fitting."""
        return self._correction_model.training_anchor_count

    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "AdditiveBridgeDiscrepancyModel":
        """Fit the local additive bridge on collocated discrepancy samples."""
        ordered_points = list(training_points)
        if not ordered_points:
            msg = "collocated LF/HF samples are required for additive bridge fitting"
            raise ValueError(msg)
        self._correction_model.fit(ordered_points)
        return self

    def predict_discrepancy_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict local discrepancy corrections relative to the global backbone."""
        return self._correction_model.predict_discrepancy(prediction_points)

    def predict_discrepancy_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict local discrepancy uncertainty relative to the global backbone."""
        return self._correction_model.predict_discrepancy_std(prediction_points)

    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable metadata about the fitted local bridge."""
        metadata = self._correction_model.serialize_metadata()
        metadata["model_name"] = self.model_name
        metadata["base_model_name"] = self._correction_model.model_name
        return metadata


class IntegratedStackedVariableFidelitySurrogate(VariableFidelitySurrogate):
    """Global VF backbone with optional collocated additive bridge correction."""

    model_name = "stacked_vf_kriging_rei_additive_bridge_v1"

    def __init__(
        self,
        *,
        config: IntegratedStackedSurrogateConfig | None = None,
        backbone_model: VFKrigingREIModel | None = None,
        bridge_model: AdditiveBridgeDiscrepancyModel | None = None,
    ) -> None:
        self._config = config or IntegratedStackedSurrogateConfig()
        self._backbone_model = backbone_model or VFKrigingREIModel(
            config=self._config.backbone
        )
        self._bridge_model = bridge_model or AdditiveBridgeDiscrepancyModel(
            config=self._config.bridge
        )
        self._bridge_training_sample_count = 0

    @property
    def training_sample_count(self) -> int:
        """Return the number of HF samples used by the global backbone."""
        return self._backbone_model.training_sample_count

    @property
    def bridge_training_sample_count(self) -> int:
        """Return the number of collocated samples used by the local bridge."""
        return self._bridge_training_sample_count

    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "IntegratedStackedVariableFidelitySurrogate":
        """Fit the stacked surrogate using collocated points only."""
        ordered_points = list(training_points)
        if not ordered_points:
            msg = "at least one paired LF/HF anchor sample is required"
            raise ValueError(msg)
        return self.fit_variable_fidelity(
            low_fidelity_samples=[
                CorrectionPredictionPoint(
                    geometry=point.geometry,
                    condition=point.condition,
                    low_fidelity_coefficients=point.low_fidelity_coefficients,
                )
                for point in ordered_points
            ],
            high_fidelity_samples=[
                HighFidelityTrainingPoint(
                    geometry=point.geometry,
                    condition=point.condition,
                    high_fidelity_coefficients=point.high_fidelity_coefficients,
                )
                for point in ordered_points
            ],
            collocated_training_points=ordered_points,
        )

    def fit_variable_fidelity(
        self,
        *,
        low_fidelity_samples: Sequence[CorrectionPredictionPoint],
        high_fidelity_samples: Sequence[HighFidelityTrainingPoint],
        collocated_training_points: Sequence[CorrectionTrainingPoint] | None = None,
    ) -> "IntegratedStackedVariableFidelitySurrogate":
        """Fit the global backbone and optionally the collocated additive bridge."""
        self._backbone_model.fit_variable_fidelity(
            low_fidelity_samples=low_fidelity_samples,
            high_fidelity_samples=high_fidelity_samples,
            collocated_training_points=collocated_training_points,
        )
        collocated_points = list(collocated_training_points or [])
        self._bridge_training_sample_count = len(collocated_points)
        if collocated_points:
            self._bridge_model.fit(collocated_points)
        return self

    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict fused mean coefficients from the backbone plus local bridge."""
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        backbone_mean = self._backbone_model.predict_mean(ordered_points)
        bridge_discrepancy = self._bridge_discrepancy_mean_or_zero(ordered_points)
        return [
            AerodynamicCoefficients(
                cl=backbone.cl + bridge.cl,
                cd=max(0.0, backbone.cd + bridge.cd),
                cm=backbone.cm + bridge.cm,
            )
            for backbone, bridge in zip(backbone_mean, bridge_discrepancy, strict=True)
        ]

    def predict_discrepancy_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict total discrepancy relative to the LF baseline."""
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        backbone_discrepancy = self._backbone_model.predict_discrepancy_mean(ordered_points)
        bridge_discrepancy = self._bridge_discrepancy_mean_or_zero(ordered_points)
        return [
            DiscrepancyCoefficients(
                cl=backbone.cl + bridge.cl,
                cd=backbone.cd + bridge.cd,
                cm=backbone.cm + bridge.cm,
            )
            for backbone, bridge in zip(backbone_discrepancy, bridge_discrepancy, strict=True)
        ]

    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict fused uncertainty from the backbone and local bridge."""
        return self.predict_discrepancy_uncertainty(prediction_points)

    def predict_discrepancy_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict total discrepancy uncertainty relative to the LF baseline."""
        ordered_points = list(prediction_points)
        if not ordered_points:
            return []
        backbone_uncertainty = self._backbone_model.predict_discrepancy_uncertainty(ordered_points)
        bridge_uncertainty = self._bridge_discrepancy_uncertainty_or_zero(ordered_points)
        return [
            AerodynamicCoefficientUncertainty(
                cl_std=sqrt(backbone.cl_std**2 + bridge.cl_std**2),
                cd_std=sqrt(backbone.cd_std**2 + bridge.cd_std**2),
                cm_std=sqrt(backbone.cm_std**2 + bridge.cm_std**2),
            )
            for backbone, bridge in zip(backbone_uncertainty, bridge_uncertainty, strict=True)
        ]

    def serialize_metadata(self) -> dict[str, object]:
        """Return JSON-serializable metadata for the stacked surrogate."""
        return {
            "model_name": self.model_name,
            "training_sample_count": self.training_sample_count,
            "bridge_training_sample_count": self._bridge_training_sample_count,
            "config": self._config.model_dump(mode="json"),
            "backbone": self._backbone_model.serialize_metadata(),
            "bridge": (
                self._bridge_model.serialize_metadata()
                if self._bridge_training_sample_count > 0
                else {
                    "model_name": self._bridge_model.model_name,
                    "training_sample_count": 0,
                    "enabled": False,
                }
            ),
        }

    def _bridge_discrepancy_mean_or_zero(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Return bridge discrepancy predictions or zero corrections when inactive."""
        if self._bridge_training_sample_count == 0:
            return [self._zero_coefficients() for _ in prediction_points]
        return self._bridge_model.predict_discrepancy_mean(prediction_points)

    def _bridge_discrepancy_uncertainty_or_zero(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Return bridge uncertainty or zeros when the local bridge is inactive."""
        if self._bridge_training_sample_count == 0:
            return [self._zero_uncertainty() for _ in prediction_points]
        return self._bridge_model.predict_discrepancy_uncertainty(prediction_points)

    @staticmethod
    def _zero_coefficients() -> DiscrepancyCoefficients:
        """Return a zero discrepancy placeholder."""
        return DiscrepancyCoefficients(cl=0.0, cd=0.0, cm=0.0)

    @staticmethod
    def _zero_uncertainty() -> AerodynamicCoefficientUncertainty:
        """Return a zero uncertainty placeholder."""
        return AerodynamicCoefficientUncertainty(cl_std=0.0, cd_std=0.0, cm_std=0.0)


class AdditiveDiscrepancyGaussianProcessSurrogate(VariableFidelitySurrogate):
    """Variable-fidelity surrogate wrapper around the additive discrepancy GP."""

    model_name = AdditiveDiscrepancyCorrectionModel.model_name

    def __init__(
        self,
        *,
        config: CorrectionModelConfig | None = None,
        correction_model: AdditiveDiscrepancyCorrectionModel | None = None,
    ) -> None:
        self._config = config or CorrectionModelConfig()
        self._correction_model = correction_model or AdditiveDiscrepancyCorrectionModel(
            config=self._config
        )

    @property
    def training_sample_count(self) -> int:
        """Return the number of paired anchors used during fitting."""
        return self._correction_model.training_anchor_count

    def fit(
        self,
        training_points: Sequence[CorrectionTrainingPoint],
    ) -> "AdditiveDiscrepancyGaussianProcessSurrogate":
        """Fit the additive discrepancy surrogate on collocated LF/HF anchors."""
        self._correction_model.fit(training_points)
        return self

    def predict_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficients]:
        """Predict fused mean coefficients."""
        return self._correction_model.predict(prediction_points)

    def predict_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict per-coefficient fused uncertainty."""
        return self._correction_model.predict_std(prediction_points)

    def predict_discrepancy_mean(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[DiscrepancyCoefficients]:
        """Predict additive discrepancy means relative to the LF baseline."""
        return self._correction_model.predict_discrepancy(prediction_points)

    def predict_discrepancy_uncertainty(
        self,
        prediction_points: Sequence[CorrectionPredictionPoint],
    ) -> list[AerodynamicCoefficientUncertainty]:
        """Predict additive discrepancy uncertainty relative to the LF baseline."""
        return self._correction_model.predict_discrepancy_std(prediction_points)

    def serialize_metadata(self) -> dict[str, object]:
        """Return the wrapped correction-model metadata."""
        return self._correction_model.serialize_metadata()

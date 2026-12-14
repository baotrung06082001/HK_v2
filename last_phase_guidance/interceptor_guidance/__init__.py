"""TruongThinh interception library: guidance, speed scheduling, outcomes and recovery."""
from .guidance import (
    TargetObservation, Camera, InterceptorState, GuidanceParams, GuidanceResult,
    InterceptorGuidance, TruongThinhGuidance, TTSplitAccelerationGuidance,
    TTSpeedSchedule, TTThrustCalibration, default_params,
)
from .interception import (
    ContactConfig, ContactObserver, LiveMonitor, BrakeConfig, BrakeController,
    ArcConfig, SearchConfig, CurveConfig, RecoveryCamera, BearingMemory,
    CurveBearingMemory, CurveController, RecoveryFault, GuidanceResume, outcome_status,
)

__version__ = "2026.11.24"

"""Air-to-air target selection, 3D APN pursuit guidance, and tail evasion modules."""

from src.guidance.apn_guidance import APNGuidance, GuidanceCommand, HssAndFenceSafetyFilter
from src.guidance.evasion import EvasionPlanner, TailThreatDetector, ThreatAssessment
from src.guidance.particle_filter import FixedWingParticleFilter, MultiTargetParticleTracker
from src.guidance.target_selector import RivalTrack, TargetScore, TargetSelector, parse_rival_tracks, propagate_tracks

__all__ = [
    "APNGuidance",
    "EvasionPlanner",
    "FixedWingParticleFilter",
    "GuidanceCommand",
    "HssAndFenceSafetyFilter",
    "MultiTargetParticleTracker",
    "RivalTrack",
    "TailThreatDetector",
    "TargetScore",
    "TargetSelector",
    "ThreatAssessment",
    "parse_rival_tracks",
    "propagate_tracks",
]

"""nuScenes-only RT-VLA distillation with an OmniDrive teacher.

Imports stay intentionally lazy so manifest creation and teacher caching work
inside the lean, legacy OmniDrive environment without PyTorch Lightning.
"""

MANIFEST_SCHEMA_VERSION = 3
TEACHER_CACHE_SCHEMA_VERSION = 5
LANGUAGE_TEACHER_CACHE_SCHEMA_VERSION = "omnidrive_language_logits_v1"

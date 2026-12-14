"""
Shim that re-exports BiMamba for GMMamba's IMM block.

Tries the mamba-ssm pip package first; falls back to the vendored copy.
"""
try:
    from mamba_ssm.modules.bimamba import BiMamba  # noqa: F401
except (ImportError, ModuleNotFoundError):
    from histovlm.models.aggregators._vendor.mamba_ssm.bimamba import BiMamba  # noqa: F401

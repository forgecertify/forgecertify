"""
ForgeCertify — The open standard for CAD geometry kernel certification.

Run 2,223 geometry tests against any B-rep kernel and receive a
cryptographically signed result you can publish, audit, and reproduce.

Quick start:
    forgecertify run --kernel forgekernel
    forgecertify run --kernel manifold3d
    forgecertify verify result.json
    forgecertify sign   result.json --key my.key

Homepage: https://forgecertify.org
"""

__version__ = "1.0.0"
__author__  = "SKYFIRE Systems"
__email__   = "certify@skyfiresystems.com"

"""Named corners of parameter space. These are starting points, not claims:
what each one actually produces is what the metrics are for."""

PRESETS: dict[str, dict] = {
    "balanced": dict(lambda_c=1.0, lambda_n=1.0, lambda_s=1.0),
    "drone": dict(lambda_c=5.0, lambda_n=0.0, lambda_s=0.0),
    "cacophony": dict(lambda_c=0.0, lambda_n=0.0, lambda_s=5.0, s_star=6.0),
    "hocket": dict(lambda_c=2.0, lambda_n=3.0, lambda_s=1.0, eta_sync=1.0),
    "stabs": dict(lambda_c=3.0, lambda_n=2.0, lambda_s=1.0, eta_sync=-0.5),
    "melodic": dict(
        lambda_c=2.8, lambda_n=1.8, lambda_s=2.2, s_star=3.5, pulse_weight=0.85, curiosity="split"
    ),
    "bell": dict(lambda_c=5.0, lambda_n=0.5, lambda_s=1.0, alpha=1.08),
}

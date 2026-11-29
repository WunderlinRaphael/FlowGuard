"""Model registry: register a candidate and promote it to "champion" only if the gate says yes.

The gate compares the ratio to persistence (MAE of the model / MAE of persistence, on the
validation rows) per station. A ratio below 1 beats persistence.
"""

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST, ErrorCode

REGISTERED_MODEL = "flowguard-water-level"
ALIAS = "champion"
# A new model may be worse than the champion at one station by this much (ratio points).
MAX_STATION_WORSENING = 0.05


def should_promote(candidate_ratios, champion_ratios=None):
    """Gate. Both arguments map station to ratio. Returns (decision, reason).

    champion_ratios is None when there is no champion yet.
    """
    if not candidate_ratios:
        raise ValueError("No candidate ratios")
    # "not r < 1" is also true for NaN, so a missing score never passes.
    not_beating = [s for s, r in candidate_ratios.items() if not r < 1]
    if not_beating:
        return False, f"does not beat persistence at {', '.join(sorted(not_beating))}"
    if champion_ratios is None:
        return True, "no champion yet, beats persistence at every station"

    mean_candidate = sum(candidate_ratios.values()) / len(candidate_ratios)
    mean_champion = sum(champion_ratios[s] for s in candidate_ratios) / len(candidate_ratios)
    # Tiny tolerance: equal metrics must not be rejected by float rounding (same below).
    if mean_candidate > mean_champion + 1e-9:
        return False, f"mean ratio {mean_candidate:.3f} is worse than champion {mean_champion:.3f}"
    for station, ratio in sorted(candidate_ratios.items()):
        if ratio - champion_ratios[station] > MAX_STATION_WORSENING + 1e-9:
            return False, (
                f"station {station} is worse than the champion by more than "
                f"{MAX_STATION_WORSENING} ({ratio:.3f} vs {champion_ratios[station]:.3f})"
            )
    return True, (f"mean ratio {mean_candidate:.3f} is not worse than champion {mean_champion:.3f}")


def _alias_is_free(client):
    """True if the registry confirms that the model exists and no version holds the alias.

    The hosted server answers a missing alias with INVALID_PARAMETER_VALUE and an empty
    message, so that error is only trusted after the registry confirms there is no alias.
    """
    try:
        return ALIAS not in client.get_registered_model(REGISTERED_MODEL).aliases
    except MlflowException:
        return False


def champion_ratios(client, stations):
    """Ratios of the model version that holds the alias, read from the metrics of its run.

    Returns None if there is no champion (model or alias does not exist). Any other error
    (login, network, server) is raised, so a broken connection is never read as "no champion".
    """
    try:
        version = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    except MlflowException as error:
        if error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        if error.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE) and _alias_is_free(client):
            return None
        raise
    metrics = client.get_run(version.run_id).data.metrics
    ratios = {}
    for station in stations:
        name = f"ratio_{station}"
        if name not in metrics:
            raise KeyError(f"Champion version {version.version} has no metric {name}")
        ratios[station] = metrics[name]
    return ratios


def register_candidate(client, model_uri, git_commit, feature_version):
    """Register the logged model as a new version and tag where it came from."""
    version = mlflow.register_model(model_uri, REGISTERED_MODEL)
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "git_commit", git_commit)
    client.set_model_version_tag(
        REGISTERED_MODEL, version.version, "feature_version", feature_version
    )
    return version


def apply_gate(client, version, candidate_ratios):
    """Run the gate for a registered version. Sets the alias only on yes. Returns (decision, reason)."""
    stations = list(candidate_ratios)
    decision, reason = should_promote(candidate_ratios, champion_ratios(client, stations))
    client.set_model_version_tag(
        REGISTERED_MODEL, version.version, "gate_decision", "promoted" if decision else "rejected"
    )
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "gate_reason", reason)
    if decision:
        client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, version.version)
    return decision, reason

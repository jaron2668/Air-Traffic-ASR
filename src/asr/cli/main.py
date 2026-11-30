import typer

from asr.config.loader import load_config
from asr.experiments.runner import run_evaluation


app = typer.Typer(
    name="asr",
    help="Air Traffic Control ASR Experiment Framework",
    no_args_is_help=True,
)


@app.command()
def evaluate(
    config: str = typer.Option(
        ...,
        "--config",
        "-c",
        help="Path to experiment YAML config.",
    ),
    overrides: list[str] = typer.Option(
        [],
        "--set",
        help="Override config values (key=value).",
    ),
):
    """Evaluate an ASR model."""

    cfg = load_config(config, overrides)
    metrics = run_evaluation(cfg)

    typer.echo("\nEvaluation results:")

    for name, value in metrics.items():
        typer.echo(f"{name}: {value}")


@app.command()
def train():
    """Train an ASR model."""

    typer.echo("Training is not implemented yet.")


if __name__ == "__main__":
    app()

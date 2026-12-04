import typer
from asr.config.loader import load_config
from asr.evaluation.runner import run_evaluation
from asr.training.runner import run_training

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
    run_name: str | None = typer.Option(
        None,
        "--run-name",
        help="Name of the MLflow training run whose adapter should be evaluated.",
    ),
):
    """Evaluate an ASR model."""

    cfg = load_config(config, overrides)
    metrics = run_evaluation(cfg, run_name=run_name)

    typer.echo("\nEvaluation results:")

    for name, value in metrics.items():
        typer.echo(f"{name}: {value}")



@app.command()
def train(
    config: str = typer.Option(
        ...,
        "--config",
        "-c",
        help="Path to training experiment YAML config.",
    ),
    overrides: list[str] = typer.Option(
        [],
        "--set",
        help="Override config values (key=value).",
    ),
    run_name: str | None = typer.Option(
        None,
        "--run-name",
        help="Training run name; with --resume, the source run to continue.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Continue the named run in a new linked MLflow run.",
    ),
):
    """Train an ASR model."""

    cfg = load_config(config, overrides)
    metrics = run_training(cfg, run_name=run_name, resume=resume)

    typer.echo("\nTraining results:")

    for name, value in metrics.items():
        typer.echo(f"{name}: {value}")



if __name__ == "__main__":
    app()

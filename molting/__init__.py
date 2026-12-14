"""Molting Transformers.

Periodically re-initialize ("molt") a Transformer's MLP blocks during pretraining while
keeping its attention, then test whether the surviving attention core is more portable.

Module map:
    config      dataclass configs, presets, CLI parsing
    model       GPT model with parameters tagged by component kind
    molt        the molting procedure and its control variants
    optim       optimizer construction and learning-rate schedules
    data        token shard streams and a synthetic stream for tests
    runtime     device, precision, seeding and named random streams
    probes      in-context learning probes
    runlog      run directories, structured logs and checkpoints
    train       pretraining entry point          (python -m molting.train)
    transplant  core-transplant entry point      (python -m molting.transplant)
    probe       probe entry point                (python -m molting.probe)
    plot        figure entry point               (python -m molting.plot)
    prepare_data  dataset tokenization           (python -m molting.prepare_data)
"""

__version__ = "0.1.0"

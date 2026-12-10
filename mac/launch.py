"""Entry point frozen into ToneGrain.app by build_app.sh."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the monitor re-learns the filter in a worker process

    from tonegrain.app.main import main

    raise SystemExit(main())
